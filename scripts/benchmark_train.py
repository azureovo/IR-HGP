#!/usr/bin/env python3
"""Training orchestrator for IRGS-compatible benchmarks (Synthetic4Relight / TensoIR / ReCap).

The orchestrator is intentionally separate from the frozen IR-HGP trainer:
  * Stage 1 runs the official IRGS ``train_refgaussian.py`` for 50,000 iterations and explicitly
    requires/produces ``chkpnt50000.pth`` (override with ``--geometry_iterations``).
  * Stage 2 calls the existing ``train.py`` with a benchmark config specifying 20,000 iterations
    and save/checkpoint iterations [5000, 10000, 15000, 20000].
  * Output defaults never overwrite the released ReCap protocol directory layout.
  * ``--dry_run`` prints complete commands, scene lists, paths and budgets without touching GPU.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import benchmark_data as bd
import benchmark_prior as bp

REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from irhgp.training.resume_utils import (final_training_state_path, find_latest_training_state,
                                         read_state_iteration)

TRAIN_OVERRIDE_TYPES = {
    "envmap_resolution": int,
    "lambda_base_color_smooth": float,
    "lambda_roughness_smooth": float,
    "diffuse_sample_num": int,
    "envmap_cubemap_lr": float,
    "lambda_light_smooth": float,
    "lambda_light": float,
    "init_roughness_value": float,
    "prior_weight": float,
    "prior_height": int,
    "prior_lam_multi": float,
    "prior_lam_dir": float,
    "prior_lam_grad": float,
    "prior_lam_local": float,
    "prior_early_stop_step": int,
    "lambda_parc": float,
    "w_highlight": float,
    "w_dark": float,
    "fg_alpha_thr": float,
    "fg_extra_rays": int,
    "w_fg_extra": float,
    "patch_every": int,
    "patch_size": int,
    "patch_samples": int,
    "w_patch_chb": float,
    "w_patch_dssim": float,
    "w_patch_grad": float,
    "module_ramp_steps": int,
    "aux_roughness_scale": float,
    "aux_base_color_scale": float,
    "aux_roughness_evidence_tau_frac": float,
    "aux_roughness_max_ratio": float,
    "aux_base_color_max_ratio": float,
}


def load_config(path):
    txt = open(path).read()
    try:
        import yaml
        return yaml.safe_load(txt) or {}
    except Exception:
        return json.loads(txt)


def recap_source_dir(scene, data_root, repo_root):
    candidates = []
    if data_root:
        p = os.path.abspath(data_root)
        candidates += [os.path.join(p, f"{scene}_relight", "fireplace"),
                       os.path.join(p, "AboutData", f"{scene}_relight", "fireplace")]
    candidates += [os.path.join(repo_root, "data", "AboutData", f"{scene}_relight", "fireplace"),
                   os.path.join(repo_root, "data_splits", f"{scene}_relight", "fireplace")]
    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "transforms_train.json")):
            return os.path.abspath(c)
    return candidates[0] if candidates else os.path.join(repo_root, "data_splits", f"{scene}_relight", "fireplace")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Train IR-HGP with the official IRGS Synthetic4Relight/TensoIR budget (50k geometry + 20k inverse rendering).",
        epilog="Examples:\n"
               "  bash train.sh --dataset tensoir --scene lego\n"
               "  bash train.sh --dataset syn4relight --scene all\n"
               "  bash train.sh --dataset tensoir --scene lego --no_prior\n"
               "  bash train.sh --dataset tensoir --scene all --dry_run",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["auto", "native", "legacy"], default="auto",
                    help="backend selection: auto (default: Synthetic4Relight uses the native IRGS-trunk backend; TensoIR/ReCap use legacy), native, legacy")
    ap.add_argument("--dataset", required=True, help="tensoir | syn4relight | recap")
    ap.add_argument("--scene", default="all", help="scene name or 'all' (official scene list per dataset)")
    ap.add_argument("--data_root", default=None, help="official dataset root (directory containing scene folders)")
    ap.add_argument("--output_root", default=None, help="output root (default: <repo>/outputs/benchmark_update)")
    ap.add_argument("--env_root", default=None, help="environment-map root (only used for validation/planning)")
    ap.add_argument("--geometry_iterations", type=int, default=None, help="Ref-Gaussian stage iterations (default 50000 for Syn4/TensoIR, 30000 for ReCap)")
    ap.add_argument("--iterations", type=int, default=None, help="stage-2 inverse rendering iterations (default 20000 for Syn4/TensoIR, 10000 for ReCap)")
    ap.add_argument("--warmup_iterations", type=int, default=None, help="Synthetic4Relight official IRGS warm-up iterations (default 15000)")
    ap.add_argument("--start_checkpoint", default=None, help="Synthetic4Relight existing IRGS warm-up checkpoint (skips geometry and warm-up)")
    ap.add_argument("--refgs_ckpt", default=None, help="existing Ref-Gaussian geometry checkpoint to load explicitly")
    ap.add_argument("--prior_npz", default=None, help="existing fused public-prior .npz")
    ap.add_argument("--no_prior", action="store_true", help="explicitly run without the public illumination prior")
    ap.add_argument("--skip_geometry", action="store_true", help="reuse existing geometry checkpoint; never run stage 1")
    ap.add_argument("--resume", action="store_true", help="resume stage 2 from the latest point_cloud/iteration_*/training_state.pt (or legacy model_dir/training_state.pt)")
    ap.add_argument("--resume_checkpoint", default=None, help="explicit training_state.pt path for resume (overrides --resume discovery)")
    ap.add_argument("--config", default=None, help="override benchmark config path")
    ap.add_argument("--no_clearcoat", action="store_true", help="disable clearcoat through train.py --no_clearcoat")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value for child jobs (default: inherit; never forced to 0)")
    ap.add_argument("--prior_calibration", default=None, help="calibration JSON for LuxDiT prior manifest")
    ap.add_argument("--luxdit_repo", default=None, help="LuxDiT repo path (default $LUXDIT_REPO)")
    ap.add_argument("--luxdit_weights", default=None, help="LuxDiT/CogVideoX weight root (default $LUXDIT_WEIGHTS)")
    ap.add_argument("--luxdit_python", default=None, help="LuxDiT Python interpreter (default $LUXDIT_PYTHON)")
    ap.add_argument("--dry_run", action="store_true", help="print full commands, paths and budgets; no GPU work")
    ap.add_argument("--test_tuned", action="store_true",
                    help="mark output metadata as TEST_TUNED / PER_SCENE_ORACLE")
    for _key, _typ in TRAIN_OVERRIDE_TYPES.items():
        ap.add_argument("--" + _key, type=_typ, default=None, help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def _child_env(a, repo_root):
    env = os.environ.copy()
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    elif not env.get("CUDA_VISIBLE_DEVICES"):
        print("[train] note: CUDA_VISIBLE_DEVICES is unset; PyTorch will use the default visible device. "
              "On multi-GPU hosts export CUDA_VISIBLE_DEVICES to the desired GPU id/UUID.", file=sys.stderr, flush=True)
    irgs_root = env.get("IRGS_ROOT") or os.path.join(repo_root, "submodules", "IRGS")
    env["IRGS_ROOT"] = irgs_root
    env["PYTHONPATH"] = irgs_root + os.pathsep + repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env, irgs_root


def _fmt_cmd(cmd):
    return " ".join(shlex.quote(str(x)) for x in cmd)


def run_scene(a, dataset, scene, repo_root, output_root, cfg, config_path, geom_iter, iters, env, irgs_root):
    spec = bd.dataset_spec(dataset)
    stage2_dir = spec["stage2_dir"]
    if dataset == "recap":
        base_out = os.path.join(output_root, "recap", scene)
        model_dir = os.path.join(base_out, "irhgp_10k")
        refgs_dir = os.path.join(base_out, "refgs")
        source = recap_source_dir(scene, a.data_root, repo_root)
        cache_info = None
    else:
        base_out = os.path.join(output_root, dataset, scene)
        model_dir = os.path.join(base_out, stage2_dir)
        refgs_dir = os.path.join(base_out, "refgs")
        source = None
        cache_info = None
    data_report = None
    if dataset != "recap":
        sdir, root = bd.scene_dir_for(dataset, scene, a.data_root, repo_root)
        if a.dry_run:
            data_report = bd.validate_scene(dataset, scene, a.data_root, a.env_root, repo_root,
                                            sample_check=False)
            cache_dir = bd.cache_dir_for(dataset, scene, output_root)
            source = cache_dir
            stage1_source = bd.stage1_source_dir(dataset, scene, output_root)
        else:
            data_report = bd.validate_scene(dataset, scene, a.data_root, a.env_root, repo_root,
                                            sample_check=True)
            if not data_report["available"]:
                raise RuntimeError("dataset validation failed for %s/%s: %s" % (dataset, scene, "; ".join(data_report["errors"][:5])))
            cache_info = bd.ensure_cache(dataset, scene, a.data_root, output_root, need_train=True, repo_root=repo_root)
            cache_dir = cache_info["cache_dir"]
            source = cache_dir
            stage1_source = cache_info["stage1_source"]
    else:
        src_path = source
        if not (os.path.isdir(src_path) and os.path.exists(os.path.join(src_path, "transforms_train.json"))):
            if a.dry_run:
                print(f"[dry-run] WARNING: ReCap split folder not found: {src_path}")
            else:
                raise FileNotFoundError(f"ReCap split folder missing: {src_path}. Prepare data_splits with scripts/prepare_data.py.")
        cache_dir = src_path
        stage1_source = src_path

    refgs_path = os.path.abspath(a.refgs_ckpt) if a.refgs_ckpt else os.path.join(refgs_dir, f"chkpnt{geom_iter}.pth")
    final_iter = iters
    expected_final_pc = os.path.join(model_dir, "point_cloud", f"iteration_{final_iter}", "point_cloud.ply")
    expected_final_state = final_training_state_path(model_dir, final_iter)

    # ---------------- prior plan ----------------
    prior_plan = None
    prior_path = None
    prior_mode_none = False
    if a.no_prior:
        prior_mode_none = True
    elif a.prior_npz:
        prior_path = os.path.abspath(a.prior_npz)
        if not a.dry_run and not os.path.exists(prior_path):
            raise FileNotFoundError("prior npz not found: " + prior_path)
    elif dataset == "recap":
        clean_prior = os.path.join(repo_root, "prior_cache", f"prior_luxdit_{scene}_fireplace.npz")
        if os.path.exists(clean_prior):
            prior_path = clean_prior
        elif a.dry_run:
            print(f"[recap] WARNING: no clean public-prior file found at {clean_prior}; an actual run without "
                  f"--no_prior/--prior_npz will fail instead of silently disabling the prior.", flush=True)
            prior_plan = None
        else:
            raise RuntimeError(
                f"ReCap prior not found at {clean_prior}. Pass --prior_npz PATH to use a prior, or pass "
                "--no_prior explicitly to run the no-prior ablation. Automatic silent fallback to no-prior is disabled.")
    else:
        pp = bp.prior_paths(dataset, scene, output_root)
        if os.path.exists(pp["npz"]):
            prior_path = pp["npz"]
            print(f"[prior] reuse existing public prior: {prior_path}", flush=True)
        elif a.dry_run:
            prior_plan = bp.plan_and_prepare_prior(dataset, scene, a.data_root, output_root, repo_root,
                                                   a.prior_calibration, a.luxdit_repo, a.luxdit_weights,
                                                   a.luxdit_python, dry_run=True)
            prior_path = prior_plan["prior_npz"]
        else:
            prior_plan = bp.plan_and_prepare_prior(dataset, scene, a.data_root, output_root, repo_root,
                                                   a.prior_calibration, a.luxdit_repo, a.luxdit_weights,
                                                   a.luxdit_python, dry_run=False)
            prior_path = prior_plan["prior_npz"]

    # ---------------- stage 1 plan ----------------
    stage1_cmd = None
    reuse_geometry = False
    if a.refgs_ckpt:
        if not a.dry_run and not os.path.isfile(refgs_path):
            raise FileNotFoundError("--refgs_ckpt not found: " + refgs_path)
        stage1_note = "use explicit --refgs_ckpt"
    elif a.skip_geometry:
        if not a.dry_run and not os.path.isfile(refgs_path):
            raise FileNotFoundError("--skip_geometry requested but checkpoint missing: " + refgs_path)
        stage1_note = "skip stage 1 (reuse geometry checkpoint)"
        reuse_geometry = True
    elif os.path.isfile(refgs_path):
        stage1_note = "reuse existing geometry checkpoint (stage 1 already complete)"
        reuse_geometry = True
    else:
        stage1_note = "run official IRGS train_refgaussian.py"
        stage1_cmd = [sys.executable, "train_refgaussian.py",
                      "-s", stage1_source, "-m", refgs_dir,
                      "--eval", "-w", "--lambda_mask_entropy", "0.05",
                      "--iterations", str(geom_iter),
                      "--checkpoint_iterations", str(geom_iter)]

    # ---------------- stage 2 command ----------------
    train_cfg = cfg.get("train", {})
    save_list = train_cfg.get("save_iterations", [final_iter])
    extra_parts = []
    if a.resume or a.resume_checkpoint:
        if a.resume_checkpoint:
            ts = os.path.abspath(a.resume_checkpoint)
        else:
            ts = find_latest_training_state(model_dir, max_iteration=final_iter)
        if ts is None:
            searched = os.path.join(model_dir, "point_cloud", "iteration_*", "training_state.pt")
            if not a.dry_run:
                raise FileNotFoundError(
                    f"--resume requested but no training_state.pt found under {searched} or legacy "
                    f"{os.path.join(model_dir, 'training_state.pt')}")
            ts = os.path.join(model_dir, "point_cloud", f"iteration_<latest_<= {final_iter}>", "training_state.pt")
        elif not a.dry_run and not os.path.isfile(ts):
            raise FileNotFoundError("--resume checkpoint not found: " + ts)
        if not a.dry_run:
            ck_iter = read_state_iteration(ts)
            if ck_iter is None:
                raise RuntimeError(f"Could not verify the stored 'iteration' in resume checkpoint: {ts}")
            if ck_iter > final_iter:
                raise RuntimeError(f"Resume checkpoint iteration {ck_iter} exceeds the target iteration {final_iter}: {ts}")
            if ck_iter >= final_iter:
                raise RuntimeError(f"Resume checkpoint is already at iteration {ck_iter} (target {final_iter}); "
                                   "nothing to resume. Pass a checkpoint before the target or raise --iterations.")
        print(f"[train] resume from {ts}", flush=True)
        extra_parts += ["--resume_checkpoint", ts]
    if a.iterations is not None:
        saves = sorted(set([int(x) for x in save_list if isinstance(x, (int, float)) and int(x) < final_iter] + [int(final_iter)]))
        extra_parts += ["--save_iterations"] + [str(x) for x in saves] + ["--checkpoint_iterations"] + [str(x) for x in saves]

    stage2_cmd = [sys.executable, os.path.join(repo_root, "train.py"),
                  "-s", source, "-m", model_dir, "--config", config_path,
                  "--refgs_ckpt", refgs_path]
    if prior_mode_none:
        stage2_cmd += ["--prior_mode", "none"]
    elif prior_path:
        stage2_cmd += ["--prior_npz", prior_path]
    if a.no_clearcoat:
        stage2_cmd += ["--no_clearcoat"]
    if a.iterations is not None:
        stage2_cmd += ["--iterations", str(final_iter)]
    if extra_parts:
        stage2_cmd += ["--extra", " ".join(extra_parts)]

    # ---------------- report / dry run ----------------
    if a.dry_run:
        print("=" * 78)
        print(f"[dry-run] dataset={dataset} ({spec['name']}) scene={scene}")
        print(f"  data_root={data_report['data_root'] if data_report else os.path.dirname(source)}")
        print(f"  scene_dir={data_report['scene_dir'] if data_report else source}")
        if data_report:
            print(f"  data_available={data_report['available']} counts={data_report['counts']}")
            if data_report.get("errors"):
                for e in data_report["errors"][:3]:
                    print("  [dry-run] WARNING:", e)
        print(f"  config={config_path}")
        print(f"  budget: geometry_iterations={geom_iter} (stage1 final chkpnt{geom_iter}.pth), "
              f"iterations={final_iter}, save_iterations={save_list}")
        if cache_dir:
            print(f"  cache_dir={cache_dir}")
        print(f"  stage1_source={stage1_source}")
        print(f"  geometry_dir={refgs_dir}")
        print(f"  refgs_ckpt={refgs_path}  [{stage1_note}]")
        if stage1_cmd:
            print(f"  stage1_cmd (cwd={irgs_root}, CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}):")
            print("    " + _fmt_cmd(stage1_cmd))
        if prior_plan:
            print(f"  prior_plan: public LuxDiT prior -> {prior_plan['prior_npz']}")
            for w in prior_plan.get("warnings", []):
                print("    WARNING:", w)
            for c in prior_plan["commands"]:
                print("    prior_cmd: " + c)
        elif prior_mode_none:
            print("  prior: disabled (--no_prior or ReCap no-prior default)")
        elif prior_path:
            print(f"  prior: {prior_path}")
        print(f"  model_dir={model_dir}")
        print(f"  stage2_cmd (cwd={repo_root}, CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}):")
        print("    " + _fmt_cmd(stage2_cmd))
        print(f"  expected_final_checkpoint={expected_final_pc}")
        print(f"  expected_final_training_state={expected_final_state}")
        if not os.path.exists(expected_final_pc):
            print("  [dry-run] note: final checkpoint does not exist yet (expected after training)")
        return 0

    # ---------------- actual execution ----------------
    print(f"[train] {dataset}/{scene}: geometry_iters={geom_iter} stage2_iters={final_iter} "
          f"model_dir={model_dir} source={source}", flush=True)
    if not os.path.isdir(irgs_root):
        raise RuntimeError("IRGS_ROOT not found: " + irgs_root + " (clone PF/IRGS c484710 and set IRGS_ROOT)")
    os.makedirs(refgs_dir, exist_ok=True)
    if stage1_cmd is not None:
        print("[train] stage 1 geometry:", _fmt_cmd(stage1_cmd), flush=True)
        r = subprocess.run(stage1_cmd, cwd=irgs_root, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"stage-1 train_refgaussian.py failed (rc={r.returncode})")
        if not os.path.isfile(refgs_path):
            raise RuntimeError(f"stage 1 finished but {refgs_path} was not created; check train_refgaussian.py")
    elif not os.path.isfile(refgs_path):
        raise FileNotFoundError("Ref-Gaussian geometry checkpoint missing: " + refgs_path)
    print("[train] geometry checkpoint:", refgs_path, flush=True)

    os.makedirs(model_dir, exist_ok=True)
    print("[train] stage 2 inverse rendering:", _fmt_cmd(stage2_cmd), flush=True)
    r = subprocess.run(stage2_cmd, cwd=repo_root, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"stage-2 train.py failed (rc={r.returncode})")
    final_state_ok = os.path.isfile(expected_final_state) or os.path.isfile(os.path.join(model_dir, "training_state.pt"))
    if not os.path.isfile(expected_final_pc) or not final_state_ok:
        raise RuntimeError(
            f"stage 2 finished but expected final outputs were not saved: {expected_final_pc}, "
            f"{expected_final_state} (or legacy {os.path.join(model_dir, 'training_state.pt')})")
    print(f"[train] done {dataset}/{scene}: final iteration {final_iter} -> {expected_final_pc}", flush=True)
    return 0


def main(argv=None):
    a = parse_args(argv)
    for attr in ("data_root", "env_root", "config", "refgs_ckpt", "prior_npz"):
        v = getattr(a, attr, None)
        if isinstance(v, str) and v:
            setattr(a, attr, os.path.abspath(v))
    try:
        dataset = bd.normalize_dataset(a.dataset)
        scenes = bd.expand_scene_arg(dataset, a.scene)
    except ValueError as e:
        raise SystemExit(f"[train] error: {e}")
    repo_root = bd.repo_root_from_script()
    output_root = os.path.abspath(a.output_root or os.path.join(repo_root, "outputs", "benchmark_update"))
    if len(scenes) > 1 and (a.refgs_ckpt or a.prior_npz):
        raise SystemExit("[train] error: --refgs_ckpt/--prior_npz are only allowed with a single --scene")
    spec = bd.dataset_spec(dataset)
    backend = getattr(a, "backend", "auto")
    if dataset != "syn4relight" and backend == "native":
        raise SystemExit("[train] error: --backend native is only supported for Synthetic4Relight; TensoIR/ReCap use the existing backend")
    selected_backend = "native" if (dataset == "syn4relight" and backend in ("auto", "native")) else "legacy"
    if selected_backend == "native":
        env, irgs_root = _child_env(a, repo_root)
        print(f"[train] dataset={dataset} scenes={scenes} output_root={output_root} backend=native "
              f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}", flush=True)
        from irhgp.native.trainer import run_native_training
        rc_all = 0
        for scene in scenes:
            try:
                rc_all = run_native_training(a, dataset, scene, repo_root, output_root, env, irgs_root) or rc_all
            except Exception as e:
                if a.dry_run:
                    print(f"[dry-run] WARNING: could not fully plan {dataset}/{scene}: {e}")
                else:
                    print(f"[train] ERROR {dataset}/{scene}: {e}", file=sys.stderr, flush=True)
                    rc_all = 1
                    break
        if a.dry_run:
            print("[dry-run] completed; nothing was executed and no GPU was used.")
        return rc_all
    if dataset == "syn4relight":
        from irhgp.native import compat as native_compat
        for scene in scenes:
            mdir = os.path.join(output_root, dataset, scene, spec["stage2_dir"])
            if native_compat.model_dir_has_native(mdir):
                raise SystemExit("[train] error: found native IR-HGP Synthetic4Relight checkpoint under %s; "
                                 "use --backend native or choose a different --output_root to avoid mixing outputs." % mdir)
    if a.config:
        config_path = os.path.abspath(a.config)
    elif dataset == "recap":
        config_path = os.path.join(repo_root, "configs", "default.yaml")
    elif dataset == "syn4relight":
        config_path = os.path.join(repo_root, "configs", "syn4relight_legacy.yaml")
    else:
        config_path = os.path.join(repo_root, "configs", f"{dataset}.yaml")
    if not os.path.isfile(config_path):
        raise SystemExit(f"[train] error: config not found: {config_path}")
    cfg = load_config(config_path)
    geom_iter = int(a.geometry_iterations or cfg.get("geometry_iterations", spec["geometry_iterations"]))
    iters = int(a.iterations or cfg.get("train", {}).get("iterations", spec["iterations"]))
    env, irgs_root = _child_env(a, repo_root)
    print(f"[train] dataset={dataset} scenes={scenes} output_root={output_root} backend=legacy "
          f"budget=geometry:{geom_iter} + stage2:{iters} CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}",
          flush=True)
    rc_all = 0
    for scene in scenes:
        try:
            rc = run_scene(a, dataset, scene, repo_root, output_root, cfg, config_path, geom_iter, iters, env, irgs_root)
            rc_all = rc_all or rc
        except Exception as e:
            if a.dry_run:
                print(f"[dry-run] WARNING: could not fully plan {dataset}/{scene}: {e}")
            else:
                print(f"[train] ERROR {dataset}/{scene}: {e}", file=sys.stderr, flush=True)
                rc_all = 1
                break
    if a.dry_run:
        print("[dry-run] completed; nothing was executed and no GPU was used.")
    return rc_all


if __name__ == "__main__":
    sys.exit(main())

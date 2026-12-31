#!/usr/bin/env python3
"""Synthetic4Relight training backend: RefGS geometry 50k -> IRGS warm-up 15k -> IR-HGP refinement 5k.

Official IRGS is used as a read-only dependency; our audited training/evaluation core is layered
through an isolated runtime directory (irgs_runtime.ensure_readonly_runtime).  The final 5k stage
inherits the full IRGS optimizer/Adam state and runs the exact algorithm used for the released
Synthetic4Relight results.
"""
import hashlib
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import benchmark_data as bd
import benchmark_prior as bp
from irhgp.native import compat, irgs_runtime

TRAIN_OVERRIDE_KEYS = (
    "envmap_resolution", "lambda_base_color_smooth", "lambda_roughness_smooth",
    "diffuse_sample_num", "envmap_cubemap_lr", "lambda_light_smooth", "lambda_light",
    "init_roughness_value", "prior_weight", "prior_height", "prior_lam_multi",
    "prior_lam_dir", "prior_lam_grad", "prior_lam_local", "prior_early_stop_step",
    "lambda_parc", "w_highlight", "w_dark", "fg_alpha_thr", "fg_extra_rays",
    "w_fg_extra", "patch_every", "patch_size", "patch_samples", "w_patch_chb",
    "w_patch_dssim", "w_patch_grad", "module_ramp_steps", "aux_roughness_scale",
    "aux_base_color_scale", "aux_roughness_evidence_tau_frac", "aux_roughness_max_ratio",
    "aux_base_color_max_ratio",
)

TRAIN_DEFAULTS = {
    "envmap_resolution": 128,
    "lambda_base_color_smooth": 2.0,
    "lambda_roughness_smooth": 2.0,
    "diffuse_sample_num": 256,
    "envmap_cubemap_lr": 0.01,
    "lambda_light_smooth": 0.0005,
    "init_roughness_value": 0.6,
    "prior_weight": 0.05,
    "prior_height": 128,
    "prior_lam_multi": 1.0,
    "prior_lam_dir": 0.15,
    "prior_lam_grad": 0.10,
    "prior_lam_local": 0.25,
    "prior_early_stop_step": 0,
    "lambda_parc": 0.1,
    "w_highlight": 0.25,
    "w_dark": 0.25,
    "fg_alpha_thr": 0.5,
    "fg_extra_rays": 128,
    "w_fg_extra": 1.0,
    "patch_every": 5,
    "patch_size": 48,
    "patch_samples": 24,
    "w_patch_chb": 0.25,
    "w_patch_dssim": 0.15,
    "w_patch_grad": 0.15,
    "module_ramp_steps": 500,
    "aux_roughness_scale": 0.1,
    "aux_base_color_scale": 0.25,
    "aux_roughness_evidence_tau_frac": 0.05,
    "aux_roughness_max_ratio": 0.08,
    "aux_base_color_max_ratio": 0.2,
}
CONFIG_MARKER_NAME = ".irhgp_train_config.json"


def _effective_train_config(cfg, scene, overrides=None):
    t = dict(cfg.get("train", {}))
    if overrides:
        t.update(overrides)
    eff = {}
    for k in TRAIN_OVERRIDE_KEYS:
        if k == "lambda_light":
            eff[k] = float(t.get("lambda_light", _lambda_light(cfg, scene)))
        else:
            eff[k] = t.get(k, TRAIN_DEFAULTS[k])
    eff["aux_material_conflict_projection"] = bool(t.get("aux_material_conflict_projection", True))
    eff["prior_luminance_only"] = bool(t.get("prior_luminance_only", True))
    return eff


def _prior_descriptor(path):
    if not path:
        return None
    ap = os.path.abspath(path)
    sha = None
    if os.path.isfile(ap):
        h = hashlib.sha256()
        with open(ap, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
    return {"path": ap, "sha256": sha}


def _config_label(test_tuned, train_overrides, cfg, scene):
    if test_tuned:
        return "TEST_TUNED / PER_SCENE_ORACLE"
    base = _effective_train_config(cfg, scene, None)
    eff = _effective_train_config(cfg, scene, train_overrides)
    return "DEFAULT_FAIR_CONFIG" if eff == base else "CUSTOM_CONFIG"


def _config_fingerprint(dataset, scene, cfg, overrides, geom_iter, warmup_iter, final_iter, prior_npz, test_tuned):
    payload = {
        "dataset": dataset,
        "scene": scene,
        "backend": "native",
        "geometry_iterations": int(geom_iter),
        "warmup_iterations": int(warmup_iter),
        "iterations": int(final_iter),
        "train": _effective_train_config(cfg, scene, overrides),
        "prior": _prior_descriptor(prior_npz),
        "test_tuned": bool(test_tuned),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _existing_config_fingerprint(model_dir):
    mp = os.path.join(model_dir, CONFIG_MARKER_NAME)
    if os.path.isfile(mp):
        try:
            return json.load(open(mp)).get("config_fingerprint")
        except Exception:
            return None
    nm = os.path.join(model_dir, "native_modules.json")
    if os.path.isfile(nm):
        try:
            return json.load(open(nm)).get("config_fingerprint")
        except Exception:
            return None
    return None


def _model_dir_has_training_artifacts(model_dir):
    if not os.path.isdir(model_dir):
        return False
    for name in ("native_modules.json", "cfg_args", "cmd.txt"):
        if os.path.isfile(os.path.join(model_dir, name)):
            return True
    try:
        for name in os.listdir(model_dir):
            if name.startswith("chkpnt") and name.endswith(".pth"):
                return True
    except OSError:
        return False
    pcroot = os.path.join(model_dir, "point_cloud")
    if os.path.isdir(pcroot):
        for dp, dn, fn in os.walk(pcroot):
            if "point_cloud.ply" in fn:
                return True
    return False


def _write_config_marker(model_dir, fingerprint, config_label, test_tuned, effective_train):
    os.makedirs(model_dir, exist_ok=True)
    obj = {
        "version": 1,
        "config_fingerprint": fingerprint,
        "config_label": config_label,
        "test_tuned": bool(test_tuned),
        "train": effective_train,
    }
    with open(os.path.join(model_dir, CONFIG_MARKER_NAME), "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)


def _config_identity_args(test_tuned=False, config_fingerprint="", config_label=""):
    cmd = []
    if test_tuned:
        cmd.append("--test_tuned")
    if config_fingerprint:
        cmd += ["--config_fingerprint", str(config_fingerprint)]
    if config_label:
        cmd += ["--config_label", str(config_label)]
    return cmd


def load_config(path):
    txt = open(path).read()
    try:
        import yaml
        return yaml.safe_load(txt) or {}
    except Exception:
        return json.loads(txt)


def _fmt(cmd):
    return " ".join(shlex.quote(str(x)) for x in cmd)


def _lambda_light(cfg, scene):
    table = cfg.get("train", {}).get("lambda_light_by_scene") or cfg.get("train", {}).get("lambda_light") or {}
    if isinstance(table, dict):
        return float(table.get(scene, table.get("hotdog", 0.01)))
    return float(table)


def _base_irgs_args(cfg, scene, overrides=None):
    t = dict(cfg.get("train", {}))
    if overrides:
        t.update(overrides)
    lam_light = overrides.get("lambda_light") if overrides and "lambda_light" in overrides else _lambda_light(cfg, scene)
    return [
        "--envmap_resolution", str(t.get("envmap_resolution", 128)),
        "--lambda_base_color_smooth", str(t.get("lambda_base_color_smooth", 2)),
        "--lambda_roughness_smooth", str(t.get("lambda_roughness_smooth", 2)),
        "--diffuse_sample_num", str(t.get("diffuse_sample_num", 256)),
        "--envmap_cubemap_lr", str(t.get("envmap_cubemap_lr", 0.01)),
        "--lambda_light_smooth", str(t.get("lambda_light_smooth", 0.0005)),
        "--init_roughness_value", str(t.get("init_roughness_value", 0.6)),
        "--lambda_light", str(lam_light),
        "--train_ray",
    ]


def _stage1_cmd(source, refgs_dir, geom_iter):
    return [sys.executable, "train_refgaussian.py", "-s", source, "-m", refgs_dir,
            "--eval", "-w", "--lambda_mask_entropy", "0.05",
            "--iterations", str(int(geom_iter)), "--checkpoint_iterations", str(int(geom_iter))]


def _warmup_cmd(source, warmup_dir, refgs_ckpt, warmup_iter, cfg, scene, test_tuned=False,
                config_fingerprint="", config_label=""):
    cmd = ([sys.executable, "train.py", "-s", source, "-m", warmup_dir, "--eval",
            "--iterations", str(int(warmup_iter)), "--start_checkpoint_refgs", refgs_ckpt]
           + _base_irgs_args(cfg, scene)
           + ["--warmup_final_step", "--skip_train_eval"]
           + _config_identity_args(test_tuned, config_fingerprint, config_label))
    return cmd


def refinement_args(cfg, scene, prior_npz, overrides=None):
    """Exact IR-HGP refinement flags for Synthetic4Relight (also used by validation helpers)."""
    t = dict(cfg.get("train", {}))
    if overrides:
        t.update(overrides)
    cmd = [
        "--use_hvd",
        "--use_parc", "--lambda_parc", str(t.get("lambda_parc", 0.1)),
        "--use_highlight_dark", "--w_highlight", str(t.get("w_highlight", 0.25)),
        "--w_dark", str(t.get("w_dark", 0.25)),
        "--use_fg_sampling", "--fg_alpha_thr", str(t.get("fg_alpha_thr", 0.5)),
        "--fg_extra_rays", str(t.get("fg_extra_rays", 128)),
        "--w_fg_extra", str(t.get("w_fg_extra", 1.0)),
        "--use_patch", "--patch_every", str(t.get("patch_every", 5)),
        "--patch_size", str(t.get("patch_size", 48)),
        "--patch_samples", str(t.get("patch_samples", 24)),
        "--w_patch_chb", str(t.get("w_patch_chb", 0.25)),
        "--w_patch_dssim", str(t.get("w_patch_dssim", 0.15)),
        "--w_patch_grad", str(t.get("w_patch_grad", 0.15)),
        "--module_ramp_steps", str(t.get("module_ramp_steps", 500)),
        "--aux_roughness_scale", str(t.get("aux_roughness_scale", 0.1)),
        "--aux_base_color_scale", str(t.get("aux_base_color_scale", 0.25)),
        "--aux_roughness_evidence_tau_frac", str(t.get("aux_roughness_evidence_tau_frac", 0.05)),
        "--aux_roughness_max_ratio", str(t.get("aux_roughness_max_ratio", 0.08)),
        "--aux_base_color_max_ratio", str(t.get("aux_base_color_max_ratio", 0.2)),
        "--skip_train_eval",
    ]
    if t.get("aux_material_conflict_projection", True):
        cmd += ["--aux_material_conflict_projection"]
    if prior_npz:
        cmd += ["--use_prior", "--prior_npz", prior_npz,
                "--prior_weight", str(t.get("prior_weight", 0.05)),
                "--prior_height", str(t.get("prior_height", 128)),
                "--prior_lam_multi", str(t.get("prior_lam_multi", 1.0)),
                "--prior_lam_dir", str(t.get("prior_lam_dir", 0.15)),
                "--prior_lam_grad", str(t.get("prior_lam_grad", 0.10)),
                "--prior_lam_local", str(t.get("prior_lam_local", 0.25)),
                "--prior_early_stop_step", str(t.get("prior_early_stop_step", 0)),
                "--prior_luminance_only"]
    return cmd


def _refinement_cmd(source, model_dir, start_checkpoint, cfg, scene, prior_npz, final_iter,
                    overrides=None, test_tuned=False, refinement_start_step=None,
                    config_fingerprint="", config_label=""):
    cmd = [sys.executable, "train.py", "-s", source, "-m", model_dir, "--eval",
           "--iterations", str(int(final_iter)), "--start_checkpoint", start_checkpoint]
    if refinement_start_step is not None:
        cmd += ["--refinement_start_step", str(int(refinement_start_step))]
    cmd += _base_irgs_args(cfg, scene, overrides=overrides)
    cmd += refinement_args(cfg, scene, prior_npz, overrides=overrides)
    cmd += _config_identity_args(test_tuned, config_fingerprint, config_label)
    return cmd

def _resolve_prior(a, dataset, scene, output_root):
    if getattr(a, "no_prior", False):
        return None, None
    if getattr(a, "prior_npz", None):
        p = os.path.abspath(a.prior_npz)
        if not a.dry_run and not os.path.isfile(p):
            raise FileNotFoundError("--prior_npz not found: " + p)
        return p, None
    pp = bp.prior_paths(dataset, scene, output_root)
    if os.path.isfile(pp["npz"]):
        print("[irhgp-native] reuse existing public prior: " + pp["npz"], flush=True)
        return pp["npz"], None
    if a.dry_run:
        try:
            plan = bp.plan_and_prepare_prior(dataset, scene, a.data_root, output_root, REPO_ROOT,
                                             a.prior_calibration, a.luxdit_repo, a.luxdit_weights,
                                             a.luxdit_python, dry_run=True)
            return plan["prior_npz"], plan
        except Exception as e:
            return pp["npz"], {"warnings": ["prior plan unavailable: %s" % e], "commands": []}
    plan = bp.plan_and_prepare_prior(dataset, scene, a.data_root, output_root, REPO_ROOT,
                                     a.prior_calibration, a.luxdit_repo, a.luxdit_weights,
                                     a.luxdit_python, dry_run=False)
    return plan["prior_npz"], plan


def _existing_refgs(a, refgs_dir, geom_iter):
    if getattr(a, "refgs_ckpt", None):
        p = os.path.abspath(a.refgs_ckpt)
        if not a.dry_run and not os.path.isfile(p):
            raise FileNotFoundError("--refgs_ckpt not found: " + p)
        return p
    return os.path.join(refgs_dir, "chkpnt%d.pth" % int(geom_iter))


def run_native_training(a, dataset, scene, repo_root, output_root, env, irgs_root):
    """Run one Synthetic4Relight scene; returns 0 on success (raises on real errors)."""
    if dataset != "syn4relight":
        raise RuntimeError("The IR-HGP native training backend supports Synthetic4Relight only.")
    spec = bd.dataset_spec(dataset)
    config_path = os.path.abspath(a.config or os.path.join(repo_root, "configs", "syn4relight.yaml"))
    if not os.path.isfile(config_path):
        raise FileNotFoundError("config not found: " + config_path)
    cfg = load_config(config_path)
    geom_iter = int(getattr(a, "geometry_iterations", None) or cfg.get("geometry_iterations", spec["geometry_iterations"]))
    warmup_iter = int(getattr(a, "warmup_iterations", None) or cfg.get("warmup_iterations", 15000))
    final_iter = int(getattr(a, "iterations", None) or cfg.get("iterations", spec["iterations"]))
    if final_iter <= warmup_iter and not (getattr(a, "start_checkpoint", None) or getattr(a, "resume", False)
                                          or getattr(a, "resume_checkpoint", None)):
        raise RuntimeError("final iterations (%d) must exceed warm-up iterations (%d)" % (final_iter, warmup_iter))
    base_out = os.path.join(output_root, dataset, scene)
    model_dir = os.path.join(base_out, spec["stage2_dir"])
    refgs_dir = os.path.join(base_out, "refgs")
    warmup_dir = os.path.join(base_out, "irgs_warmup")
    expected_pc = os.path.join(model_dir, "point_cloud", "iteration_%d" % final_iter, "point_cloud.ply")
    expected_ckpt = os.path.join(model_dir, "chkpnt%d.pth" % final_iter)

    # Data validation / preparation chain (reuses the public Synthetic4Relight cache + official raw stage1 source).
    sdir, data_root = bd.scene_dir_for(dataset, scene, a.data_root, repo_root)
    if a.dry_run:
        data_report = bd.validate_scene(dataset, scene, a.data_root, a.env_root, repo_root, sample_check=False)
        cache_dir = bd.cache_dir_for(dataset, scene, output_root)
        source = bd.stage1_source_dir(dataset, scene, output_root)
        stage1_source = source
    else:
        data_report = bd.validate_scene(dataset, scene, a.data_root, a.env_root, repo_root, sample_check=True)
        if not data_report.get("available"):
            raise RuntimeError("dataset validation failed for %s/%s: %s" % (dataset, scene, "; ".join(data_report.get("errors", [])[:5])))
        cache_info = bd.ensure_cache(dataset, scene, a.data_root, output_root, need_train=True, repo_root=repo_root)
        cache_dir = cache_info["cache_dir"]
        source = cache_info["stage1_source"]
        stage1_source = source
        if "Synthetic4Relight" not in source:
            raise RuntimeError("native IRGS stage requires the Synthetic4Relight source path marker; got: " + source)

    # Refuse output mixing with the existing legacy IR-HGP Synthetic4Relight checkpoints.
    fmt = compat.detect_model_format(model_dir, final_iter)
    legacy_present = compat.model_dir_has_legacy(model_dir)
    if legacy_present and not a.dry_run:
        raise RuntimeError(
            "found legacy IR-HGP Synthetic4Relight checkpoint under %s; refusing to mix outputs. "
            "Use `--backend legacy` to continue the legacy trainer or choose a different --output_root." % model_dir)
    if legacy_present and a.dry_run:
        print("[dry-run] WARNING: legacy IR-HGP checkpoint found under %s; a real native run will refuse to mix outputs "
              "(use --backend legacy or a different --output_root)." % model_dir)
    if fmt == "ambiguous":
        raise RuntimeError("model directory has mixed legacy/native markers: " + model_dir)

    resume_ckpt = None
    if getattr(a, "start_checkpoint", None):
        resume_ckpt = os.path.abspath(a.start_checkpoint)
        if not a.dry_run and not os.path.isfile(resume_ckpt):
            raise FileNotFoundError("--start_checkpoint not found: " + resume_ckpt)
    elif getattr(a, "resume_checkpoint", None):
        resume_ckpt = os.path.abspath(a.resume_checkpoint)
        if not a.dry_run and not os.path.isfile(resume_ckpt):
            raise FileNotFoundError("--resume_checkpoint not found: " + resume_ckpt)
    elif getattr(a, "resume", False):
        it, p = compat.latest_native_checkpoint(model_dir, max_iteration=final_iter)
        if p is None:
            raise FileNotFoundError("--resume requested but no native chkpnt<iter>.pth (< %d) found under %s" % (final_iter, model_dir))
        resume_ckpt = p
    if resume_ckpt:
        ck_it = compat.checkpoint_iteration_from_name(resume_ckpt)
        if ck_it is not None and ck_it >= final_iter:
            raise RuntimeError("resume/start checkpoint iteration %d >= target iterations %d" % (ck_it, final_iter))

    prior_npz, prior_plan = _resolve_prior(a, dataset, scene, output_root)

    runtime_root = irgs_runtime.runtime_root_for(output_root)
    env_child = irgs_runtime.child_env(runtime_root, repo_root, env, gpu=getattr(a, "gpu", None))
    train_overrides = {k: getattr(a, k, None) for k in TRAIN_OVERRIDE_KEYS if getattr(a, k, None) is not None}
    test_tuned = bool(getattr(a, "test_tuned", False))
    config_label = _config_label(test_tuned, train_overrides, cfg, scene)
    config_fingerprint = _config_fingerprint(dataset, scene, cfg, train_overrides,
                                             geom_iter, warmup_iter, final_iter, prior_npz, test_tuned)
    effective_train = _effective_train_config(cfg, scene, train_overrides)

    # Build the stage plan.
    stage1_cmd = None
    warmup_cmd = None
    refgs_ckpt = None
    warmup_ckpt = None
    if resume_ckpt:
        start_refine = resume_ckpt
        start_note = "resume/explicit start checkpoint"
    else:
        refgs_ckpt = _existing_refgs(a, refgs_dir, geom_iter)
        need_stage1 = not os.path.isfile(refgs_ckpt) if not a.dry_run else not (getattr(a, "refgs_ckpt", None) and os.path.isfile(refgs_ckpt))
        if getattr(a, "skip_geometry", False) and not a.dry_run and not os.path.isfile(refgs_ckpt):
            raise FileNotFoundError("--skip_geometry requested but geometry checkpoint missing: " + refgs_ckpt)
        if need_stage1 and not getattr(a, "skip_geometry", False):
            stage1_cmd = _stage1_cmd(stage1_source, refgs_dir, geom_iter)
        warmup_ckpt = os.path.join(warmup_dir, "chkpnt%d.pth" % warmup_iter)
        if not os.path.isfile(warmup_ckpt) or a.dry_run:
            warmup_cmd = _warmup_cmd(source, warmup_dir, refgs_ckpt, warmup_iter, cfg, scene,
                                     test_tuned=test_tuned, config_fingerprint=config_fingerprint,
                                     config_label=config_label)
        start_refine = warmup_ckpt
        start_note = "official IRGS warm-up checkpoint"

    refine_cmd = _refinement_cmd(source, model_dir, start_refine, cfg, scene, prior_npz, final_iter,
                                 overrides=train_overrides, test_tuned=test_tuned,
                                 refinement_start_step=warmup_iter,
                                 config_fingerprint=config_fingerprint, config_label=config_label)

    existing_fp = _existing_config_fingerprint(model_dir)
    has_artifacts = _model_dir_has_training_artifacts(model_dir)
    conflict_msg = None
    if existing_fp is not None and existing_fp != config_fingerprint:
        conflict_msg = ("model directory %s was created with a different training config fingerprint "
                        "(%s != %s); refusing to reuse or overwrite. Use a different --output_root."
                        % (model_dir, existing_fp, config_fingerprint))
    elif existing_fp is None and has_artifacts:
        conflict_msg = ("model directory %s contains training artifacts without a config fingerprint; "
                        "refusing to reuse or overwrite. Use a different --output_root." % model_dir)
    if conflict_msg:
        if a.dry_run:
            print("[dry-run] WARNING:", conflict_msg, flush=True)
        else:
            raise RuntimeError(conflict_msg)

    if a.dry_run:
        print("=" * 78)
        print("[dry-run] dataset=%s (%s) scene=%s backend=native-IRGS-trunk" % (dataset, spec["name"], scene))
        print("  data_root=%s scene_dir=%s" % (data_report.get("data_root"), data_report.get("scene_dir")))
        print("  data_available=%s counts=%s" % (data_report.get("available"), data_report.get("counts")))
        for e in data_report.get("errors", [])[:3]:
            print("  [dry-run] WARNING:", e)
        print("  cache_dir=%s" % cache_dir)
        print("  source(stage1/IRGS data)=%s (read-only dataset view)" % source)
        print("  read_only_irgs=%s" % irgs_root)
        if not os.path.isdir(irgs_root):
            print("  [dry-run] WARNING: IRGS_ROOT does not exist yet: %s" % irgs_root)
        else:
            try:
                compat.check_irgs_checkout(irgs_root, allow_unknown_commit=compat.allow_unknown_irgs_commit())
                print("  irgs_check=OK")
            except Exception as e:
                print("  [dry-run] WARNING: IRGS check:", e)
        print("  isolated_runtime=%s (built from read-only IRGS; original source is never modified)" % runtime_root)
        print("  budget: geometry=%d, irgs_warmup=%d, native_refinement=%d (stage2 total=%d)" %
              (geom_iter, warmup_iter, max(0, final_iter - warmup_iter), final_iter))
        print("  config=%s" % config_path)
        if prior_plan:
            for w in prior_plan.get("warnings", []):
                print("    prior WARNING:", w)
            for c in prior_plan.get("commands", []):
                print("    prior_cmd:", c)
            print("  prior=%s" % prior_npz)
        elif prior_npz:
            print("  prior=%s" % prior_npz)
        else:
            print("  prior=disabled (--no_prior)")
        print("  refgs_dir=%s" % refgs_dir)
        print("  warmup_dir=%s" % warmup_dir)
        print("  model_dir=%s" % model_dir)
        print("  test_tuned=%s train_overrides=%s" % (test_tuned, train_overrides))
        print("  config_label=%s config_fingerprint=%s" % (config_label, config_fingerprint))
        print("  refine_start=%s (%s)" % (start_refine, start_note))
        if stage1_cmd:
            print("  stage1_cmd (cwd=%s, CUDA_VISIBLE_DEVICES=%s):" % (runtime_root, env_child.get("CUDA_VISIBLE_DEVICES")))
            print("    " + _fmt(stage1_cmd))
        else:
            print("  stage1: reuse %s" % refgs_ckpt)
        if warmup_cmd:
            print("  warmup_cmd (cwd=%s):" % runtime_root)
            print("    " + _fmt(warmup_cmd))
        else:
            print("  warmup: reuse %s" % warmup_ckpt)
        print("  refinement_cmd (cwd=%s):" % runtime_root)
        print("    " + _fmt(refine_cmd))
        print("  expected_final_checkpoint=%s" % expected_pc)
        return 0

    _write_config_marker(model_dir, config_fingerprint, config_label, test_tuned, effective_train)
    if os.path.isfile(expected_pc) and os.path.isfile(expected_ckpt):
        print("[irhgp-native] %s/%s already complete: %s" % (dataset, scene, expected_pc), flush=True)
        return 0

    irgs_runtime.ensure_readonly_runtime(irgs_root, runtime_root, verbose=True)
    print("[irhgp-native] %s/%s model_dir=%s prior=%s" % (dataset, scene, model_dir, prior_npz or "disabled"), flush=True)
    if stage1_cmd is not None:
        os.makedirs(refgs_dir, exist_ok=True)
        print("[irhgp-native] stage 1 geometry (50k):", _fmt(stage1_cmd), flush=True)
        r = subprocess.run(stage1_cmd, cwd=runtime_root, env=env_child)
        if r.returncode != 0:
            raise RuntimeError("Ref-Gaussian geometry stage failed rc=%d" % r.returncode)
        if not os.path.isfile(refgs_ckpt):
            raise RuntimeError("geometry stage did not produce " + refgs_ckpt)
    else:
        print("[irhgp-native] reuse geometry checkpoint:", refgs_ckpt, flush=True)
    if warmup_cmd is not None:
        os.makedirs(warmup_dir, exist_ok=True)
        print("[irhgp-native] IRGS warm-up (15k semantics, final step included):", _fmt(warmup_cmd), flush=True)
        r = subprocess.run(warmup_cmd, cwd=runtime_root, env=env_child)
        if r.returncode != 0:
            raise RuntimeError("IRGS warm-up stage failed rc=%d" % r.returncode)
        if not os.path.isfile(warmup_ckpt):
            raise RuntimeError("IRGS warm-up did not produce " + warmup_ckpt)
        # Verify semantic consistency: standalone warm-up checkpoint has N optimizer steps at saved iteration N.
        _verify_warmup_checkpoint(warmup_ckpt, warmup_iter)
    else:
        print("[irhgp-native] resume from existing checkpoint:", start_refine, flush=True)
    os.makedirs(model_dir, exist_ok=True)
    print("[irhgp-native] refinement 5k:", _fmt(refine_cmd), flush=True)
    r = subprocess.run(refine_cmd, cwd=runtime_root, env=env_child)
    if r.returncode != 0:
        raise RuntimeError("IR-HGP refinement stage failed rc=%d" % r.returncode)
    if not os.path.isfile(expected_pc) or not os.path.isfile(expected_ckpt):
        raise RuntimeError("refinement finished but expected outputs missing: %s / %s" % (expected_pc, expected_ckpt))
    meta = os.path.join(model_dir, "native_modules.json")
    if not os.path.isfile(meta):
        raise RuntimeError("refinement finished without model metadata: " + meta)
    print("[irhgp-native] done %s/%s -> %s" % (dataset, scene, model_dir), flush=True)
    return 0


def _verify_warmup_checkpoint(path, expected_iter):
    """Best-effort semantic check: saved iteration and Adam step both equal expected_iter."""
    try:
        import torch
        model_params, saved_iter = torch.load(path, map_location="cpu", weights_only=False)
        steps = set()
        for _, st in (model_params[13].get("state", {}) if len(model_params) > 13 else {}).items():
            if isinstance(st, dict) and "step" in st:
                steps.add(int(st["step"]))
        if int(saved_iter) != int(expected_iter) or (steps and max(steps) != int(expected_iter)):
            raise RuntimeError("warm-up checkpoint semantics mismatch: saved_iter=%s adam_steps=%s expected=%d"
                               % (saved_iter, sorted(steps), int(expected_iter)))
        print("[irhgp-native] warm-up checkpoint semantics OK: saved_iter=%d adam_step=%s" %
              (int(saved_iter), sorted(steps)), flush=True)
    except RuntimeError:
        raise
    except Exception as e:
        print("[irhgp-native] warm-up checkpoint verification note:", repr(e), flush=True)

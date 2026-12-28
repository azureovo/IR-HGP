#!/usr/bin/env python3
"""CPU-only checks for the IR-HGP Synthetic4Relight native backend integration."""
import hashlib
import json
import os
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO, os.path.join(REPO, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from irhgp.native import compat, irgs_runtime, evaluator, trainer


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if extra else ""))
    if not cond:
        raise AssertionError(name + " " + str(extra))


def _touch(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def test_overlay_complete():
    files = {rel for rel, _ in irgs_runtime.overlay_files()}
    need = {"arguments/__init__.py", "gaussian_renderer/__init__.py", "utils/loss_utils.py",
            "train.py", "native_ext/__init__.py", "native_ext/conventions.py", "native_ext/hvd.py",
            "native_ext/hybrid.py", "native_ext/parc.py", "native_ext/prior.py",
            "native_ext/public_prior.py", "native_ext/runtime.py", "irgs_unified_eval.py",
            "highlight_metrics.py"}
    check("native_overlay_files_complete", need <= files, sorted(need - files))
    tr = open(os.path.join(irgs_runtime.OVERLAY_DIR, "train.py")).read()
    check("native_overlay_warmup_step_flag", "warmup_final_step" in tr and "step_this_iter" in tr)
    rt = open(os.path.join(irgs_runtime.OVERLAY_DIR, "native_ext", "runtime.py")).read()
    check("native_overlay_prior_no_silent_disable", "refusing to silently disable" in rt and "return None" not in rt.split("def load_native_prior")[1].split("def query_env_world")[0])


def test_readonly_runtime():
    with tempfile.TemporaryDirectory() as d:
        irgs = os.path.join(d, "IRGS")
        required = ["train.py", "train_refgaussian.py", "scene/dataset_readers.py",
                    "submodules/diff-surfel-rasterization/x", "submodules/simple-knn/x",
                    "submodules/raytracing/x", "submodules/surfel_tracer/x",
                    "assets/bsdf_256_256.bin", "assets/env_map/envmap6.exr", "assets/env_map/envmap12.exr",
                    "lpipsPyTorch/modules/lpips.py", "arguments/__init__.py"]
        for rel in required:
            _touch(os.path.join(irgs, rel), b"orig")
        orig_train = "ORIGINAL_TRAIN_SENTINEL\n"
        _touch(os.path.join(irgs, "train.py"), orig_train.encode())
        orig_args = "ORIGINAL_ARGS_SENTINEL\n"
        _touch(os.path.join(irgs, "arguments/__init__.py"), orig_args.encode())
        before = {}
        for dp, _, fn in os.walk(irgs):
            for f in fn:
                p = os.path.join(dp, f)
                before[os.path.relpath(p, irgs)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        runtime = irgs_runtime.runtime_root_for(os.path.join(d, "out"))
        irgs_runtime.ensure_readonly_runtime(irgs, runtime, verbose=False)
        after = {}
        for dp, _, fn in os.walk(irgs):
            for f in fn:
                p = os.path.join(dp, f)
                after[os.path.relpath(p, irgs)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        check("readonly_source_unchanged", before == after)
        check("runtime_overlay_train_applied", "warmup_final_step" in open(os.path.join(runtime, "train.py")).read())
        check("runtime_source_train_unchanged", open(os.path.join(irgs, "train.py")).read() == orig_train)
        rt_file = os.path.join(runtime, "train_refgaussian.py")
        src_file = os.path.join(irgs, "train_refgaussian.py")
        check("runtime_non_overlay_link_or_copy", os.path.islink(rt_file) or os.path.samefile(rt_file, src_file) or open(rt_file,"rb").read() == open(src_file,"rb").read())
        check("runtime_has_native_ext", os.path.isfile(os.path.join(runtime, "native_ext/runtime.py")))
        check("runtime_manifest", os.path.isfile(os.path.join(runtime, irgs_runtime.MANIFEST_NAME)))
        irgs_runtime.ensure_readonly_runtime(irgs, runtime, verbose=False)
        check("runtime_reuse_ok", os.path.isfile(os.path.join(runtime, irgs_runtime.MANIFEST_NAME)))


def test_format_detection():
    with tempfile.TemporaryDirectory() as d:
        md = os.path.join(d, "irhgp_20k")
        it = 20000
        _touch(os.path.join(md, "point_cloud", "iteration_20000", "point_cloud.ply"), b"ply")
        check("format_missing_marker", compat.detect_model_format(md, it) == "unknown")
        _touch(os.path.join(md, "native_modules.json"), b"{}")
        _touch(os.path.join(md, "chkpnt20000.pth"), b"ckpt")
        check("format_native", compat.detect_model_format(md, it) == "native" and compat.model_dir_has_native(md)
              and not compat.model_dir_has_legacy(md))
        md2 = os.path.join(d, "old")
        _touch(os.path.join(md2, "point_cloud", "iteration_20000", "point_cloud.ply"), b"ply")
        _touch(os.path.join(md2, "point_cloud", "iteration_20000", "training_state.pt"), b"st")
        check("format_legacy", compat.detect_model_format(md2, it) == "legacy" and compat.model_dir_has_legacy(md2))
        md3 = os.path.join(d, "missing")
        check("format_missing", compat.detect_model_format(md3, it) == "missing")


def test_cache_key_fields():
    with tempfile.TemporaryDirectory() as d:
        md = os.path.join(d, "model")
        it = 4
        _touch(os.path.join(md, "point_cloud", "iteration_4", "point_cloud.ply"), b"ply-v1")
        _touch(os.path.join(md, "point_cloud", "iteration_4", "point_cloud1.map"), b"map-v1")
        _touch(os.path.join(md, "native_modules.json"), b'{"use_hvd": true}')
        _touch(os.path.join(md, "cfg_args"), b"cfg")
        _touch(os.path.join(md, "hvd", "hvd_latest.json"), b'{"mesh_path": "hvd_mesh_v0001.ply"}')
        _touch(os.path.join(md, "hvd", "hvd_mesh_v0001.ply"), b"mesh")
        _touch(os.path.join(md, "chkpnt4.pth"), b"ckpt")
        src = os.path.join(d, "source")
        _touch(os.path.join(src, "transforms_test.json"), b"{}")
        env_root = os.path.join(d, "env")
        e6 = _touch(os.path.join(env_root, "envmap6.exr"), b"e6")
        e12 = _touch(os.path.join(env_root, "envmap12.exr"), b"e12")
        scale = _touch(os.path.join(d, "albedo_scale.json"), b'{"1":[1,1,1],"2":[2,2,2]}')
        maps = {"envmap6": e6, "envmap12": e12}
        a = types.SimpleNamespace(num_samples=512, no_lpips=False, chunk_pixels=1024)
        base = evaluator._task_key_fields("syn4relight", "air_baloons", it, "relighting", md, src,
                                          [0, 1, 2, 3], 1, 512, 256, a, env_root, maps, scale)
        same = evaluator._task_key_fields("syn4relight", "air_baloons", it, "relighting", md, src,
                                          [0, 1, 2, 3], 1, 512, 256, a, env_root, maps, scale)
        check("cache_same_key", base[0] == same[0])
        diff_views = evaluator._task_key_fields("syn4relight", "air_baloons", it, "relighting", md, src,
                                                [0], 1, 512, 256, a, env_root, maps, scale)
        check("cache_distinguishes_views", diff_views[0] != base[0])
        a2 = types.SimpleNamespace(num_samples=128, no_lpips=False, chunk_pixels=1024)
        diff_samples = evaluator._task_key_fields("syn4relight", "air_baloons", it, "relighting", md, src,
                                                  [0, 1, 2, 3], 1, 128, 256, a2, env_root, maps, scale)
        check("cache_distinguishes_samples", diff_samples[0] != base[0])
        diff_mode = evaluator._task_key_fields("syn4relight", "air_baloons", it, "relighting", md, src,
                                               [0, 1, 2, 3], 2, 512, 256, a, env_root, maps, scale)
        check("cache_distinguishes_albedo_mode", diff_mode[0] != base[0])
        _touch(os.path.join(md, "point_cloud", "iteration_4", "point_cloud.ply"), b"ply-v2")
        diff_model = evaluator._task_key_fields("syn4relight", "air_baloons", it, "relighting", md, src,
                                                [0, 1, 2, 3], 1, 512, 256, a, env_root, maps, scale)
        check("cache_distinguishes_model", diff_model[0] != base[0])
        _touch(e6, b"e6-changed")
        diff_env = evaluator._task_key_fields("syn4relight", "air_baloons", it, "relighting", md, src,
                                              [0, 1, 2, 3], 1, 512, 256, a, env_root, maps, scale)
        check("cache_distinguishes_env", diff_env[0] != diff_model[0])
        diff_iter = evaluator._task_key_fields("syn4relight", "air_baloons", it + 1, "relighting", md, src,
                                               [0, 1, 2, 3], 1, 512, 256, a, env_root, maps, scale)
        check("cache_distinguishes_scene_iteration", diff_iter[0] != diff_env[0])


def test_refinement_args_complete():
    cfg = trainer.load_config(os.path.join(REPO, "configs", "syn4relight.yaml"))
    args = trainer.refinement_args(cfg, "air_baloons", "/tmp/prior.npz")
    joined = " ".join(args)
    for flag in ("--use_hvd", "--use_prior", "--prior_npz", "--prior_luminance_only", "--use_parc",
                 "--use_highlight_dark", "--use_fg_sampling", "--use_patch", "--skip_train_eval",
                 "--aux_material_conflict_projection", "--aux_roughness_max_ratio"):
        check("refinement_flag_" + flag.strip("-"), flag in args, flag)
    cfg_no = trainer.refinement_args(cfg, "hotdog", None)
    check("refinement_no_prior_omits_use_prior", "--use_prior" not in cfg_no)
    warm = " ".join(trainer._warmup_cmd("source", "wdir", "refgs.pth", 15000, cfg, "air_baloons"))
    check("warmup_has_final_step", "--warmup_final_step" in warm and "--iterations 15000" in warm)


def test_prior_luminance_only():
    try:
        import torch
        import torch.nn.functional as F
        overlay = str(irgs_runtime.OVERLAY_DIR)
        if overlay not in sys.path:
            sys.path.insert(0, overlay)
        from native_ext.prior import prior_loss
    except Exception as e:
        check("prior_test_available", False, repr(e))
        return
    H = 32
    torch.manual_seed(0)
    env = (torch.rand(H, 2 * H, 3) + 0.2).requires_grad_(True)
    target = (torch.rand(H, 2 * H, 3) + 0.2)
    conf = torch.ones(16, 32, 1) * 0.7
    cd = F.interpolate(conf.permute(2, 0, 1)[None], size=(32, 64), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    state = {"target": target, "confidence": conf, "conf_dense": cd}
    l1, c1 = prior_loss(env, state)
    l2, c2 = prior_loss(env * 5.0, state)
    check("native_prior_scale_invariant", abs(float(l1) - float(l2)) < 1e-4, (float(l1), float(l2)))
    check("native_prior_chroma_disabled", c1.get("chroma") == 0.0 and c1.get("luminance_only") == 1.0, c1)
    g, = torch.autograd.grad(l1, env)
    check("native_prior_gradient_nonzero", float(g.norm()) > 0 and bool(torch.isfinite(g).all()))


def main():
    test_overlay_complete()
    test_readonly_runtime()
    test_format_detection()
    test_cache_key_fields()
    test_refinement_args_complete()
    test_prior_luminance_only()
    print("all native core CPU checks passed")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Official-protocol Synthetic4Relight evaluation backend for IR-HGP.

Uses the isolated IRGS overlay runtime and official IRGS evaluator, with resilient subprocess
shards for NVS/relighting and a fingerprint-keyed cache that distinguishes model, iteration,
scene, configuration, view set, sampling counts, environment maps and albedo-scale mode.
"""
import csv
import hashlib
import json
import os
import shutil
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
from irhgp.native import compat, irgs_runtime
from irhgp.native import eval_sharded


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _fmt(cmd):
    return " ".join(str(x) for x in cmd)


def _view_indices(n, max_views):
    if max_views and 0 < int(max_views) < int(n):
        import numpy as np
        return sorted(set(np.linspace(0, int(n) - 1, int(max_views)).round().astype(int).tolist()))
    return list(range(int(n)))


def _file_fp(path):
    if not path or not os.path.isfile(path):
        return None
    return {"size": os.path.getsize(path), "sha256": compat.file_sha256(path)}


def _resolve_env_root(a, irgs_root):
    if getattr(a, "env_root", None):
        root = os.path.abspath(a.env_root)
    else:
        root = os.path.join(os.path.abspath(irgs_root), "assets", "env_map")
    maps = {name: os.path.join(root, name + ".exr") for name in ("envmap6", "envmap12")}
    return root, maps


def _task_key_fields(dataset, scene, iteration, task, model_dir, source, indices, mode,
                     diffuse_sample_num, light_sample_num, a, env_root, env_maps, scale_json):
    fields = {
        "schema": "irhgp-native-eval-cache-v1",
        "backend": "native",
        "dataset": dataset,
        "scene": scene,
        "iteration": int(iteration),
        "task": task,
        "model_dir": os.path.realpath(model_dir),
        "model_fingerprint": compat.model_fingerprint(model_dir, iteration),
        "source_dir": os.path.realpath(source),
        "views": [int(x) for x in indices],
        "albedo_rescale": int(mode),
        "config": {
            "env_rotation": compat.ENV_ROTATION,
            "num_samples": int(a.num_samples),
            "task_diffuse_sample_num": int(diffuse_sample_num),
            "task_light_sample_num": int(light_sample_num),
            "no_lpips": bool(a.no_lpips),
            "chunk_pixels": int(a.chunk_pixels),
            "env_root": os.path.realpath(env_root),
            "env_maps": {k: _file_fp(v) for k, v in sorted(env_maps.items())},
            "scale_json_sha256": compat.file_sha256(scale_json) if (task == "relighting" and scale_json and os.path.isfile(scale_json)) else None,
        },
    }
    h = hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).hexdigest()
    return h, fields


def _cache_meta_valid(task_dir, key_hash):
    mp = os.path.join(task_dir, "cache_meta.json")
    mj = os.path.join(task_dir, "metrics.json")
    if not (os.path.isfile(mp) and os.path.isfile(mj)):
        return False
    try:
        meta = json.load(open(mp))
        return meta.get("cache_key") == key_hash
    except Exception:
        return False


def _write_task_cache_meta(task_dir, key_hash, fields):
    _write_json(os.path.join(task_dir, "cache_meta.json"),
                {"cache_key": key_hash, "fields": fields})


def _summary_task_rows(dataset, scene, rescale_mode, nvs_agg, mat_agg, rel_agg):
    out = []
    if nvs_agg:
        for k, key in (("psnr", "psnr_avg"), ("ssim", "ssim_avg"), ("lpips", "lpips_avg")):
            out.append({"dataset": dataset, "scene": scene, "task": "nvs", "environment": "train_light",
                        "method": "IR-HGP", "metric": k, "value": nvs_agg.get(key),
                        "n_views": nvs_agg.get("n_views")})
    if mat_agg:
        for k in ("psnr_albedo_avg", "ssim_albedo_avg", "lpips_albedo_avg",
                  "psnr_albedo_unaligned_avg", "ssim_albedo_unaligned_avg", "lpips_albedo_unaligned_avg",
                  "mse_roughness_avg"):
            if k in mat_agg:
                out.append({"dataset": dataset, "scene": scene, "task": "material", "environment": "material_gt",
                            "method": "IR-HGP", "metric": k, "value": mat_agg.get(k),
                            "n_views": mat_agg.get("n_views"), "albedo_rescale": rescale_mode})
    if rel_agg:
        for k, v in rel_agg.items():
            if isinstance(v, dict):
                env = v.get("environment", k)
                for m in ("psnr_pbr", "ssim_pbr", "lpips_pbr"):
                    out.append({"dataset": dataset, "scene": scene, "task": "relighting",
                                "environment": env, "method": "IR-HGP", "metric": m,
                                "value": v.get(m), "n_views": v.get("n_views")})
        for k in ("psnr_pbr_avg", "ssim_pbr_avg", "lpips_pbr_avg"):
            if k in rel_agg:
                out.append({"dataset": dataset, "scene": scene, "task": "relighting",
                            "environment": "AVG", "method": "IR-HGP", "metric": k,
                            "value": rel_agg.get(k), "n_views": None})
    return out


def _run_material(a, dataset, scene, iteration, model_dir, source, indices, mode, diffuse, light,
                  key_hash, key_fields, eval_dir, scale_json_path, env_root, env_child, runtime_root,
                  prior_result=None):
    task_dir = os.path.join(eval_dir, "material")
    if _cache_meta_valid(task_dir, key_hash) and os.path.isfile(scale_json_path):
        print("[irhgp-native-eval] reuse cached material result for key %s" % key_hash[:12], flush=True)
        return json.load(open(os.path.join(task_dir, "metrics.json")))
    if os.path.isdir(task_dir):
        shutil.rmtree(task_dir)
    cmd = [sys.executable, "irgs_unified_eval.py", "-m", model_dir, "-s", source,
           "--iteration", str(int(iteration)), "--albedo_rescale", str(int(mode)),
           "--tasks", "material", "--output_dir", eval_dir, "--max_views", "0",
           "--view_indices", ",".join(str(x) for x in indices),
           "--diffuse_sample_num", str(int(diffuse)), "--light_sample_num", "0",
           "--chunk_pixels", str(int(a.chunk_pixels))]
    if getattr(a, "env_root", None):
        cmd += ["--env_root", os.path.abspath(a.env_root)]
    if getattr(a, "no_lpips", False):
        cmd += ["--no_lpips"]
    save_views = _save_views_arg(a, indices)
    if save_views:
        cmd += ["--save_views", save_views]
    print("[irhgp-native-eval] material:", _fmt(cmd), flush=True)
    r = subprocess.run(cmd, cwd=runtime_root, env=env_child)
    if r.returncode != 0:
        raise RuntimeError("official material evaluation failed rc=%d" % r.returncode)
    mj = os.path.join(task_dir, "metrics.json")
    mc = os.path.join(task_dir, "metrics.csv")
    if not (os.path.isfile(mj) and os.path.isfile(mc)):
        raise RuntimeError("material evaluation produced no metrics under " + task_dir)
    rows = eval_sharded.read_csv(mc)
    got = sorted(int(r["view_id"]) for r in rows)
    if got != sorted(indices):
        raise RuntimeError("material rows cover %d views, expected %d" % (len(got), len(indices)))
    _write_task_cache_meta(task_dir, key_hash, key_fields)
    return json.load(open(mj))


def _save_views_arg(a, indices):
    n = int(getattr(a, "save_images", 0) or 0)
    if n <= 0:
        return ""
    uniq = []
    for vi in indices:
        if vi not in uniq:
            uniq.append(vi)
    return ",".join(str(x) for x in uniq[:n])


def _collect_shard_images(shard_root, task_dir):
    src_root = os.path.join(shard_root)
    if not os.path.isdir(src_root):
        return
    dst = os.path.join(task_dir, "images")
    for dp, _, fn in os.walk(src_root):
        if os.path.basename(dp) != "images":
            continue
        for f in fn:
            if f.endswith(".png"):
                os.makedirs(dst, exist_ok=True)
                shutil.copy2(os.path.join(dp, f), os.path.join(dst, f))


def _write_sharded_task_result(a, dataset, scene, iteration, task, rows, indices, mode,
                               diffuse, light, key_hash, key_fields, eval_dir, model_dir, source, env_root,
                               diffuse_note):
    task_dir = os.path.join(eval_dir, task)
    os.makedirs(task_dir, exist_ok=True)
    # Persist merged rows in the official schema.
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(os.path.join(task_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    if task == "nvs":
        n = len(rows)
        summary = {"n_views": n,
                   "psnr_avg": float(sum(float(r["psnr"]) for r in rows) / max(n, 1)),
                   "ssim_avg": float(sum(float(r["ssim"]) for r in rows) / max(n, 1)),
                   "lpips_avg": float(sum(float(r["lpips"]) for r in rows) / max(n, 1))}
    else:
        summary = {}
        for env in ("envmap6", "envmap12"):
            tr = [r for r in rows if r.get("environment") == env]
            n = len(tr)
            summary[env] = {"environment": env, "n_views": n,
                            "psnr_pbr": float(sum(float(r["psnr_pbr"]) for r in tr) / max(n, 1)),
                            "ssim_pbr": float(sum(float(r["ssim_pbr"]) for r in tr) / max(n, 1)),
                            "lpips_pbr": float(sum(float(r["lpips_pbr"]) for r in tr) / max(n, 1))}
        summary["psnr_pbr_avg"] = float(sum(summary[e]["psnr_pbr"] for e in ("envmap6", "envmap12")) / 2.0)
        summary["ssim_pbr_avg"] = float(sum(summary[e]["ssim_pbr"] for e in ("envmap6", "envmap12")) / 2.0)
        summary["lpips_pbr_avg"] = float(sum(summary[e]["lpips_pbr"] for e in ("envmap6", "envmap12")) / 2.0)
    _write_json(os.path.join(task_dir, "metrics.json"), summary)
    _write_task_cache_meta(task_dir, key_hash, key_fields)
    return summary


def _resolve_source(dataset, scene, a, repo_root, output_root):
    sdir, root = bd.scene_dir_for(dataset, scene, a.data_root, repo_root)
    return sdir


def run_native_evaluation(a, dataset, scene, repo_root, output_root, env, irgs_root):
    """Evaluate one Synthetic4Relight scene; returns summary rows."""
    if dataset != "syn4relight":
        raise RuntimeError("The IR-HGP native evaluation backend supports Synthetic4Relight only.")
    spec = bd.dataset_spec(dataset)
    iteration = int(a.iteration) if a.iteration is not None else int(spec["iterations"])
    mode = int(a.albedo_rescale) if a.albedo_rescale is not None else int(spec["default_albedo_rescale"].get(scene, 2))
    official_mode = int(spec["default_albedo_rescale"].get(scene, 2))
    model_dir = os.path.join(output_root, dataset, scene, spec["stage2_dir"])
    fmt = compat.detect_model_format(model_dir, iteration)
    legacy_present = compat.model_dir_has_legacy(model_dir)
    if fmt == "legacy" or (legacy_present and a.backend != "legacy"):
        raise RuntimeError(
            "model directory %s contains a legacy IR-HGP checkpoint. Use `--backend legacy` to evaluate legacy "
            "checkpoints, or point --output_root to the native model output." % model_dir)
    if not a.dry_run and fmt not in ("native", "unknown"):
        raise FileNotFoundError("native Synthetic4Relight checkpoint not found: %s (iteration %d); run train.sh first, "
                                "or pass --backend legacy for legacy models." % (
                                    os.path.join(model_dir, "point_cloud", "iteration_%d" % iteration, "point_cloud.ply"), iteration))
    source = _resolve_source(dataset, scene, a, repo_root, output_root)
    out_dir = os.path.abspath(a.output_dir or os.path.join(model_dir, "eval_official_%d" % iteration))
    tasks = list(dict.fromkeys(a.tasks))
    if "relighting" in tasks and "material" not in tasks:
        # official relighting requires official albedo scales computed on the same view set
        run_tasks = ["material"] + tasks
    else:
        run_tasks = tasks
    diffuse = int(a.num_samples)
    light = 256
    n_views_available = 0
    if a.dry_run:
        report = bd.validate_scene(dataset, scene, a.data_root, a.env_root, repo_root, sample_check=False)
        n_frames = report.get("counts", {}).get("test", 0) or 200
        indices = _view_indices(n_frames, a.max_views)
        env_root, env_maps = _resolve_env_root(a, irgs_root)
        runtime_root = irgs_runtime.runtime_root_for(output_root)
        print("=" * 78)
        print("[dry-run] dataset=%s (%s) scene=%s backend=native-IRGS-trunk eval" % (dataset, spec["name"], scene))
        print("  data_root=%s scene_dir=%s available=%s counts=%s" % (report.get("data_root"), report.get("scene_dir"),
                                                                      report.get("available"), report.get("counts")))
        for e in report.get("errors", [])[:3]:
            print("  [dry-run] WARNING:", e)
        print("  model_dir=%s format=%s" % (model_dir, fmt))
        if fmt in ("unknown", "missing"):
            print("  [dry-run] WARNING: no native model checkpoint detected under model_dir")
        print("  iteration=%d tasks=%s views=%d (%s) albedo_rescale=%d (official=%d)" %
              (iteration, tasks, len(indices), "max_views=%d" % a.max_views if a.max_views else "all",
               mode, official_mode))
        print("  sampling: NVS diffuse=%d light=0; relighting diffuse=%d light=%d" % (diffuse, diffuse, light))
        print("  env_root=%s env_maps=%s" % (env_root, {k: ("exists" if os.path.isfile(v) else "MISSING") for k, v in env_maps.items()}))
        print("  read_only_irgs=%s" % irgs_root)
        print("  isolated_runtime=%s" % runtime_root)
        print("  output_dir=%s" % out_dir)
        print("  expected_outputs: %s/{nvs,material,relighting}/metrics.json, summary.csv" % out_dir)
        print("  cache: keyed by model_fingerprint, iteration, scene, config, view set, sampling, env maps, scale mode")
        for task in run_tasks:
            cmd = [sys.executable, "irgs_unified_eval.py", "-m", model_dir, "-s", source,
                   "--iteration", str(iteration), "--albedo_rescale", str(mode), "--tasks", task,
                   "--output_dir", out_dir, "--view_indices", "<views>", "--max_views", "0",
                   "--diffuse_sample_num", str(diffuse),
                   "--light_sample_num", "0" if task != "relighting" else str(light)]
            if a.env_root:
                cmd += ["--env_root", os.path.abspath(a.env_root)]
            if a.no_lpips:
                cmd += ["--no_lpips"]
            if task == "relighting":
                cmd += ["--scale_json", os.path.join(out_dir, "albedo_scale.json")]
            print("  %s_cmd (cwd=%s): %s" % (task, runtime_root, " ".join(str(x) for x in cmd)))
        return []

    report = bd.validate_scene(dataset, scene, a.data_root, a.env_root, repo_root, sample_check=True)
    if not report.get("available"):
        raise RuntimeError("dataset validation failed for %s/%s: %s" % (dataset, scene, "; ".join(report.get("errors", [])[:5])))
    frames = bd._natural_frames(source, "transforms_test.json")[0]
    n_views_available = len(frames)
    indices = _view_indices(n_views_available, a.max_views)
    env_root, env_maps = _resolve_env_root(a, irgs_root)
    if "relighting" in run_tasks:
        for name, p in env_maps.items():
            if not os.path.isfile(p):
                raise FileNotFoundError("missing relighting environment map: %s (pass --env_root or check $IRGS_ROOT/assets/env_map)" % p)
    irgs_runtime.ensure_readonly_runtime(irgs_root, irgs_runtime.runtime_root_for(output_root), verbose=True)
    runtime_root = irgs_runtime.runtime_root_for(output_root)
    env_child = irgs_runtime.child_env(runtime_root, repo_root, env, gpu=getattr(a, "gpu", None))
    os.makedirs(out_dir, exist_ok=True)
    print("[irhgp-native-eval] %s/%s model_dir=%s iteration=%d views=%d tasks=%s out=%s" %
          (dataset, scene, model_dir, iteration, len(indices), tasks, out_dir), flush=True)
    scale_json_path = os.path.join(out_dir, "albedo_scale.json")
    agg = {"nvs": None, "material": None, "relighting": None}
    cache_keys = {}
    for task in run_tasks:
        if task == "material":
            k_fields = _task_key_fields(dataset, scene, iteration, task, model_dir, source, indices, mode,
                                        0, 0, a, env_root, env_maps, None)
            key_hash, fields = k_fields
            cache_keys[task] = key_hash
            mat = _run_material(a, dataset, scene, iteration, model_dir, source, indices, mode, diffuse, light,
                                key_hash, fields, out_dir, scale_json_path, env_root, env_child, runtime_root)
            if "material" in tasks:
                agg["material"] = mat
        elif task == "nvs":
            k_fields = _task_key_fields(dataset, scene, iteration, task, model_dir, source, indices, mode,
                                        diffuse, 0, a, env_root, env_maps, None)
            key_hash, fields = k_fields
            cache_keys[task] = key_hash
            task_dir = os.path.join(out_dir, "nvs")
            if _cache_meta_valid(task_dir, key_hash) and os.path.isfile(os.path.join(task_dir, "metrics.csv")):
                rows = eval_sharded.read_csv(os.path.join(task_dir, "metrics.csv"))
                if sorted(int(r["view_id"]) for r in rows) == sorted(indices):
                    print("[irhgp-native-eval] reuse cached nvs result for key %s" % key_hash[:12], flush=True)
                    nvs = json.load(open(os.path.join(task_dir, "metrics.json")))
                    agg["nvs"] = nvs
                    continue
            if os.path.isdir(task_dir):
                shutil.rmtree(task_dir)
            spec_run = {"task": "nvs", "eval_dir": out_dir, "cache_key_hash": key_hash,
                        "runtime_root": runtime_root, "model_path": model_dir, "source_path": source,
                        "iteration": iteration, "albedo_rescale": mode,
                        "diffuse_sample_num": diffuse, "light_sample_num": 0,
                        "chunk_pixels": int(a.chunk_pixels), "env_root": os.path.abspath(a.env_root) if a.env_root else "",
                        "no_lpips": bool(a.no_lpips), "scale_json": "",
                        "save_views": _save_views_arg(a, indices), "env_child": env_child}
            rows, shard_root = eval_sharded.run_sharded_task(spec_run, indices, chunk_views=10)
            nvs = _write_sharded_task_result(a, dataset, scene, iteration, "nvs", rows, indices, mode,
                                             diffuse, 0, key_hash, fields, out_dir, model_dir, source, env_root, "")
            _collect_shard_images(shard_root, task_dir)
            agg["nvs"] = nvs
        elif task == "relighting":
            if not os.path.isfile(scale_json_path):
                raise FileNotFoundError("albedo_scale.json missing before relighting evaluation: " + scale_json_path)
            k_fields = _task_key_fields(dataset, scene, iteration, task, model_dir, source, indices, mode,
                                        diffuse, light, a, env_root, env_maps, scale_json_path)
            key_hash, fields = k_fields
            cache_keys[task] = key_hash
            task_dir = os.path.join(out_dir, "relighting")
            if _cache_meta_valid(task_dir, key_hash) and os.path.isfile(os.path.join(task_dir, "metrics.csv")):
                rows = eval_sharded.read_csv(os.path.join(task_dir, "metrics.csv"))
                ok = len(rows) == 2 * len(indices)
                if ok:
                    for env in ("envmap6", "envmap12"):
                        ok = ok and sorted(int(r["view_id"]) for r in rows if r.get("environment") == env) == sorted(indices)
                if ok:
                    print("[irhgp-native-eval] reuse cached relighting result for key %s" % key_hash[:12], flush=True)
                    agg["relighting"] = json.load(open(os.path.join(task_dir, "metrics.json")))
                    continue
            if os.path.isdir(task_dir):
                shutil.rmtree(task_dir)
            spec_run = {"task": "relighting", "eval_dir": out_dir, "cache_key_hash": key_hash,
                        "runtime_root": runtime_root, "model_path": model_dir, "source_path": source,
                        "iteration": iteration, "albedo_rescale": mode,
                        "diffuse_sample_num": diffuse, "light_sample_num": light,
                        "chunk_pixels": int(a.chunk_pixels), "env_root": os.path.abspath(a.env_root) if a.env_root else "",
                        "no_lpips": bool(a.no_lpips), "scale_json": scale_json_path,
                        "save_views": _save_views_arg(a, indices), "env_child": env_child}
            rows, shard_root = eval_sharded.run_sharded_task(spec_run, indices, chunk_views=10)
            rel = _write_sharded_task_result(a, dataset, scene, iteration, "relighting", rows, indices, mode,
                                             diffuse, light, key_hash, fields, out_dir, model_dir, source, env_root, "")
            _collect_shard_images(shard_root, task_dir)
            agg["relighting"] = rel
    srows = _summary_task_rows(dataset, scene, mode, agg["nvs"], agg["material"], agg["relighting"])
    _write_csv(os.path.join(out_dir, "summary.csv"), srows)
    _write_json(os.path.join(out_dir, "summary.json"), {
        "dataset": dataset, "scene": scene, "iteration": iteration, "backend": "native",
        "num_samples": int(a.num_samples), "albedo_rescale": mode,
        "albedo_rescale_official": official_mode,
        "n_views_evaluated": len(indices), "n_views_available": n_views_available,
        "nvs": agg["nvs"], "material": agg["material"], "relighting": agg["relighting"],
        "env_rotation": compat.ENV_ROTATION, "env_root": env_root,
        "diffuse_sample_num": diffuse, "light_sample_num": light,
        "cache_keys": cache_keys,
    })
    print("[irhgp-native-eval] done %s/%s -> %s/summary.csv" % (dataset, scene, out_dir), flush=True)
    return srows

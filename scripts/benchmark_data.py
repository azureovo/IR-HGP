#!/usr/bin/env python3
"""Dataset discovery, validation and non-destructive caching for IRGS-compatible benchmarks.

The official Synthetic4Relight and TensoIR releases are kept untouched on disk. A benchmark cache
directory under ``<output_root>/_cache/<dataset>/<scene>`` contains standardized transforms and,
for Synthetic4Relight, sRGB RGBA PNGs converted from the official linear EXR training images.
Ref-Gaussian stage 1 runs on the original dataset through a dataset-named symlink so IRGS's
substring-based scene dispatch selects the official reader.
"""
import json
import math
import os
import shutil
from pathlib import Path

DATASETS = {
    "syn4relight": {
        "name": "Synthetic4Relight",
        "aliases": ["syn4relight", "syn4", "synthetic4relight"],
        "root_names": ["Synthetic4Relight", "Syn4Relight"],
        "scenes": ["air_baloons", "chair", "hotdog", "jugs"],
        "stage1_key": "Synthetic4Relight",
        "geometry_iterations": 50000,
        "iterations": 20000,
        "stage2_dir": "irhgp_20k",
        "relight_envs": ["env6", "env12"],
        "default_albedo_rescale": {"air_baloons": 1, "chair": 2, "hotdog": 2, "jugs": 2},
        "has_roughness": True,
        "has_normal": False,
    },
    "tensoir": {
        "name": "TensoIR_Synthetic",
        "aliases": ["tensoir", "tensoirsynthetic"],
        "root_names": ["TensoIR_Synthetic", "TensoIR"],
        "scenes": ["armadillo", "ficus", "hotdog", "lego"],
        "stage1_key": "TensoIR_Synthetic",
        "geometry_iterations": 50000,
        "iterations": 20000,
        "stage2_dir": "irhgp_20k",
        "relight_envs": ["bridge", "city", "fireplace", "forest", "night"],
        "default_albedo_rescale": {"armadillo": 2, "ficus": 2, "hotdog": 2, "lego": 2},
        "has_roughness": False,
        "has_normal": True,
    },
    "recap": {
        "name": "ReCap-RelightObj",
        "aliases": ["recap", "relightobj"],
        "root_names": ["data_splits", "AboutData"],
        "scenes": ["ficus", "musclecar", "toaster", "helmet"],
        "stage1_key": "ReCap",
        "geometry_iterations": 30000,
        "iterations": 10000,
        "stage2_dir": "irhgp_10k",
        "relight_envs": ["courtyard", "forest", "snow", "sunset"],
        "default_albedo_rescale": {"ficus": 2, "musclecar": 2, "toaster": 2, "helmet": 2},
        "has_roughness": False,
        "has_normal": False,
    },
}


def normalize_dataset(name):
    if name is None:
        return None
    low = str(name).strip().lower()
    for key, spec in DATASETS.items():
        if low == key or low in [a.lower() for a in spec["aliases"]]:
            return key
    raise ValueError(f"unknown dataset '{name}'; choose from {sorted(DATASETS)}")


def dataset_spec(dataset):
    return DATASETS[normalize_dataset(dataset)]


def scenes_for(dataset):
    return list(dataset_spec(dataset)["scenes"])


def expand_scene_arg(dataset, scene):
    if scene in (None, "all"):
        return scenes_for(dataset)
    if scene not in scenes_for(dataset):
        raise ValueError(f"unknown scene '{scene}' for dataset '{dataset}'; choose from {scenes_for(dataset)} or all")
    return [scene]


def repo_root_from_script():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _scene_folder_name(dataset, scene):
    return f"{scene}_relight" if normalize_dataset(dataset) == "recap" else scene


def resolve_data_root(dataset, data_root=None, repo_root=None):
    """Resolve the directory that directly contains scene folders."""
    dataset = normalize_dataset(dataset)
    spec = DATASETS[dataset]
    repo_root = repo_root or repo_root_from_script()
    candidates = []
    if data_root:
        p = os.path.abspath(data_root)
        if dataset == "syn4relight":
            candidates += [os.path.join(p, r) for r in spec["root_names"]] + [p]
        elif dataset == "tensoir":
            candidates += [os.path.join(p, r) for r in spec["root_names"]] + [p]
        else:
            candidates += [p]
    else:
        candidates += [os.path.join(repo_root, "data", r) for r in spec["root_names"]]
        candidates += [os.path.join(repo_root, r) for r in spec["root_names"]]
    seen = set()
    for c in candidates:
        c = os.path.abspath(c)
        if c in seen:
            continue
        seen.add(c)
        if os.path.isdir(c) and any(os.path.isdir(os.path.join(c, _scene_folder_name(dataset, s))) for s in spec["scenes"]):
            return c
    if data_root:
        # return the explicit path even if empty; callers report missing scenes clearly
        p = os.path.abspath(data_root)
        for c in [os.path.join(p, r) for r in spec["root_names"]] + [p]:
            if os.path.isdir(c):
                return c
        return p
    return None


def scene_dir_for(dataset, scene, data_root, repo_root=None):
    root = resolve_data_root(dataset, data_root, repo_root)
    if root is None:
        return None, None
    return os.path.join(root, _scene_folder_name(dataset, scene)), root


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _natural_frames(path, transforms_filename):
    p = os.path.join(path, transforms_filename)
    if not os.path.exists(p):
        return None
    return _load_json(p).get("frames", []), _load_json(p).get("camera_angle_x")


def _syn4_name(frame):
    return Path(frame["file_path"]).name


def _tensoir_relpath(frame, scene_dir):
    fp = frame["file_path"]
    if not os.path.splitext(fp)[1]:
        fp = fp + ".png"
    if os.path.isabs(fp):
        return fp
    return os.path.normpath(os.path.join(scene_dir, fp))


def _tensoir_dir(frame, scene_dir):
    return os.path.dirname(_tensoir_relpath(frame, scene_dir))


def _rgb_to_srgb_np(img):
    import numpy as np
    img = np.where(img > 0.0031308, np.power(np.maximum(img, 0.0031308), 1.0 / 2.4) * 1.055 - 0.055, 12.92 * img)
    return np.clip(img, 0.0, 1.0)


def _resolve_env_dir(dataset, env_root=None, data_root=None, repo_root=None):
    """Return (env_dir, env_files dict, missing list) for the dataset's official eval maps."""
    dataset = normalize_dataset(dataset)
    spec = DATASETS[dataset]
    repo_root = repo_root or repo_root_from_script()
    irgs_root = os.environ.get("IRGS_ROOT") or os.path.join(repo_root, "submodules", "IRGS")
    env_files = {}
    candidates = []
    if dataset == "syn4relight":
        names = ["envmap6.exr", "envmap12.exr"]
        if env_root:
            p = os.path.abspath(env_root)
            candidates += [os.path.join(p, "assets", "env_map"), os.path.join(p, "env_map"), p]
        candidates += [os.path.join(irgs_root, "assets", "env_map"),
                       os.path.join(repo_root, "data", "env_map"),
                       os.path.join(repo_root, "assets", "env_map")]
        for c in candidates:
            if all(os.path.exists(os.path.join(c, n)) for n in names):
                return c, {n[:-4]: os.path.join(c, n) for n in names}, []
        # determine closest candidate for error message
        d = candidates[0] if candidates else "assets/env_map"
        return d, {}, [os.path.join(d, n) for n in names]
    if dataset == "tensoir":
        envs = {"bridge": "bridge.hdr", "city": "city.hdr", "fireplace": "fireplace.hdr",
                "forest": "forest.hdr", "night": "night.hdr"}
        if env_root:
            p = os.path.abspath(env_root)
            candidates += [p, os.path.join(p, "high_res_envmaps_2k"),
                           os.path.join(p, "Environment_Maps", "high_res_envmaps_2k")]
        root = resolve_data_root(dataset, data_root, repo_root)
        if root:
            candidates += [os.path.join(root, "Environment_Maps", "high_res_envmaps_2k"),
                           os.path.join(os.path.dirname(root), "Environment_Maps", "high_res_envmaps_2k")]
        candidates += [os.path.join(repo_root, "data", "TensoIR_Synthetic", "Environment_Maps", "high_res_envmaps_2k"),
                       os.path.join(repo_root, "data", "Environment_Maps", "high_res_envmaps_2k")]
        for c in candidates:
            if all(os.path.exists(os.path.join(c, n)) for n in envs.values()):
                return c, {k: os.path.join(c, n) for k, n in envs.items()}, []
        d = candidates[0] if candidates else "Environment_Maps/high_res_envmaps_2k"
        return d, {}, [os.path.join(d, n) for n in envs.values()]
    return None, {}, []


def resolve_env_maps(dataset, env_root=None, data_root=None, repo_root=None):
    d, files, missing = _resolve_env_dir(dataset, env_root, data_root, repo_root)
    return {"env_dir": d, "files": files, "missing": missing}


def validate_scene(dataset, scene, data_root=None, env_root=None, repo_root=None, sample_check=True):
    """Validate that official data files exist and inspect basic image/transform metadata (CPU only)."""
    dataset = normalize_dataset(dataset)
    spec = DATASETS[dataset]
    repo_root = repo_root or repo_root_from_script()
    sdir, root = scene_dir_for(dataset, scene, data_root, repo_root)
    report = {"dataset": dataset, "scene": scene, "data_root": root, "scene_dir": sdir,
              "available": False, "errors": [], "counts": {}, "sample": {}}
    if sdir is None or not os.path.isdir(sdir):
        report["errors"].append(f"scene directory not found: {sdir}")
        return report
    if dataset in ("syn4relight", "tensoir"):
        env_info = resolve_env_maps(dataset, env_root, data_root, repo_root)
        report["env_dir"] = env_info["env_dir"]
        report["env_files"] = env_info["files"]
        if env_info["missing"]:
            report["errors"].append("missing environment maps: " + ", ".join(env_info["missing"]))
        if dataset == "syn4relight":
            train = _natural_frames(sdir, "transforms_train.json")
            test = _natural_frames(sdir, "transforms_test.json")
            if train is None or test is None:
                report["errors"].append("missing transforms_train.json or transforms_test.json")
                return report
            tr_frames = train[0]; te_frames = test[0]
            report["counts"] = {"train": len(tr_frames), "test": len(te_frames)}
            missing = []
            for fr in tr_frames:
                name = _syn4_name(fr)
                for suffix in ("_rgb.exr", "_mask.png"):
                    p = os.path.join(sdir, "train", name + suffix)
                    if not os.path.exists(p):
                        missing.append(p)
            for fr in te_frames:
                name = _syn4_name(fr)
                for suffix in ("_rgba.png", "_albedo.png", "_rough.png"):
                    p = os.path.join(sdir, "test", name + suffix)
                    if not os.path.exists(p):
                        missing.append(p)
                for env in ("envmap6", "envmap12"):
                    p = os.path.join(sdir, "test_rli", f"{env}_{name}.png")
                    if not os.path.exists(p):
                        missing.append(p)
            if missing:
                report["errors"].append(f"missing {len(missing)} Syn4Relight data files (e.g. {missing[:3]})")
            report["sample"]["camera_angle_x"] = train[1]
            if tr_frames:
                tm = tr_frames[0].get("transform_matrix")
                if tm is not None:
                    import numpy as np
                    det = float(np.linalg.det(np.asarray(tm, dtype=np.float64)[:3, :3]))
                    report["sample"]["transform_det"] = det
                    report["sample"]["camera_convention"] = "OpenGL/Blender c2w" if abs(det - 1.0) < 1e-3 else "non-standard"
                if sample_check and not missing:
                    try:
                        import pyexr
                        from PIL import Image
                        import numpy as np
                        name = _syn4_name(tr_frames[0])
                        ex = pyexr.open(os.path.join(sdir, "train", name + "_rgb.exr")).get()
                        im = Image.open(os.path.join(sdir, "test", name + "_rgba.png"))
                        rep = Image.open(os.path.join(sdir, "test", name + "_rough.png"))
                        alb = Image.open(os.path.join(sdir, "test", name + "_albedo.png"))
                        rli = Image.open(os.path.join(sdir, "test_rli", "envmap6_" + name + ".png"))
                        report["sample"].update({
                            "train_exr_shape": list(ex.shape), "train_exr_range": [float(ex.min()), float(ex.max())],
                            "test_rgba_mode": im.mode, "test_rgba_size": list(im.size),
                            "test_albedo_mode": alb.mode, "test_rough_mode": rep.mode,
                            "test_relight_mode": rli.mode,
                        })
                    except Exception as e:
                        report["errors"].append("sample image read failed: " + repr(e))
            report["available"] = len(report["errors"]) == 0
            return report
        else:
            train = _natural_frames(sdir, "transforms_train.json")
            test = _natural_frames(sdir, "transforms_test.json")
            if train is None or test is None:
                report["errors"].append("missing transforms_train.json or transforms_test.json")
                return report
            tr_frames = train[0]; te_frames = test[0]
            val = _natural_frames(sdir, "transforms_val.json")
            report["counts"] = {"train": len(tr_frames), "test": len(te_frames),
                                "val": len(val[0]) if val is not None else 0}
            missing = []
            for fr in tr_frames:
                p = _tensoir_relpath(fr, sdir)
                if not os.path.exists(p):
                    missing.append(p)
            envs = ["bridge", "city", "fireplace", "forest", "night"]
            for idx, fr in enumerate(te_frames):
                d = _tensoir_dir(fr, sdir)
                base = Path(fr["file_path"]).name
                for fn in ["rgba.png", "albedo.png", "normal.png"] + [f"{base}_{e}.png" for e in envs]:
                    p = os.path.join(d, fn)
                    if not os.path.exists(p):
                        missing.append(p)
            if missing:
                report["errors"].append(f"missing {len(missing)} TensoIR data files (e.g. {missing[:3]})")
            report["sample"]["camera_angle_x"] = train[1]
            if tr_frames:
                tm = tr_frames[0].get("transform_matrix")
                if tm is not None:
                    import numpy as np
                    det = float(np.linalg.det(np.asarray(tm, dtype=np.float64)[:3, :3]))
                    report["sample"]["transform_det"] = det
                    report["sample"]["camera_convention"] = "OpenGL/Blender c2w" if abs(det - 1.0) < 1e-3 else "non-standard"
                if sample_check and not missing:
                    try:
                        from PIL import Image
                        p0 = _tensoir_relpath(tr_frames[0], sdir)
                        im = Image.open(p0)
                        d0 = _tensoir_dir(te_frames[0], sdir)
                        base = Path(te_frames[0]["file_path"]).name
                        a = Image.open(os.path.join(d0, "albedo.png"))
                        nn = Image.open(os.path.join(d0, "normal.png"))
                        rl = Image.open(os.path.join(d0, f"{base}_bridge.png"))
                        report["sample"].update({
                            "train_image_mode": im.mode, "train_image_size": list(im.size),
                            "test_albedo_mode": a.mode, "test_normal_mode": nn.mode,
                            "test_relight_mode": rl.mode,
                        })
                        meta_p = os.path.join(d0, "metadata.json")
                        if os.path.exists(meta_p):
                            report["sample"]["test_metadata"] = _load_json(meta_p)
                    except Exception as e:
                        report["errors"].append("sample image read failed: " + repr(e))
            report["available"] = len(report["errors"]) == 0
            return report
    # recap
    src = os.path.join(sdir, "fireplace")
    ok = os.path.isdir(src) and os.path.exists(os.path.join(src, "transforms_train.json")) and os.path.exists(os.path.join(src, "transforms_test.json"))
    if not ok:
        report["errors"].append(f"ReCap split folder missing: {src}")
    else:
        tr = _load_json(os.path.join(src, "transforms_train.json"))
        te = _load_json(os.path.join(src, "transforms_test.json"))
        report["counts"] = {"train": len(tr.get("frames", [])), "test": len(te.get("frames", []))}
        report["available"] = True
    return report


def cache_dir_for(dataset, scene, output_root):
    return os.path.join(os.path.abspath(output_root), "_cache", normalize_dataset(dataset), scene)


def stage1_source_dir(dataset, scene, output_root):
    dataset = normalize_dataset(dataset)
    spec = DATASETS[dataset]
    if dataset == "recap":
        return None
    return os.path.join(cache_dir_for(dataset, scene, output_root), "refgs_source", spec["stage1_key"], scene)


def _convert_syn4_train_image(scene_dir, frame, out_png):
    """Replicate IRGS Syn4 training input: linear EXR -> clipped sRGB, binary mask, black bg, RGBA PNG."""
    import numpy as np
    import pyexr
    from PIL import Image
    name = _syn4_name(frame)
    exr_p = os.path.join(scene_dir, "train", name + "_rgb.exr")
    mask_p = os.path.join(scene_dir, "train", name + "_mask.png")
    if not os.path.exists(exr_p):
        raise FileNotFoundError(exr_p)
    if not os.path.exists(mask_p):
        raise FileNotFoundError(mask_p)
    arr = np.asarray(pyexr.open(exr_p).get(), dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"unexpected EXR shape {arr.shape} for {exr_p}")
    rgb = _rgb_to_srgb_np(arr[..., :3])
    m = np.array(Image.open(mask_p).convert("L"), dtype=np.float32) > 0.5
    rgb = np.where(m[..., None], rgb, 0.0)
    rgb8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    alpha8 = (m.astype(np.uint8) * 255)
    rgba = np.concatenate([rgb8, alpha8[..., None]], axis=-1)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out_png)


def _cached_frame(frame, file_path, idx):
    out = dict(frame)
    out["file_path"] = file_path
    if "frame_idx" not in out:
        out["frame_idx"] = int(idx)
    return out


def ensure_cache(dataset, scene, data_root=None, output_root=None, need_train=True, force=False,
                 repo_root=None):
    """Create/refresh the standardized cache used by IR-HGP stage 2 and evaluation."""
    dataset = normalize_dataset(dataset)
    spec = DATASETS[dataset]
    repo_root = repo_root or repo_root_from_script()
    output_root = os.path.abspath(output_root or os.path.join(repo_root, "outputs", "benchmark_update"))
    sdir, root = scene_dir_for(dataset, scene, data_root, repo_root)
    if sdir is None or not os.path.isdir(sdir):
        raise FileNotFoundError(f"scene directory not found: {sdir}")
    if dataset == "recap":
        return {"dataset": dataset, "scene": scene, "source_path": os.path.join(sdir, "fireplace"),
                "original_scene": sdir, "cache_dir": None, "stage1_source": None}
    cache_dir = cache_dir_for(dataset, scene, output_root)
    os.makedirs(cache_dir, exist_ok=True)
    manifest_p = os.path.join(cache_dir, "manifest.json")
    train = _natural_frames(sdir, "transforms_train.json")
    test = _natural_frames(sdir, "transforms_test.json")
    val = _natural_frames(sdir, "transforms_val.json")
    if train is None or test is None:
        raise FileNotFoundError(f"missing transforms in {sdir}")
    tr_frames, tr_fov = train
    te_frames, te_fov = test
    # test transforms: absolute original paths; camera loader accepts absolute paths
    test_out_frames = []
    for idx, fr in enumerate(te_frames):
        if dataset == "syn4relight":
            name = _syn4_name(fr)
            fp = os.path.join(sdir, "test", name + "_rgba.png")
        else:
            fp = _tensoir_relpath(fr, sdir)
        if not os.path.exists(fp):
            raise FileNotFoundError(fp)
        test_out_frames.append(_cached_frame(fr, fp, idx))
    with open(os.path.join(cache_dir, "transforms_test.json"), "w") as f:
        json.dump({"camera_angle_x": te_fov, "frames": test_out_frames}, f, indent=2)
    # validation transforms if present
    if val is not None:
        val_out = []
        for idx, fr in enumerate(val[0]):
            fp = _tensoir_relpath(fr, sdir) if dataset == "tensoir" else None
            if fp and os.path.exists(fp):
                val_out.append(_cached_frame(fr, fp, idx))
        json.dump({"camera_angle_x": val[1], "frames": val_out},
                  open(os.path.join(cache_dir, "transforms_val.json"), "w"), indent=2)
    # training transforms
    if need_train:
        train_out_frames = []
        train_subdir = os.path.join(cache_dir, "train")
        for idx, fr in enumerate(tr_frames):
            if dataset == "syn4relight":
                name = _syn4_name(fr)
                out_png = os.path.join(train_subdir, f"{idx:04d}_{name}.png")
                if force or not os.path.exists(out_png):
                    _convert_syn4_train_image(sdir, fr, out_png)
                fp = out_png
            else:
                fp = _tensoir_relpath(fr, sdir)
                if not os.path.exists(fp):
                    raise FileNotFoundError(fp)
            train_out_frames.append(_cached_frame(fr, fp, idx))
        with open(os.path.join(cache_dir, "transforms_train.json"), "w") as f:
            json.dump({"camera_angle_x": tr_fov, "frames": train_out_frames}, f, indent=2)
    # refgs named symlink path
    s1 = stage1_source_dir(dataset, scene, output_root)
    os.makedirs(os.path.dirname(s1), exist_ok=True)
    if not os.path.islink(s1):
        if os.path.exists(s1):
            pass
        else:
            os.symlink(os.path.abspath(sdir), s1)
    manifest = {
        "dataset": dataset, "scene": scene, "data_root": root, "original_scene": os.path.abspath(sdir),
        "cache_dir": cache_dir, "stage1_source": s1, "transforms_train": os.path.join(cache_dir, "transforms_train.json"),
        "transforms_test": os.path.join(cache_dir, "transforms_test.json"),
        "n_train": len(tr_frames), "n_test": len(te_frames), "camera_angle_x": te_fov,
        "relight_envs": spec["relight_envs"],
        "default_albedo_rescale": spec["default_albedo_rescale"],
        "conversion_notes": (
            "Synthetic4Relight training EXR converted with IRGS load_img_rgb semantics (linear->sRGB clip) "
            "and binary mask, black background, RGBA PNG; originals unchanged."
            if dataset == "syn4relight" else
            "TensoIR images are used directly from the official dataset; no pixel conversion."),
    }
    with open(manifest_p, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def prepare_prior_images(dataset, scene, data_root=None, output_root=None, n_views=8, repo_root=None):
    """Create an input directory with n_views evenly spaced TRAINING-only LDR images for LuxDiT."""
    import numpy as np
    dataset = normalize_dataset(dataset)
    repo_root = repo_root or repo_root_from_script()
    sdir, root = scene_dir_for(dataset, scene, data_root, repo_root)
    output_root = os.path.abspath(output_root or os.path.join(repo_root, "outputs", "benchmark_update"))
    cache_dir = cache_dir_for(dataset, scene, output_root)
    out_dir = os.path.join(cache_dir, "prior_images")
    os.makedirs(out_dir, exist_ok=True)
    train = _natural_frames(sdir, "transforms_train.json")
    if train is None:
        raise FileNotFoundError(f"missing transforms_train.json in {sdir}")
    frames = train[0]
    idxs = np.linspace(0, len(frames) - 1, min(int(n_views), len(frames))).round().astype(int).tolist()
    sel = []
    for idx in idxs:
        fr = frames[idx]
        if dataset == "syn4relight":
            cache_png = os.path.join(cache_dir, "train", f"{idx:04d}_{_syn4_name(fr)}.png")
            if not os.path.exists(cache_png):
                os.makedirs(os.path.dirname(cache_png), exist_ok=True)
                _convert_syn4_train_image(sdir, fr, cache_png)
            src = cache_png
        else:
            src = _tensoir_relpath(fr, sdir)
        dst = os.path.join(out_dir, f"frame{idx:04d}.png")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        sel.append({"index": idx, "train_view_id": f"frame{idx:04d}", "source": src, "image": dst})
    manifest = {
        "dataset": dataset, "scene": scene, "source_scene": sdir, "split": "train",
        "n_views": len(sel), "views": sel,
        "note": "Training-only views; no test images or GT environments were used to create prior inputs.",
    }
    with open(os.path.join(out_dir, "prior_inputs.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def syn4_paths(scene_dir, frame):
    name = _syn4_name(frame)
    return {
        "name": name,
        "train_rgb_exr": os.path.join(scene_dir, "train", name + "_rgb.exr"),
        "train_mask": os.path.join(scene_dir, "train", name + "_mask.png"),
        "test_rgba": os.path.join(scene_dir, "test", name + "_rgba.png"),
        "test_albedo": os.path.join(scene_dir, "test", name + "_albedo.png"),
        "test_rough": os.path.join(scene_dir, "test", name + "_rough.png"),
        "relight": lambda env: os.path.join(scene_dir, "test_rli", f"{env}_{name}.png"),
    }


def tensoir_paths(scene_dir, frame, idx):
    base_path = _tensoir_relpath(frame, scene_dir)
    base_name = Path(frame["file_path"]).name
    test_dir = f"test_{idx:03d}"
    fp = frame["file_path"]
    albedo = fp.replace("rgba", "albedo.png")
    normal = fp.replace("rgba", "normal.png")
    if not os.path.splitext(albedo)[1]:
        albedo += ".png"
    if not os.path.splitext(normal)[1]:
        normal += ".png"
    albedo = albedo if os.path.isabs(albedo) else os.path.normpath(os.path.join(scene_dir, albedo))
    normal = normal if os.path.isabs(normal) else os.path.normpath(os.path.join(scene_dir, normal))
    return {
        "base_path": base_path,
        "rgba": base_path,
        "albedo": albedo,
        "normal": normal,
        "relight": lambda env: os.path.join(scene_dir, test_dir, f"{base_name}_{env}.png"),
    }

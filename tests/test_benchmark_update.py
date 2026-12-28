#!/usr/bin/env python3
"""CPU-only mathematical checks for the IRGS benchmark compatibility evaluation module.

Run:  python tests/test_benchmark_update.py
Checks synthetic PSNR/SSIM, albedo-scale formulas (official keys 0/1/2/3), normal angular MAE,
masked roughness MSE, and dataset metadata definitions. No GPU or dataset is required.
"""
import json
import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
IRGS = os.environ.get("IRGS_ROOT", os.path.join(REPO, "submodules", "IRGS"))
if IRGS not in sys.path:
    sys.path.insert(0, IRGS)
import benchmark_eval as be
import benchmark_data as bd


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + ((" " + str(extra)) if extra else ""))
    if not cond:
        raise AssertionError(name)


def test_metrics():
    a = torch.zeros(3, 16, 16)
    b = torch.full((3, 16, 16), 0.1)
    m = be._metrics_image(a, b, None)
    exp_psnr = -20.0 * math.log10(0.1)
    check("psnr_known_difference", abs(m["psnr"] - exp_psnr) < 1e-3, (m["psnr"], exp_psnr))
    check("ssim_finite_range", 0.0 <= m["ssim"] <= 1.0 + 1e-6, m["ssim"])
    m2 = be._metrics_image(a, a, None)
    check("ssim_identical", abs(m2["ssim"] - 1.0) < 1e-4, m2["ssim"])


def test_albedo_scales():
    r = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [100.0, 10.0, 1.0]])
    s = be._scales_from_ratios(r)
    check("scale0_no_scale", s["0"] == [1.0, 1.0, 1.0], s["0"])
    check("scale1_red_median", abs(s["1"][0] - 1.0) < 1e-6 and s["1"][0] == s["1"][1] == s["1"][2], s["1"])
    check("scale2_channel_median", all(abs(x - 1.0) < 1e-6 for x in s["2"]), s["2"])
    exp_mean = [34.0, 4.0, 1.0]
    check("scale3_channel_mean", all(abs(a - b) < 1e-5 for a, b in zip(s["3"], exp_mean)), s["3"])


def test_normal_mae():
    ang = math.radians(30.0)
    gt = torch.zeros(3, 8, 8); gt[2] = 1.0
    pred = torch.zeros(3, 8, 8)
    pred[0] = math.sin(ang); pred[2] = math.cos(ang)
    mae = be._normal_mae_deg(gt, pred)
    check("normal_mae_30deg", abs(mae - 30.0) < 1e-3, mae)
    # background identical normals contribute zero angle
    gt2 = gt.clone(); pred2 = pred.clone(); gt2[:, :4] = gt[:, :4]; pred2[:, :4] = gt[:, :4]
    mae2 = be._normal_mae_deg(gt2, pred2)
    check("normal_mae_masked_halves", abs(mae2 - 15.0) < 1e-3, mae2)


def test_roughness_mse():
    rough = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    gt_rough = torch.tensor([[[1.5, 1.0], [3.0, 5.0]], [[1.5, 1.0], [3.0, 5.0]], [[1.5, 1.0], [3.0, 5.0]]])
    mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    # masked pixels: (1-1.5)^2 + (2-1)^2 = 0.25+1 =1.25, mean over 3 channels *4 pixels = 1.25/4 =0.3125
    mse = be._roughness_mse_masked(rough, gt_rough, mask)
    check("roughness_masked_mse", abs(mse - 0.3125) < 1e-6, mse)


def test_dataset_specs():
    check("syn4_scenes", bd.scenes_for("syn4relight") == ["air_baloons", "chair", "hotdog", "jugs"])
    check("tensoir_scenes", bd.scenes_for("tensoir") == ["armadillo", "ficus", "hotdog", "lego"])
    check("syn4_geom_50k", bd.dataset_spec("syn4relight")["geometry_iterations"] == 50000)
    check("syn4_stage2_20k", bd.dataset_spec("syn4relight")["iterations"] == 20000)
    check("tensoir_geom_50k", bd.dataset_spec("tensoir")["geometry_iterations"] == 50000)
    check("tensoir_stage2_20k", bd.dataset_spec("tensoir")["iterations"] == 20000)
    check("syn4_rescale_air_baloons_1", bd.dataset_spec("syn4relight")["default_albedo_rescale"]["air_baloons"] == 1)
    check("syn4_rescale_others_2", all(bd.dataset_spec("syn4relight")["default_albedo_rescale"][s] == 2 for s in ["chair", "hotdog", "jugs"]))
    check("tensoir_rescale_2", all(v == 2 for v in bd.dataset_spec("tensoir")["default_albedo_rescale"].values()))


def _load_cfg(name):
    path = os.path.join(REPO, "configs", name)
    txt = open(path).read()
    try:
        import yaml
        return yaml.safe_load(txt)
    except Exception:
        return json.loads(txt)


def test_configs():
    cfg = _load_cfg("syn4relight.yaml")
    check("syn4_native_geom_50000", int(cfg["geometry_iterations"]) == 50000)
    check("syn4_native_warmup_15000", int(cfg["warmup_iterations"]) == 15000)
    check("syn4_native_iter_20000", int(cfg["iterations"]) == 20000)
    t = cfg["train"]
    check("syn4_native_envmap_128", int(t["envmap_resolution"]) == 128)
    check("syn4_native_diffuse_256", int(t["diffuse_sample_num"]) == 256)
    check("syn4_native_lum_prior", bool(t["prior_luminance_only"]))
    check("syn4_native_patch_cfg", int(t["patch_every"]) == 5 and int(t["patch_size"]) == 48 and int(t["patch_samples"]) == 24)
    legacy = _load_cfg("syn4relight_legacy.yaml")
    check("syn4_legacy_preserved", int(legacy["geometry_iterations"]) == 50000 and int(legacy["train"]["iterations"]) == 20000
          and [int(x) for x in legacy["train"]["save_iterations"]] == [5000, 10000, 15000, 20000]
          and [int(x) for x in legacy["train"]["checkpoint_iterations"]] == [5000, 10000, 15000, 20000])
    cfg_t = _load_cfg("tensoir.yaml")
    check("tensoir_geom_50000", int(cfg_t["geometry_iterations"]) == 50000)
    check("tensoir_iter_20000", int(cfg_t["train"]["iterations"]) == 20000)
    check("tensoir_save_list", [int(x) for x in cfg_t["train"]["save_iterations"]] == [5000, 10000, 15000, 20000])
    check("tensoir_ckpt_list", [int(x) for x in cfg_t["train"]["checkpoint_iterations"]] == [5000, 10000, 15000, 20000])
    check("tensoir_samples_256", int(cfg_t["train"]["num_samples"]) == 256)
    check("tensoir_pixels_1024", int(cfg_t["train"]["train_pixels"]) == 1024)
    check("tensoir_chunk_128", int(cfg_t["train"]["chunk_pixels"]) == 128)
    d = _load_cfg("default.yaml")
    check("recap_default_preserved_10000", int(d["train"]["iterations"]) == 10000 and int(d["geometry_iterations"]) == 30000)


def main():
    test_metrics()
    test_albedo_scales()
    test_normal_mae()
    test_roughness_mse()
    test_dataset_specs()
    test_configs()
    print("all benchmark-update CPU checks passed")


if __name__ == "__main__":
    main()

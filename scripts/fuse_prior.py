#!/usr/bin/env python3
"""Confidence-driven multi-view public illumination prior fusion with global + directional reliability.

Inputs: train-only manifest (predictions.json with map_to_world), LuxDiT EXR maps.
Outputs: npz with:
  env: E_prior [256,512,3] energy-normalised world panorama
  confidence: coarse [16,32,1] compatibility map
  conf_dense: direction confidence [64,128,1]
  env_low: low-frequency E_low [64,128,3] (energy-normalised)
  env_high_ratio: E_high/E_low_ratio residual [256,512,3] (dimensionless multiplicative residual)
  view_weights: per-view reliability weights
  manifest: manifest JSON string
No target-scene GT environment is used anywhere.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
IRGS = os.environ.get("IRGS_ROOT", os.path.join(REPO, "submodules", "IRGS"))
sys.path.insert(0, IRGS)
os.chdir(IRGS)
from irhgp.illumination import public_prior as pp
from irhgp.scene.conventions import solid_angle_weights_from_dirs


def log_lum(x, lw):
    return torch.log1p((x.clamp_min(0) * lw).sum(-1).clamp_min(1e-8))


def corr_log(a, b, dirs):
    w = solid_angle_weights_from_dirs(dirs).reshape(-1)
    la = log_lum(a, torch.tensor([.2126, .7152, .0722], device=a.device)).reshape(-1)
    lb = log_lum(b, torch.tensor([.2126, .7152, .0722], device=b.device)).reshape(-1)
    la = la - (la * w).sum() / w.sum(); lb = lb - (lb * w).sum() / w.sum()
    return float((la * lb * w).sum() / ((la * la * w).sum().sqrt() * (lb * lb * w).sum().sqrt() + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--out_report", default=None)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--low_height", type=int, default=64)
    ap.add_argument("--conf_height", type=int, default=64)
    args = ap.parse_args()
    pred_dir = os.path.abspath(args.pred_dir)
    manifest_path = os.path.abspath(args.manifest or os.path.join(pred_dir, "predictions.json"))
    recs = json.load(open(manifest_path))["predictions"]
    if not recs:
        raise ValueError("empty manifest")
    for r in recs:
        if r.get("split") != "train" or r.get("basis_verified") is not True:
            raise ValueError("manifest must be train-only with basis_verified=true")
    t_start = time.time()
    H = args.height
    import pyexr
    lw = torch.tensor([.2126, .7152, .0722], device="cuda")
    maps = []
    names = []
    for r in recs:
        fp = os.path.join(pred_dir, r["file"])
        arr = np.asarray(pyexr.open(fp).get(), dtype=np.float32)
        if arr.ndim != 3 or arr.shape[-1] < 3:
            print("skip invalid", fp, arr.shape); continue
        a = arr[..., :3].copy()
        if not np.isfinite(a).all() or (a < 0).any() or a.max() <= 0:
            # sanitize small invalid values, reject completely invalid
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
            a = np.clip(a, 0.0, None)
            if a.max() <= 0:
                print("skip black/NaN map", fp); continue
        pano = torch.from_numpy(a).cuda()
        wm = pp.to_world(pano, r["map_to_world"], height=H)
        e = float(pp.energy(wm))
        if not math.isfinite(e) or e < 1e-9:
            print("skip zero-energy", fp); continue
        maps.append(wm / e)
        names.append(r.get("train_view_ids", [fp])[0])
    if len(maps) < 2:
        raise RuntimeError("need >=2 valid views")
    V = len(maps)
    stack = torch.stack(maps, 0)  # [V,H,W,3] energy-normalised per view
    dirs = pp.directions(H, "cuda")
    wsa = solid_angle_weights_from_dirs(dirs).reshape(-1)
    lw_lum = (stack.clamp_min(0) * lw).sum(-1)  # [V,H,W]
    logv = torch.log1p(lw_lum)
    # per-view pairwise consistency + brightness stability + saturation/extreme fraction
    w_mean = wsa.reshape(H, 2 * H)
    means = (lw_lum * w_mean).sum((1, 2)) / w_mean.sum()
    med_mean = means.median().clamp_min(1e-8)
    pair = torch.zeros(V, V, device="cuda")
    for i in range(V):
        for j in range(i + 1, V):
            c = corr_log(stack[i], stack[j], dirs)
            pair[i, j] = pair[j, i] = c
    consistency = pair.sum(1) / max(V - 1, 1)
    # directional agreement (log-lum variance across views)
    wmean_log = torch.softmax(consistency * 2.0, dim=0)  # initial weights
    mu = (logv * wmean_log[:, None, None]).sum(0)
    var = (((logv - mu[None]) ** 2) * wmean_log[:, None, None]).sum(0)
    dir_agree = torch.exp(-torch.sqrt(var.clamp_min(0)) / 0.45)  # [H,W]
    # extreme brightness / clipping proxy per view: fraction of pixels > 8x median lum or zero
    clip_frac = ((lw_lum > (lw_lum.median() * 8.0)) | (lw_lum <= 1e-8)).float().mean((1, 2))
    stab = torch.exp(-(torch.log(means / med_mean)).abs())
    view_scores = (consistency.clamp(-1, 1) + 1) * 0.5 * 0.6 + 0.25 * stab + 0.15 * (1.0 - clip_frac.clamp(0, 1))
    view_scores = view_scores.clamp(0.02, 1.0)
    view_weights = (view_scores / view_scores.sum()).detach().cpu().numpy()
    # reliability: color stability + brightness + consistency + confidence + clipping
    chroma_means = []
    for i in range(V):
        rgb = stack[i].reshape(-1, 3)
        rgb_sum = rgb.sum(-1, keepdim=True).clamp_min(1e-8)
        chroma_means.append((rgb / rgb_sum).mean(0))
    chroma_means = torch.stack(chroma_means, 0)  # [V,3]
    chroma_std = float(chroma_means.std(0).mean().detach().item())
    chroma_stab = math.exp(-4.0 * chroma_std)
    bright_stab = float(stab.mean().detach().item())
    clip_score = float((1.0 - clip_frac.mean()).clamp(0, 1).detach().item())
    cons_mean = float(consistency.mean().detach().item())
    cons_min = float(consistency.min().detach().item())
    cons_score = float(np.clip((cons_mean - 0.0) / 0.30, 0.0, 1.0))
    print("view consistency", [round(float(x), 3) for x in consistency])
    print("view weights", [round(float(x), 3) for x in view_weights])
    print("color stability", round(chroma_stab, 4), "brightness stability", round(bright_stab, 4))
    # robust IRLS huber fusion in log1p radiance space per channel
    logs = torch.log1p(stack.clamp_min(0))  # [V,H,W,3]
    wv = view_scores[:, None, None, None]
    agg = None
    for it in range(4):
        agg = (logs * wv).sum(0) / wv.sum(0).clamp_min(1e-8)
        res = (logs - agg).abs().mean(-1, keepdim=True)  # [V,H,W,1]
        delta = 0.35
        hw = torch.where(res <= delta, torch.ones_like(res), delta / (res + 1e-6))
        wv = view_scores[:, None, None, None] * hw
        agg = (logs * wv).sum(0) / wv.sum(0).clamp_min(1e-8)
    env = torch.expm1(agg).clamp_min(1e-6)
    env = env / pp.energy(env)
    # direction confidence at conf_height
    Hc = args.conf_height
    with torch.no_grad():
        da = dir_agree[None, None]
        conf_dense = F.interpolate(da, size=(Hc, 2 * Hc), mode="bilinear", align_corners=False)[0, 0]
        # combine view coverage weight
        conf_dense = conf_dense * float(view_scores.mean().item()) / max(float(view_scores.max().item()), 1e-8)
        conf_dense = (conf_dense / conf_dense.max().clamp_min(1e-8)).clamp(0.05, 1.0)
        conf_mean = float(conf_dense.mean().item())
        conf_score = float(np.clip((conf_mean - 0.10) / 0.70, 0.0, 1.0))
        prior_global_conf = float(np.clip(0.40 * cons_score + 0.25 * conf_score + 0.15 * bright_stab +
                                          0.10 * chroma_stab + 0.10 * clip_score, 0.05, 1.0))
    # multi-scale decomposition
    Hl = args.low_height
    with torch.no_grad():
        low = F.interpolate(env.permute(2, 0, 1)[None], size=(Hl, 2 * Hl), mode="area")[0].permute(1, 2, 0).clamp_min(1e-6)
        low_e = float(pp.energy(low)); low = low / max(low_e, 1e-8)
        low_up = F.interpolate(low.permute(2, 0, 1)[None], size=(H, 2 * H), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).clamp_min(1e-8)
        high_ratio = (env / low_up).clamp(0.05, 20.0)
    # coarse confidence [16,32,1] for compatibility
    with torch.no_grad():
        conf_coarse = F.interpolate(conf_dense[None, None], size=(16, 32), mode="area")[0, 0].clamp(0, 1)
    out = {
        "env": env.cpu().numpy().astype(np.float32),
        "confidence": conf_coarse.cpu().numpy()[..., None].astype(np.float32),
        "conf_dense": conf_dense.cpu().numpy()[..., None].astype(np.float32),
        "env_low": low.cpu().numpy().astype(np.float32),
        "env_high_ratio": high_ratio.cpu().numpy().astype(np.float32),
        "view_weights": view_weights.astype(np.float32),
        "prior_global_conf": np.asarray(prior_global_conf, dtype=np.float32),
        "prior_dir_conf_mean": np.asarray(conf_mean, dtype=np.float32),
        "manifest": json.dumps(recs, ensure_ascii=True),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(args.out_npz, **out)
    report = {
        "n_views": V, "view_names": names, "view_consistency": [round(float(x), 4) for x in consistency],
        "view_weights": [round(float(x), 4) for x in view_weights],
        "env_energy": float(pp.energy(env)), "env_mean_lum": float((env * lw).sum(-1).mean()),
        "conf_dense_mean": float(conf_dense.mean()), "conf_dense_min": float(conf_dense.min()),
        "low_shape": list(low.shape), "high_ratio_minmax": [float(high_ratio.min()), float(high_ratio.max())],
        "split": "train_only", "gt_env_used": False,
        "consistency_mean": cons_mean, "consistency_min": cons_min,
        "color_stability": chroma_stab, "chroma_std": chroma_std,
        "brightness_stability": bright_stab, "clip_score": clip_score,
        "prior_global_conf": prior_global_conf, "prior_dir_conf_mean": conf_mean,
        "reliability_components": {"cons_score": cons_score, "conf_score": conf_score,
                                   "bright_stab": bright_stab, "chroma_stab": chroma_stab,
                                   "clip_score": clip_score},
        "peak_gpu_mem_mib_fusion": int(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        "runtime_s": float(time.time() - t_start),
    }
    if args.out_report:
        json.dump(report, open(args.out_report, "w"), indent=1)
    print(json.dumps(report, indent=1)[:1200])


if __name__ == "__main__":
    main()

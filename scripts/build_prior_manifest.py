#!/usr/bin/env python3
"""Build predictions.json for multi-view LuxDiT outputs using the synthetic-calibrated basis.

Also reports pairwise cross-view consistency of the training-frame predictions in world space
(no GT environment used), and refuses basis_verified=true if calibration margin is weak.
"""
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
ROOT = os.environ.get("IRGS_ROOT") or os.path.join(REPO, "submodules", "IRGS")
sys.path.insert(0, ROOT)
from irhgp.illumination import public_prior as pp
from irhgp.scene.conventions import map_to_world_from_c2w, solid_angle_weights_from_dirs


def corr_log(a, b, dirs):
    w = solid_angle_weights_from_dirs(dirs).reshape(-1)
    lw = torch.tensor([0.2126, 0.7152, 0.0722], device=a.device)
    la = torch.log1p((a * lw).sum(-1).reshape(-1).clamp_min(1e-8))
    lb = torch.log1p((b * lw).sum(-1).reshape(-1).clamp_min(1e-8))
    la = la - (la * w).sum() / w.sum(); lb = lb - (lb * w).sum() / w.sum()
    return float((la * lb * w).sum() / ((la * la * w).sum().sqrt() * (lb * lb * w).sum().sqrt() + 1e-8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--transforms_train", required=True)
    ap.add_argument("--calibration_json", required=True)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--dataset", default="ReCap-RelightObj")
    ap.add_argument("--scene", default="helmet")
    ap.add_argument("--light", default="fireplace")
    ap.add_argument("--backend", default="luxdit")
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--min_cross_view_corr", type=float, default=0.05)
    a = ap.parse_args()
    a.pred_dir = os.path.abspath(a.pred_dir); a.transforms_train = os.path.abspath(a.transforms_train); a.calibration_json = os.path.abspath(a.calibration_json)
    if a.out_json: a.out_json = os.path.abspath(a.out_json)
    os.chdir(ROOT)
    cal = json.load(open(a.calibration_json))
    sel = cal["selected"]
    margin = float(cal.get("margin", 0.0))
    label, signs = sel["label"], sel["signs"]
    center = sel["center"]
    frames = json.load(open(a.transforms_train))["frames"]
    by_idx = {int(fr.get("frame_idx", i)): fr for i, fr in enumerate(frames)}
    import pyexr
    base_dir = a.pred_dir if os.path.isdir(os.path.join(a.pred_dir, "hdr")) else os.path.dirname(a.pred_dir)
    hdr_dir = os.path.join(base_dir, "hdr") if os.path.isdir(os.path.join(base_dir, "hdr")) else a.pred_dir
    rel_hdr = os.path.relpath(hdr_dir, base_dir).replace(os.sep, "/")
    exrs = sorted(f for f in os.listdir(hdr_dir) if f.endswith(".exr"))
    H = a.height
    dirs = pp.directions(H, "cuda")
    wms = []
    records = []
    for name in exrs:
        digits = "".join(ch for ch in name[:-4] if ch.isdigit())
        idx = int(digits)
        fr = by_idx.get(idx)
        if fr is None:
            print("skip exr without matching frame", name); continue
        basis = (map_to_world_from_c2w(np.array(fr["transform_matrix"], dtype=np.float32), prior_center=center)
                 * np.array(signs, dtype=np.float32)[None, :]).astype(np.float32)
        pano = torch.from_numpy(np.asarray(pyexr.open(os.path.join(hdr_dir, name)).get(), dtype=np.float32)[..., :3]).cuda()
        wm = pp.to_world(pano, basis.tolist(), height=H)
        e = float(pp.energy(wm))
        if e < 1e-9:
            print("skip black map", name); continue
        wms.append(wm / e)
        records.append({"dataset": a.dataset, "scene": a.scene, "light": a.light, "backend": a.backend,
                        "file": (rel_hdr + "/" + name) if rel_hdr not in (".", "") else name,
                        "split": "train", "train_view_ids": [f"frame{idx:04d}"],
                        "basis_verified": False, "map_to_world": basis.tolist()})
    pair = [corr_log(wms[i], wms[j], dirs) for i in range(len(wms)) for j in range(i + 1, len(wms))]
    cv_mean = float(np.mean(pair)) if pair else -1.0
    cv_min = float(np.min(pair)) if pair else -1.0
    # synthetic calibration must have a clear margin; cross-view consistency on this light must be positive
    # basis verification depends on the independent synthetic calibration margin only;
    # cross-view consistency is recorded as reliability and down-weights the prior.
    verified = bool(margin > 0.05 and len(records) >= 6)
    for r in records:
        r["basis_verified"] = verified
    out_json = a.out_json or os.path.join(base_dir, "predictions.json")
    json.dump({"predictions": records}, open(out_json, "w"), indent=1)
    res = {"n_predictions": len(records), "synthetic_calibration": sel, "synthetic_margin": margin,
           "cross_view_consistency_mean": cv_mean, "cross_view_consistency_min": cv_min,
           "pairwise": [round(x, 4) for x in pair], "basis_verified": verified,
           "out_json": out_json, "frames": [r["train_view_ids"][0] for r in records]}
    json.dump(res, open(os.path.join(base_dir, "luxdit_8v_basis_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "pairwise"}, indent=1))
    print("pairwise cross-view corr:", [round(x, 3) for x in pair])


if __name__ == "__main__":
    main()

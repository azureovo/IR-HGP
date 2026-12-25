#!/usr/bin/env python3
"""CPU-only check that the LuxDiT prior camera calibration convention is applicable.

The released ReCap prior uses `configs/luxdit_basis_calibration.json` with center +Z and signs
[1,1,1]: LuxDiT EXR maps are assumed centered on the camera forward direction, with local axes
matching the OpenGL/Blender c2w columns (local +X = camera right, +Y = camera up, +Z = -c2w_z).
This script checks that Synthetic4Relight / TensoIR transforms follow the same OpenGL c2w camera
convention and that the derived map_to_world matrix is a valid orthonormal basis with det=-1.
No GPU, weights, or dataset GT environment maps are used.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import benchmark_data as bd


def map_to_world(c2w, center="+Z"):
    R = np.asarray(c2w, dtype=np.float64)[:3, :3]
    col_x = R[:, 0]
    col_y = R[:, 1]
    if center == "+Z":
        col_z = -R[:, 2]
    elif center in ("+Z_opengl", "+Z_backward"):
        col_z = R[:, 2]
    else:
        raise ValueError(center)
    return np.stack([col_x, col_y, col_z], axis=1)


def check_frames(frames, label):
    dets, ortho_errors, basis_dets, forward_dots, look_cos = [], [], [], [], []
    for fr in frames:
        tm = fr.get("transform_matrix")
        if tm is None:
            continue
        c2w = np.asarray(tm, dtype=np.float64)
        if c2w.shape != (4, 4):
            raise ValueError("transform_matrix is not 4x4")
        R = c2w[:3, :3]
        dets.append(float(np.linalg.det(R)))
        ortho_errors.append(float(np.abs(R.T @ R - np.eye(3)).max()))
        M = map_to_world(c2w, "+Z")
        basis_dets.append(float(np.linalg.det(M)))
        # local canonical +Z should map to camera forward (-c2w_z)
        fwd = -R[:, 2]
        forward_dots.append(float(M[:, 2] @ fwd))
        pos = c2w[:3, 3]
        if np.linalg.norm(pos) > 1e-8:
            look_cos.append(float(fwd @ (-pos / np.linalg.norm(pos))))
    out = {
        "label": label, "n_frames": len(dets),
        "det_c2w_minmax": [min(dets), max(dets)],
        "ortho_max_error": max(ortho_errors),
        "basis_det_minmax": [min(basis_dets), max(basis_dets)],
        "local_Z_dot_camera_forward_minmax": [min(forward_dots), max(forward_dots)],
        "forward_dot_to_origin_minmax": [min(look_cos), max(look_cos)] if look_cos else None,
        "openGL_c2w_convention_ok": bool(max(abs(d - 1.0) for d in dets) < 1e-4 and max(ortho_errors) < 1e-4),
        "basis_valid": bool(max(abs(d + 1.0) for d in basis_dets) < 1e-4 and min(forward_dots) > 0.999),
        "cameras_look_toward_object": bool(not look_cos or np.mean(look_cos) > 0.3),
    }
    return out


def synthetic_check():
    # synthetic analytic OpenGL camera looking from +Z toward origin
    c2w = np.eye(4)
    c2w[:3, 3] = [0.0, 0.0, 3.0]  # camera at +Z looking -Z? OpenGL forward = -c2w_z = [0,0,-1]
    return check_frames([{"transform_matrix": c2w.tolist()}], "synthetic_opengl_camera")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["syn4relight", "tensoir", "recap"])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--json_out", default=None)
    a = ap.parse_args()
    dataset = bd.normalize_dataset(a.dataset)
    repo_root = bd.repo_root_from_script()
    sdir, root = bd.scene_dir_for(dataset, a.scene, a.data_root, repo_root)
    if sdir is None or not os.path.isdir(sdir):
        raise SystemExit(f"scene directory not found: {sdir}")
    if dataset == "recap":
        tpath = os.path.join(sdir, "fireplace", "transforms_train.json")
    else:
        tpath = os.path.join(sdir, "transforms_train.json")
    if not os.path.exists(tpath):
        raise SystemExit("transforms_train.json not found: " + tpath)
    frames = json.load(open(tpath))["frames"]
    result = check_frames(frames, f"{dataset}/{a.scene}")
    result["synthetic"] = synthetic_check()
    result["calibration_note"] = (
        "configs/luxdit_basis_calibration.json uses selected M_fwd with center +Z and signs [1,1,1] "
        "relative to OpenGL/Blender camera-to-world frames; map_to_world maps canonical local +Z "
        "to camera forward (-c2w_z). Dataset transforms are checked against this convention without "
        "using any GT environment map.")
    print(json.dumps(result, indent=2))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(result, f, indent=2)
    ok = result["openGL_c2w_convention_ok"] and result["basis_valid"] and result["cameras_look_toward_object"] and result["synthetic"]["basis_valid"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

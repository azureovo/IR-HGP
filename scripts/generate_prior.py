#!/usr/bin/env python3
"""Run a public offline illumination predictor (LuxDiT reference backend) on training views.

The original closed-source GIFP is NOT included. This wrapper runs a public external backend
(LuxDiT) and exchanges only EXR files plus a manifest through files. It can auto-discover the
default checkout/weights/environment layout created by `scripts/install_luxdit.sh` and
`scripts/download_prior_weights.sh`; explicit paths and LUXDIT_REPO/LUXDIT_WEIGHTS/LUXDIT_PYTHON
environment variables still take precedence.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from luxdit_paths import LuxDiTPathError, resolve_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["luxdit"], default="luxdit")
    ap.add_argument("--repo", default=os.environ.get("LUXDIT_REPO"),
                    help="LuxDiT checkout (default: $LUXDIT_REPO or <repo>/third_party/LuxDiT)")
    ap.add_argument("--weights", default=os.environ.get("LUXDIT_WEIGHTS"),
                    help="weight root (default: $LUXDIT_WEIGHTS or <repo>/weights)")
    ap.add_argument("--python", default=os.environ.get("LUXDIT_PYTHON"),
                    help="LuxDiT-compatible Python executable (auto-detected if omitted)")
    ap.add_argument("--images", required=True, help="directory with 4-8 training-only images")
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--resolution", nargs=2, type=int, default=[480, 720])
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        res = resolve_all(repo=a.repo, weights=a.weights, python=a.python, repo_root=repo_root,
                          require=not a.dry_run, require_python=not a.dry_run)
    except LuxDiTPathError as e:
        raise SystemExit("[prior] ERROR: " + str(e))
    lay = res["layout"]
    repo = res["repo"]
    weights = res["weights"]
    python = res["python"] or "<LUXDIT_PYTHON>"
    image_dir = lay["image_dir"] or os.path.join(weights, "LuxDiT", "luxdit_image")
    merge_dir = lay["merge_dir"] or os.path.join(weights, "LuxDiT", "hdr_merge_mlp")
    cog_dir = lay["cogvideo_dir"] or os.path.join(weights, "CogVideoX-5b-I2V")

    if a.dry_run and res["errors"]:
        print("[prior] dry-run setup warnings:", flush=True)
        for e in res["errors"]:
            print("  - " + e, flush=True)
    out = os.path.abspath(a.output)
    inp = os.path.join(out, "input")
    if a.dry_run:
        if os.path.isdir(a.images):
            files = sorted(f for f in os.listdir(a.images)
                           if f.lower().endswith((".png", ".jpg", ".jpeg", ".exr", ".hdr")))
        else:
            files = []
        if not files:
            print("[prior] dry-run note: input directory missing or has no images: %s "
                  "(runtime will require 4-8 training views)" % a.images, flush=True)
        print("[prior] dry-run input images:", a.images, "-> runtime input:", inp, flush=True)
        print("[prior] dry-run output dir:", out, flush=True)
        print("[prior] dry-run input images found:", len(files), flush=True)
    else:
        if not os.path.isdir(a.images):
            raise SystemExit("[prior] ERROR: input image directory not found: " + a.images)
        files = sorted(f for f in os.listdir(a.images)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".exr", ".hdr")))
        if not files:
            raise SystemExit("[prior] ERROR: no input images found in " + a.images)
        os.makedirs(out, exist_ok=True)
        os.makedirs(inp, exist_ok=True)
        for f in files:
            dst = os.path.join(inp, f)
            src = os.path.abspath(os.path.join(a.images, f))
            if src != os.path.abspath(dst):
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(src, dst)

    cfg_src = os.path.join(repo, "configs", "luxdit_base.yaml")
    cfg_path = os.path.join(out, "luxdit_base_local.yaml")
    if a.dry_run:
        if not os.path.isfile(cfg_src):
            cfg_path = cfg_src
        print("[prior] dry-run config (not written; generated at runtime):", cfg_path, flush=True)
    elif os.path.isfile(cfg_src):
        txt = open(cfg_src).read()
        txt = txt.replace("THUDM/CogVideoX-5b-I2V", os.path.abspath(cog_dir))
        txt = txt.replace("zai-org/CogVideoX-5b-I2V", os.path.abspath(cog_dir))
        open(cfg_path, "w").write(txt)
    else:
        cfg_path = cfg_src  # missing LuxDiT checkout config

    cmd1 = [python, "inference_luxdit.py", "--config", cfg_path,
            "--transformer_path", image_dir,
            "--input_dir", inp, "--output_dir", out,
            "--resolution", str(a.resolution[0]), str(a.resolution[1]),
            "--guidance_scale", str(a.guidance), "--num_inference_steps", str(a.steps),
            "--seed", str(a.seed), "--data_type", "image"]
    cmd2 = [python, "hdr_merger.py", "--model_path", merge_dir,
            "--input_dir", os.path.join(out, "ldr_log"), "--output_dir", os.path.join(out, "hdr")]
    print("[prior] LuxDiT repo:", repo)
    print("[prior] LuxDiT weights:", weights, "(layout:", lay["layout"] + ")")
    print("[prior] LuxDiT python:", python)
    print("[prior] running:", " ".join(cmd1))
    if a.dry_run:
        print("[prior] hdr merge:", " ".join(cmd2))
        print("[prior] dry-run only: no directories/files/symlinks created; GPU inference is not launched", flush=True)
        return

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    if not env.get("CUDA_VISIBLE_DEVICES"):
        print("[prior] note: CUDA_VISIBLE_DEVICES is unset; LuxDiT/PyTorch will use the default visible GPU. "
              "On multi-GPU hosts export CUDA_VISIBLE_DEVICES to the desired GPU UUID/ID.", flush=True)
    t0 = time.time()
    for cmd in (cmd1, cmd2):
        r = subprocess.run(cmd, cwd=repo, env=env)
        if r.returncode != 0:
            raise SystemExit("[prior] ERROR: LuxDiT backend command failed (rc=%d): %s" % (r.returncode, " ".join(cmd)))
    elapsed = time.time() - t0

    ldr_dir = os.path.join(out, "ldr_log")
    hdr_dir = os.path.join(out, "hdr")
    ldr = sorted(f for f in os.listdir(ldr_dir) if f.endswith(("_ldr.png", "_log.png"))) if os.path.isdir(ldr_dir) else []
    exrs = sorted(f for f in os.listdir(hdr_dir) if f.endswith(".exr")) if os.path.isdir(hdr_dir) else []
    if not exrs:
        raise SystemExit("[prior] ERROR: LuxDiT/HDR merger produced no EXR files under " + hdr_dir)
    meta = {"backend": a.backend, "images": files, "n_input_views": len(files),
            "n_ldr_log_png": len(ldr), "n_exr": len(exrs), "seconds": elapsed,
            "output": out, "hdr_dir": hdr_dir, "ldr_log_dir": ldr_dir,
            "luxdit_repo": repo, "luxdit_weights": weights, "layout": lay["layout"],
            "image_dir": os.path.abspath(image_dir), "merge_dir": os.path.abspath(merge_dir),
            "cogvideo_dir": os.path.abspath(cog_dir), "luxdit_python": python,
            "commands": [cmd1, cmd2],
            "note": "Public offline predictor (LuxDiT) used as the optional illumination prior; not GIFP/SDS."}
    json.dump(meta, open(os.path.join(out, "backend_meta.json"), "w"), indent=1)
    print("[prior] done ->", hdr_dir, "exr=", len(exrs), "seconds=%.1f" % elapsed)


if __name__ == "__main__":
    main()

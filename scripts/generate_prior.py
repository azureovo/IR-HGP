#!/usr/bin/env python3
"""Run a public offline illumination predictor (LuxDiT reference backend) on training views.

The original closed-source GIFP is NOT included. This wrapper runs a public external backend
(e.g. LuxDiT) and only exchanges EXR files plus a manifest through files. Set LUXDIT_REPO,
LUXDIT_WEIGHTS and a LuxDiT-compatible python via --python; no weights are downloaded here.
"""
import argparse, os, shutil, subprocess, sys, json, time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["luxdit"], default="luxdit")
    ap.add_argument("--repo", default=os.environ.get("LUXDIT_REPO"))
    ap.add_argument("--weights", default=os.environ.get("LUXDIT_WEIGHTS"))
    ap.add_argument("--python", default=os.environ.get("LUXDIT_PYTHON", sys.executable))
    ap.add_argument("--images", required=True, help="directory with 4-8 training-only images")
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--resolution", nargs=2, type=int, default=[480, 720])
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.repo or not a.weights:
        raise SystemExit("Set --repo/--weights (or LUXDIT_REPO/LUXDIT_WEIGHTS) to the external LuxDiT checkout/weights.")
    out = os.path.abspath(a.output); os.makedirs(out, exist_ok=True)
    inp = os.path.join(out, "input"); os.makedirs(inp, exist_ok=True)
    files = sorted(f for f in os.listdir(a.images) if f.lower().endswith((".png", ".jpg", ".jpeg", ".exr")))
    for f in files:
        dst = os.path.join(inp, f)
        if os.path.abspath(os.path.join(a.images, f)) != os.path.abspath(dst):
            if os.path.exists(dst): os.remove(dst)
            os.symlink(os.path.abspath(os.path.join(a.images, f)), dst)
    cfg_src = os.path.join(a.repo, "configs", "luxdit_base.yaml")
    txt = open(cfg_src).read().replace("THUDM/CogVideoX-5b-I2V", os.path.join(a.weights, "CogVideoX-5b-I2V"))
    cfg = os.path.join(out, "luxdit_base_local.yaml"); open(cfg, "w").write(txt)
    cmd1 = [a.python, "inference_luxdit.py", "--config", cfg,
            "--transformer_path", os.path.join(a.weights, "LuxDiT", "luxdit_image"),
            "--input_dir", inp, "--output_dir", out,
            "--resolution", str(a.resolution[0]), str(a.resolution[1]),
            "--guidance_scale", str(a.guidance), "--num_inference_steps", str(a.steps),
            "--seed", str(a.seed), "--data_type", "image"]
    cmd2 = [a.python, "hdr_merger.py", "--model_path", os.path.join(a.weights, "LuxDiT", "hdr_merge_mlp"),
            "--input_dir", os.path.join(out, "ldr_log"), "--output_dir", os.path.join(out, "hdr")]
    print("[prior] running:", " ".join(cmd1))
    if a.dry_run:
        print("[prior] hdr merge:", " ".join(cmd2)); return
    t0 = time.time()
    for cmd in (cmd1, cmd2):
        r = subprocess.run(cmd, cwd=a.repo, env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0")))
        if r.returncode != 0: raise SystemExit("backend command failed: rc=%d" % r.returncode)
    json.dump({"backend": a.backend, "images": files, "seconds": time.time() - t0,
               "output": out, "note": "public offline predictor used as replacement prior; not GIFP/SDS"},
              open(os.path.join(out, "backend_meta.json"), "w"), indent=1)
    print("[prior] done ->", os.path.join(out, "hdr"))

if __name__ == "__main__":
    main()

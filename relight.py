#!/usr/bin/env python3
"""Relight a trained IR-HGP model with a new HDR latitude-longitude environment map."""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

def infer_source(model_path):
    p = os.path.join(model_path, "source_path.txt")
    if os.path.exists(p): return open(p).read().strip()
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--source_path", default=None)
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--env", required=True, help="HDR/EXR environment map")
    ap.add_argument("--relight_source_path", default=None)
    ap.add_argument("--relight_split", default="test")
    ap.add_argument("--relight_env_transform", default="[[0,-1,0],[0,0,1],[-1,0,0]]")
    ap.add_argument("--iteration", type=int, default=-1)
    ap.add_argument("--max_views", type=int, default=0)
    ap.add_argument("--save_images", type=int, default=3)
    ap.add_argument("--num_samples", type=int, default=128)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--no_lpips", action="store_true")
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    src = a.source_path or infer_source(a.model_path)
    if src is None: raise SystemExit("source_path missing: pass -s DATASET")
    rsrc = a.relight_source_path or src
    out = a.output_dir or os.path.join(a.model_path, "relight")
    argv = ["--source_path", os.path.abspath(src), "--model_path", os.path.abspath(a.model_path),
            "--iteration", str(a.iteration), "--split", "test", "--max_views", str(a.max_views),
            "--save_images", str(a.save_images), "--num_samples", str(a.num_samples),
            "--output_dir", os.path.abspath(out), "--use_hvd",
            "--relight_env_path", os.path.abspath(a.env), "--relight_source_path", os.path.abspath(rsrc),
            "--relight_split", a.relight_split, "--relight_env_transform", a.relight_env_transform]
    if a.no_lpips: argv.append("--no_lpips")
    if a.extra: argv += a.extra.split()
    from irhgp.training.evaluator import main as ev
    ev(argv)

if __name__ == "__main__":
    main()

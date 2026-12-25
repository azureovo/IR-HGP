#!/usr/bin/env python3
"""IR-HGP training entrypoint (Ref-Gaussian geometry -> illumination prior -> inverse rendering).

Minimal usage:
    python train.py -s DATASET -m OUTPUT
    python train.py -s DATASET -m OUTPUT --refgs_ckpt REFGS.pth --prior_npz PRIOR.npz
Crash-safe resume: python train.py -s DATASET -m OUTPUT --resume_checkpoint OUTPUT/point_cloud/iteration_N/training_state.pt \
    --init_mode full --refgs_ckpt REFGS.pth --prior_npz PRIOR.npz
"""
import argparse, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def load_config(path):
    txt = open(path).read()
    try:
        import yaml
        return yaml.safe_load(txt) or {}
    except Exception:
        return json.loads(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--source_path", required=True)
    ap.add_argument("-m", "--model_path", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "configs/default.yaml"))
    ap.add_argument("--refgs_ckpt", default=None)
    ap.add_argument("--pipeline", choices=["auto", "train"], default="auto",
                    help="auto: call scripts/run_pipeline.sh style geometry/prior resolution is done by caller; "
                         "train.py expects --refgs_ckpt or runs geometry stage itself.")
    ap.add_argument("--prior_npz", default=None)
    ap.add_argument("--prior_mode", choices=["auto", "none"], default="auto")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--geometry_iterations", type=int, default=None)
    ap.add_argument("--no_clearcoat", action="store_true")
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    cfg = load_config(a.config)
    train_cfg = dict(cfg.get("train", {}))
    if a.no_clearcoat:
        train_cfg["use_clearcoat"] = False
    source = os.path.abspath(a.source_path); model = os.path.abspath(a.model_path)
    os.makedirs(model, exist_ok=True)
    with open(os.path.join(model, "source_path.txt"), "w") as f:
        f.write(source + "\n")
    irgs_root = os.environ.get("IRGS_ROOT", os.path.join(HERE, "submodules", "IRGS"))
    if not os.path.isdir(irgs_root):
        raise SystemExit("IRGS_ROOT not found. Run scripts/install.sh or set IRGS_ROOT to the IRGS checkout.")
    refgs = a.refgs_ckpt or os.path.join(model, "refgs", "chkpnt30000.pth")
    if not os.path.exists(refgs):
        gi = a.geometry_iterations or cfg.get("geometry_iterations", 30000)
        cmd = [sys.executable, "train_refgaussian.py", "-s", source, "-m", os.path.join(model, "refgs"),
               "--eval", "-w", "--lambda_mask_entropy", "0.05", "--iterations", str(gi)]
        print("[train.py] running Ref-Gaussian geometry stage:", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=irgs_root)
        if r.returncode != 0:
            sys.exit(r.returncode)
        refgs = os.path.join(model, "refgs", f"chkpnt{gi}.pth")
    argv = ["--source_path", source, "--model_path", model, "--init_mode", "full",
            "--refgs_ckpt", refgs, "--start_iteration", "0"]
    if a.iterations is not None:
        argv += ["--iterations", str(a.iterations)]
    elif "iterations" in train_cfg:
        argv += ["--iterations", str(train_cfg["iterations"])]
    if a.prior_npz and a.prior_mode != "none":
        argv += ["--prior_npz", os.path.abspath(a.prior_npz)]
    for k, v in train_cfg.items():
        if k == "iterations":
            continue
        if isinstance(v, bool):
            flag = k if v else "no_" + k
            if v:
                argv.append("--" + k)
            elif k in ("use_clearcoat", "alt_cycles", "eval_val"):
                argv.append("--no_" + k)
        elif isinstance(v, list):
            argv.append("--" + k); argv += [str(x) for x in v]
        else:
            argv += ["--" + k, str(v)]
    if a.extra:
        argv += a.extra.split()
    from irhgp.training.trainer import main as train_main
    train_main(argv)


if __name__ == "__main__":
    main()

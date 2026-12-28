#!/usr/bin/env python3
"""Check an IR-HGP + optional LuxDiT public installation and print actionable next steps.

Run inside the IR-HGP Python environment after `conda activate irhgp` (or with IRHGP_PYTHON):
    python scripts/check_environment.py
Use --json for machine-readable output. Exit status is 0 only if critical checks pass;
optional LuxDiT checks are reported separately and can be skipped with --no-luxdit.
"""
import argparse
import ctypes
import importlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import luxdit_paths as lp

REQUIRED_IRHGP_MODULES = [
    "torch", "torchvision", "numpy", "scipy", "cv2", "PIL", "imageio", "lpips", "yaml",
    "tqdm", "pyexr", "trimesh", "open3d", "plyfile", "kornia", "mediapy", "skimage",
    "nvdiffrast", "diff_surfel_rasterization", "simple_knn", "surfel_tracer", "scene.light",
    "irhgp", "irhgp.materials.brdf", "irhgp.gaussian_renderer.renderer",
    "irhgp.training.trainer", "irhgp.training.evaluator", "irhgp.illumination.prior",
    "irhgp.native.compat", "irhgp.native.irgs_runtime", "irhgp.native.trainer",
    "irhgp.native.evaluator", "irhgp.native.eval_sharded",
]
LUXDIT_MODULES = ["torch", "torchvision", "diffusers", "transformers", "accelerate", "peft", "omegaconf", "cv2", "imageio", "mediapy"]


def check_optix_runtime():
    notes = []
    dirs = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    lib = None
    for d in dirs:
        for name in ("libnvoptix.so.1", "libnvoptix.so.550.107.02"):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                lib = p
                break
        if lib:
            break
    if lib is None:
        try:
            out = subprocess.check_output(["ldconfig", "-p"], stderr=subprocess.DEVNULL, text=True)
            if "libnvoptix" in out:
                lib = "ldconfig:libnvoptix"
        except Exception:
            pass
    if lib:
        notes.append("libnvoptix found: " + lib)
    else:
        notes.append("libnvoptix.so.1 NOT found on LD_LIBRARY_PATH/ldconfig")
    found_bin = None
    for d in dirs + [os.path.dirname(os.path.abspath(sys.executable)), "/usr/share/nvidia"]:
        cand = os.path.join(d, "nvoptix.bin")
        if os.path.isfile(cand):
            found_bin = cand
            break
    if found_bin:
        notes.append("nvoptix.bin found: " + found_bin)
    else:
        notes.append("nvoptix.bin not found on LD_LIBRARY_PATH")
    return bool(lib), notes


def check_irhgp(args):
    rep = {"ok": True, "modules": {}, "notes": [], "irgs": {}}
    # OptiX preflight before importing surfel_tracer (a missing runtime can segfault at import/call).
    optix_ok, optix_notes = check_optix_runtime()
    rep["notes"].extend(optix_notes)
    for m in REQUIRED_IRHGP_MODULES:
        if m == "surfel_tracer":
            # Probe in a child process: a missing OptiX runtime can segfault during import.
            probe = subprocess.run([sys.executable, "-c", "import surfel_tracer; print('SURFEL_OK')"],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if probe.returncode == 0 and "SURFEL_OK" in probe.stdout:
                rep["modules"][m] = "OK"
            else:
                detail = probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else ""
                rep["modules"][m] = "FAIL: import rc=%s %s (check OptiX runtime; see README.md, Installation)" % (probe.returncode, detail[:160])
                rep["ok"] = False
            continue
        try:
            mod = importlib.import_module(m)
            ver = getattr(mod, "__version__", "")
            rep["modules"][m] = ("OK " + str(ver)).strip()
        except Exception as e:
            rep["modules"][m] = "FAIL: %s: %s" % (type(e).__name__, str(e)[:200])
            rep["ok"] = False
    try:
        import torch
        rep["torch"] = torch.__version__
        rep["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            rep["cuda_device"] = torch.cuda.get_device_name(0)
    except Exception as e:
        rep["cuda_available"] = False
        rep["notes"].append("torch check failed: %r" % (e,))
    if not rep.get("cuda_available"):
        rep["notes"].append("CUDA not available in this process; check GPU driver/CUDA_VISIBLE_DEVICES before training/eval.")
    if not shutil.which("ninja"):
        rep["notes"].append("ninja not found on PATH (needed for building/compiling PyTorch CUDA extensions).")
        rep["ok"] = False
    if not os.environ.get("CUDA_HOME") or not shutil.which("nvcc"):
        rep["notes"].append("CUDA_HOME/nvcc not configured on PATH; runtime JIT CUDA extensions (e.g. nvdiffrast at first "
                            "training step) may fail. Export CUDA_HOME=/usr/local/cuda-11.8 and prepend $CUDA_HOME/bin to PATH.")
    irgs_root = args.irgs_root or os.environ.get("IRGS_ROOT") or os.path.join(REPO_ROOT, "submodules", "IRGS")
    rep["irgs"]["root"] = irgs_root
    rep["irgs"]["exists"] = os.path.isdir(irgs_root)
    if not rep["irgs"]["exists"]:
        rep["ok"] = False
        rep["irgs"]["error"] = "IRGS checkout not found; clone pinned c484710 into submodules/IRGS or set IRGS_ROOT"
    else:
        for f in ("train_refgaussian.py", "submodules/diff-surfel-rasterization", "submodules/simple-knn",
                  "submodules/surfel_tracer", "submodules/raytracing"):
            rep["irgs"][f] = os.path.exists(os.path.join(irgs_root, f))
        try:
            from irhgp.native import irgs_runtime as nrt
            present = {rel for rel, _ in nrt.overlay_files()}
            need = {"train.py", "arguments/__init__.py", "gaussian_renderer/__init__.py",
                    "utils/loss_utils.py", "native_ext/runtime.py", "irgs_unified_eval.py",
                    "highlight_metrics.py"}
            rep["irgs"]["native_overlay_missing"] = sorted(need - present)
            if need - present:
                rep["ok"] = False
        except Exception as e:
            rep["irgs"]["native_overlay_error"] = "%s: %s" % (type(e).__name__, str(e)[:160])
            rep["ok"] = False
        if os.path.isdir(os.path.join(irgs_root, ".git")):
            try:
                head = subprocess.check_output(["git", "-C", irgs_root, "rev-parse", "HEAD"], text=True).strip()
                rep["irgs"]["git_head"] = head
                if not head.startswith("c484710"):
                    rep["notes"].append("IRGS HEAD %s differs from tested pinned commit c484710..." % head[:12])
            except Exception:
                pass
    return rep


def check_luxdit(args):
    rep = {"ok": True, "errors": [], "notes": [], "warnings": []}
    try:
        res = lp.resolve_all(repo=args.luxdit_repo, weights=args.luxdit_weights, python=args.luxdit_python,
                             repo_root=REPO_ROOT, require=False, require_python=False)
    except Exception as e:
        rep["ok"] = False
        rep["errors"].append(repr(e))
        return rep
    rep["repo"] = res["repo"]
    rep["weights"] = res["weights"]
    rep["python"] = res["python"]
    rep["layout"] = res["layout"]
    rep["warnings"].extend(res["errors"])
    if res["layout"].get("layout") == "flat":
        rep["warnings"].append("flat weight layout detected; run bash scripts/download_prior_weights.sh to get canonical layout")
    if not res["python"]:
        rep["errors"].append("LuxDiT Python not found; run bash scripts/install_luxdit.sh or set LUXDIT_PYTHON")
    else:
        env = os.environ.copy()
        env["PYTHONPATH"] = res["repo"] + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [res["python"], "-c",
               "import importlib; mods=" + repr(LUXDIT_MODULES) + "; "
               "print('|'.join(m + '=' + ('OK ' + str(getattr(importlib.import_module(m), '__version__', ''))).strip() for m in mods))"]
        try:
            p = subprocess.run(cmd, cwd=res["repo"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=120)
            rep["imports_raw"] = p.stdout.strip()[-2000:]
            if p.returncode != 0:
                rep["ok"] = False
                rep["errors"].append("LuxDiT environment import check failed (rc=%d)" % p.returncode)
        except Exception as e:
            rep["ok"] = False
            rep["errors"].append("could not run LuxDiT python: %r" % (e,))
        # torch/cuda availability in LuxDiT env
        try:
            p = subprocess.run([res["python"], "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
                               cwd=res["repo"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            rep["torch_cuda"] = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
            if p.returncode != 0 or not rep["torch_cuda"].endswith("True"):
                rep["warnings"].append("LuxDiT torch/CUDA check: " + rep["torch_cuda"])
        except Exception as e:
            rep["warnings"].append("LuxDiT torch check failed: %r" % (e,))
    if res["errors"]:
        rep["ok"] = False
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--irgs-root", default=None)
    ap.add_argument("--luxdit-repo", default=None)
    ap.add_argument("--luxdit-weights", default=None)
    ap.add_argument("--luxdit-python", default=None)
    ap.add_argument("--no-luxdit", action="store_true", help="skip optional LuxDiT checks")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    out = {"irhgp": check_irhgp(args)}
    if not args.no_luxdit:
        out["luxdit"] = check_luxdit(args)
    ok = out["irhgp"]["ok"] and (args.no_luxdit or out["luxdit"]["ok"])
    out["ok"] = ok
    if args.json:
        print(json.dumps(out, indent=2))
        sys.exit(0 if ok else 1)
    r = out["irhgp"]
    print("== IR-HGP environment ==")
    print("python:", sys.executable)
    print("modules:")
    for k, v in r["modules"].items():
        if not v.startswith("OK"):
            print("  %-34s %s" % (k, v))
    print("  torch:", r.get("torch"), "cuda_available:", r.get("cuda_available"), r.get("cuda_device", ""))
    for n in r["notes"]:
        print("  note:", n)
    print("IRGS_ROOT:", r["irgs"].get("root"), "exists:", r["irgs"].get("exists"))
    if "luxdit" in out:
        l = out["luxdit"]
        print("== LuxDiT (optional public illumination prior) ==")
        print("repo:", l.get("repo"), "weights:", l.get("weights"), "layout:", (l.get("layout") or {}).get("layout"), "python:", l.get("python"))
        if "torch_cuda" in l:
            print("torch/cuda:", l.get("torch_cuda"))
        for e in l.get("errors", []):
            print("  ERROR:", e)
        for w in l.get("warnings", []):
            print("  warning:", w)
        if l.get("imports_raw"):
            print("  imports:", l["imports_raw"].splitlines()[-1][:500])
    print("\n== Summary ==")
    print("PASS" if ok else "FAIL / INCOMPLETE")
    if not r["ok"]:
        print("Next: run `bash scripts/install.sh` (after activating the irhgp env), build IRGS CUDA/OptiX extensions, "
              "and install matching OptiX runtime libs (see README.md, Installation).")
    if "luxdit" in out and not out["luxdit"]["ok"]:
        print("Next (optional prior): `bash scripts/install_luxdit.sh`, `bash scripts/download_prior_weights.sh`, "
              "then re-run this check; or pass --no_prior explicitly to train without a prior.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

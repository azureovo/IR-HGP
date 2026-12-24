#!/usr/bin/env python3
"""Prepare a public LuxDiT-based illumination prior for a benchmark scene.

This wrapper reuses the existing IR-HGP prior interface scripts:
  scripts/generate_prior.py -> scripts/build_prior_manifest.py -> scripts/fuse_prior.py.
It selects training-only views, converts Synthetic4Relight EXR training images to LDR PNG when
needed, and never uses test images or target-scene GT environment maps. LuxDiT/CogVideoX weights
are external and must be supplied by the user; missing weights are a hard error (use --no_prior to
explicitly run without the generative prior).
"""
import os
import shlex
import subprocess
import sys

import benchmark_data as bd


def prior_paths(dataset, scene, output_root):
    dataset = bd.normalize_dataset(dataset)
    base = os.path.join(os.path.abspath(output_root), "priors", dataset, scene)
    return {
        "work_dir": base,
        "input_images": os.path.join(base, "prior_images"),
        "pred_dir": os.path.join(base, "predictions"),
        "manifest": os.path.join(base, "predictions", "predictions.json"),
        "npz": os.path.join(base, f"prior_luxdit_{dataset}_{scene}.npz"),
        "report": os.path.join(base, f"prior_{dataset}_{scene}_report.json"),
    }


def luxdit_settings(args_like=None, env=None):
    env = env or os.environ
    get = lambda k, d=None: getattr(args_like, k, None) if args_like is not None else None
    repo = get("luxdit_repo") or env.get("LUXDIT_REPO")
    weights = get("luxdit_weights") or env.get("LUXDIT_WEIGHTS")
    python = get("luxdit_python") or env.get("LUXDIT_PYTHON") or sys.executable
    return repo, weights, python


def plan_and_prepare_prior(dataset, scene, data_root, output_root, repo_root=None,
                           calibration_json=None, luxdit_repo=None, luxdit_weights=None,
                           luxdit_python=None, n_views=8, dry_run=True):
    """Return a dict with commands and paths. When dry_run=False, execute them and validate outputs."""
    dataset = bd.normalize_dataset(dataset)
    repo_root = repo_root or bd.repo_root_from_script()
    pp = prior_paths(dataset, scene, output_root)
    calib = os.path.abspath(calibration_json or os.path.join(repo_root, "docs", "luxdit_basis_calibration.json"))
    env_repo = luxdit_repo or os.environ.get("LUXDIT_REPO") or "<LUXDIT_REPO>"
    env_weights = luxdit_weights or os.environ.get("LUXDIT_WEIGHTS") or "<LUXDIT_WEIGHTS>"
    env_python = luxdit_python or os.environ.get("LUXDIT_PYTHON") or sys.executable
    py = sys.executable
    cmds = []
    info = {"dataset": dataset, "scene": scene, "prior_npz": pp["npz"], "prior_report": pp["report"],
            "pred_dir": pp["pred_dir"], "input_images": pp["input_images"], "commands": [], "warnings": []}
    if dry_run:
        # show commands with placeholders if LuxDiT paths are not configured
        cmds = [
            [py, os.path.join(repo_root, "scripts", "generate_prior.py"), "--backend", "luxdit",
             "--repo", env_repo, "--weights", env_weights, "--python", env_python,
             "--images", pp["input_images"], "--output", pp["pred_dir"], "--seed", "33"],
            [py, os.path.join(repo_root, "scripts", "build_prior_manifest.py"),
             "--pred_dir", pp["pred_dir"], "--transforms_train", os.path.join(bd.cache_dir_for(dataset, scene, output_root), "transforms_train.json"),
             "--calibration_json", calib, "--dataset", bd.dataset_spec(dataset)["name"],
             "--scene", scene, "--light", "single", "--height", "64"],
            [py, os.path.join(repo_root, "scripts", "fuse_prior.py"), "--pred_dir", pp["pred_dir"],
             "--out_npz", pp["npz"], "--out_report", pp["report"], "--height", "256", "--low_height", "64"],
        ]
        if "<LUXDIT" in env_repo or "<LUXDIT" in env_weights:
            info["warnings"].append("LUXDIT_REPO/LUXDIT_WEIGHTS not configured; actual run will require them or --no_prior")
        info["commands"] = [" ".join(shlex.quote(c) for c in cmd) for cmd in cmds]
        return info

    # Actual execution: require LuxDiT configuration and existing calibration/scripts.
    if not luxdit_repo or not luxdit_weights:
        raise RuntimeError(
            "LuxDiT prior generation requested, but LUXDIT_REPO/LUXDIT_WEIGHTS are not set. "
            "Obtain LuxDiT and CogVideoX-5b-I2V weights (see docs/MODELS.md), set LUXDIT_REPO, "
            "LUXDIT_WEIGHTS and LUXDIT_PYTHON, or pass --no_prior explicitly to run without a prior.")
    if not os.path.isdir(luxdit_repo):
        raise FileNotFoundError("LUXDIT_REPO does not exist: " + luxdit_repo)
    if not os.path.isdir(luxdit_weights):
        raise FileNotFoundError("LUXDIT_WEIGHTS does not exist: " + luxdit_weights)
    if not os.path.isfile(calib):
        raise FileNotFoundError("calibration JSON not found: " + calib)
    bd.ensure_cache(dataset, scene, data_root=data_root, output_root=output_root, need_train=True,
                    repo_root=repo_root)
    pim = bd.prepare_prior_images(dataset, scene, data_root=data_root, output_root=output_root,
                                  n_views=n_views, repo_root=repo_root)
    # copy/link prior images into the work path used in the command
    os.makedirs(pp["input_images"], exist_ok=True)
    for v in pim["views"]:
        dst = os.path.join(pp["input_images"], os.path.basename(v["image"]))
        if os.path.abspath(v["image"]) != os.path.abspath(dst):
            if os.path.exists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(v["image"]), dst)
    os.makedirs(pp["work_dir"], exist_ok=True)
    cmds = [
        [py, os.path.join(repo_root, "scripts", "generate_prior.py"), "--backend", "luxdit",
         "--repo", luxdit_repo, "--weights", luxdit_weights, "--python", luxdit_python or sys.executable,
         "--images", pp["input_images"], "--output", pp["pred_dir"], "--seed", "33"],
        [py, os.path.join(repo_root, "scripts", "build_prior_manifest.py"),
         "--pred_dir", pp["pred_dir"], "--transforms_train", os.path.join(bd.cache_dir_for(dataset, scene, output_root), "transforms_train.json"),
         "--calibration_json", calib, "--dataset", bd.dataset_spec(dataset)["name"],
         "--scene", scene, "--light", "single", "--height", "64"],
        [py, os.path.join(repo_root, "scripts", "fuse_prior.py"), "--pred_dir", pp["pred_dir"],
         "--out_npz", pp["npz"], "--out_report", pp["report"], "--height", "256", "--low_height", "64"],
    ]
    env = os.environ.copy()
    irgs_root = env.get("IRGS_ROOT") or os.path.join(repo_root, "submodules", "IRGS")
    env["IRGS_ROOT"] = irgs_root
    env["PYTHONPATH"] = irgs_root + os.pathsep + repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for cmd in cmds:
        print("[prior] $", " ".join(shlex.quote(c) for c in cmd), flush=True)
        r = subprocess.run(cmd, cwd=repo_root, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"prior command failed (rc={r.returncode}): " + " ".join(cmd))
    if not os.path.exists(pp["npz"]):
        raise RuntimeError("prior fusion did not produce " + pp["npz"])
    info["commands"] = [" ".join(shlex.quote(c) for c in cmd) for cmd in cmds]
    info["prior_inputs"] = pim
    return info

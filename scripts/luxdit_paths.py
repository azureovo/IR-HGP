#!/usr/bin/env python3
"""Resolve external LuxDiT checkout, Python environment and public weights layout.

The public IR-HGP prior wrapper expects one convenient layout:

    LUXDIT_WEIGHTS/
      ├── CogVideoX-5b-I2V/
      │   ├── vae/
      │   ├── scheduler/
      │   └── model_index.json
      └── LuxDiT/
          ├── luxdit_image/
          └── hdr_merge_mlp/

If a user downloaded nvidia/LuxDiT directly to a flat directory
(`checkpoints/luxdit_image`, `checkpoints/hdr_merge_mlp`) we also accept that
flat layout (CogVideoX can be a sibling directory) and print a hint recommending
`bash scripts/download_prior_weights.sh` for the canonical layout.
"""
import os


class LuxDiTPathError(RuntimeError):
    pass


def repo_root_from_script():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _first_dir(candidates):
    for c in candidates:
        if c and os.path.isdir(c):
            return os.path.abspath(c)
    return None


def resolve_luxdit_repo(explicit=None, env=None, repo_root=None):
    env = env or os.environ
    repo_root = repo_root or repo_root_from_script()
    cands = [explicit, env.get("LUXDIT_REPO"), os.path.join(repo_root, "third_party", "LuxDiT")]
    found = _first_dir(cands)
    return found or os.path.abspath(cands[-1])


def resolve_luxdit_weights(explicit=None, env=None, repo_root=None):
    env = env or os.environ
    repo_root = repo_root or repo_root_from_script()
    cands = [explicit, env.get("LUXDIT_WEIGHTS"), os.path.join(repo_root, "weights")]
    found = _first_dir(cands)
    return found or os.path.abspath(cands[-1])


def resolve_luxdit_python(explicit=None, env=None, repo_root=None):
    env = env or os.environ
    repo_root = repo_root or repo_root_from_script()
    explicit_path = explicit or env.get("LUXDIT_PYTHON")
    cands = []
    if explicit_path:
        cands.append(explicit_path)
    cands += [
        os.path.join(repo_root, ".luxdit_env", "bin", "python"),
        os.path.join(repo_root, "environments", "luxdit", "bin", "python"),
        os.path.expanduser("~/miniconda3/envs/luxdit/bin/python"),
        os.path.expanduser("~/anaconda3/envs/luxdit/bin/python"),
        os.path.expanduser("~/.conda/envs/luxdit/bin/python"),
    ]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return os.path.abspath(c)
    if explicit_path:
        raise LuxDiTPathError("LUXDIT_PYTHON/--python does not exist or is not executable: " + explicit_path)
    return None


def resolve_luxdit_layout(weights_dir):
    """Return detected directories + missing required files for the canonical or flat layout."""
    weights_dir = os.path.abspath(weights_dir) if weights_dir else ""
    base = weights_dir
    lux_root = os.path.join(weights_dir, "LuxDiT")
    image_candidates = [
        os.path.join(lux_root, "luxdit_image"),
        os.path.join(weights_dir, "luxdit_image"),
        os.path.join(weights_dir, "checkpoints", "luxdit_image"),
    ]
    merge_candidates = [
        os.path.join(lux_root, "hdr_merge_mlp"),
        os.path.join(weights_dir, "hdr_merge_mlp"),
        os.path.join(weights_dir, "checkpoints", "hdr_merge_mlp"),
    ]
    cog_candidates = [
        os.path.join(weights_dir, "CogVideoX-5b-I2V"),
        os.path.join(base, "CogVideoX-5b-I2V"),
        os.path.join(weights_dir, "checkpoints", "CogVideoX-5b-I2V"),
        os.path.join(weights_dir, "..", "CogVideoX-5b-I2V"),
    ]
    image_dir = _first_dir(image_candidates)
    merge_dir = _first_dir(merge_candidates)
    cog_dir = _first_dir(cog_candidates)
    layout = "nested" if image_dir and os.path.abspath(image_dir).startswith(os.path.abspath(lux_root) + os.sep) else ("flat" if image_dir else "missing")
    required = []
    if image_dir:
        for f in ("config.json", "diffusion_pytorch_model.safetensors"):
            if not os.path.isfile(os.path.join(image_dir, f)):
                required.append(os.path.join(image_dir, f))
    else:
        required.append(os.path.join(weights_dir, "LuxDiT", "luxdit_image", "diffusion_pytorch_model.safetensors"))
    if merge_dir:
        for f in ("config.json", "diffusion_pytorch_model.safetensors"):
            if not os.path.isfile(os.path.join(merge_dir, f)):
                required.append(os.path.join(merge_dir, f))
    else:
        required.append(os.path.join(weights_dir, "LuxDiT", "hdr_merge_mlp", "diffusion_pytorch_model.safetensors"))
    if cog_dir:
        for f in ("vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                  "scheduler/scheduler_config.json", "model_index.json"):
            if not os.path.isfile(os.path.join(cog_dir, f)):
                required.append(os.path.join(cog_dir, f))
    else:
        required.append(os.path.join(weights_dir, "CogVideoX-5b-I2V", "vae", "diffusion_pytorch_model.safetensors"))
    return {
        "weights_dir": os.path.abspath(weights_dir) if weights_dir else weights_dir,
        "layout": layout,
        "image_dir": image_dir,
        "merge_dir": merge_dir,
        "cogvideo_dir": cog_dir,
        "missing": required,
    }


def resolve_all(repo=None, weights=None, python=None, env=None, repo_root=None, require=True, require_python=True):
    env = env or os.environ
    repo_root = repo_root or repo_root_from_script()
    repo_dir = resolve_luxdit_repo(repo, env, repo_root)
    weights_dir = resolve_luxdit_weights(weights, env, repo_root)
    py = resolve_luxdit_python(python, env, repo_root)
    layout = resolve_luxdit_layout(weights_dir)
    errors = []
    for f in ("inference_luxdit.py", "hdr_merger.py", os.path.join("configs", "luxdit_base.yaml")):
        p = os.path.join(repo_dir, f)
        if not os.path.isfile(p):
            errors.append("missing LuxDiT file: " + p)
    errors += ["missing weight file: " + p for p in layout["missing"]]
    if require_python and not py:
        errors.append("LuxDiT Python interpreter not found (set LUXDIT_PYTHON, or run `bash scripts/install_luxdit.sh`)")
    if require and errors:
        hint = ("Expected weights layout:\n"
                "  <LUXDIT_WEIGHTS>/LuxDiT/luxdit_image/{config.json,diffusion_pytorch_model.safetensors}\n"
                "  <LUXDIT_WEIGHTS>/LuxDiT/hdr_merge_mlp/{config.json,diffusion_pytorch_model.safetensors}\n"
                "  <LUXDIT_WEIGHTS>/CogVideoX-5b-I2V/{vae,scheduler,model_index.json}\n"
                "Run `bash scripts/download_prior_weights.sh --weights-dir <LUXDIT_WEIGHTS>` to obtain the public weights, "
                "and `bash scripts/install_luxdit.sh` for the LuxDiT repo/Python environment.")
        raise LuxDiTPathError("LuxDiT setup incomplete:\n  - " + "\n  - ".join(errors) + "\n" + hint)
    if layout["layout"] == "flat":
        print("[luxdit] note: detected flat weight layout; canonical layout is <weights>/LuxDiT/luxdit_image, "
              "<weights>/LuxDiT/hdr_merge_mlp, <weights>/CogVideoX-5b-I2V (download_prior_weights.sh creates it).", flush=True)
    return {"repo": repo_dir, "weights": weights_dir, "python": py, "layout": layout, "errors": errors}

"""Pure-Python helpers for stage-2 checkpoint paths and resume iteration arithmetic.

Kept dependency-free so the path/arithmetic logic can be unit-tested on CPU without torch.
The optional metadata reader imports torch lazily only when a legacy root state needs its
stored iteration verified.
"""
import os
import re

_ITER_RE = re.compile(r"^iteration_(\d+)$")


def iter_at_step(step_local, step0, step_offset):
    """Map a loop-local step to the global training iteration.

    Fresh runs have step0=step_offset=0 -> it == step_local.
    Resumed runs have step0 = checkpoint iteration and step_offset = checkpoint step:
    the first resumed iteration is step0+1, and later iterations advance one-by-one
    (instead of adding step0+step_local, which double-counts the checkpoint index).
    """
    return int(step0) + (int(step_local) - int(step_offset))


def final_training_state_path(model_dir, iteration):
    """Actual public trainer save location for the final/any checkpoint state."""
    return os.path.join(model_dir, "point_cloud", f"iteration_{int(iteration)}", "training_state.pt")


def read_state_iteration(path):
    """Read the stored global iteration from a training_state.pt.

    Returns None when the file cannot be read, torch is unavailable, or the state has
    no integer ``iteration`` field. Uses CPU loading so it is safe before allocating a GPU.
    """
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(ck, dict):
        return None
    val = ck.get("iteration")
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def find_latest_training_state(model_dir, max_iteration=None):
    """Find the highest-iteration point_cloud/iteration_*/training_state.pt.

    With ``max_iteration`` set, checkpoints above that limit are never eligible. Falls
    back to the legacy root <model_dir>/training_state.pt only when no eligible
    iteration-scoped state exists; with a limit, the legacy state's stored ``iteration``
    is verified before it is returned. Returns None if nothing eligible is found.
    """
    limit = None if max_iteration is None else int(max_iteration)
    candidates = []
    pc_root = os.path.join(model_dir, "point_cloud")
    if os.path.isdir(pc_root):
        for name in os.listdir(pc_root):
            m = _ITER_RE.match(name)
            if not m:
                continue
            it = int(m.group(1))
            state = os.path.join(pc_root, name, "training_state.pt")
            if os.path.isfile(state):
                candidates.append((it, state))
    if limit is not None:
        candidates = [c for c in candidates if c[0] <= limit]
    if candidates:
        return max(candidates, key=lambda c: c[0])[1]
    legacy = os.path.join(model_dir, "training_state.pt")
    if os.path.isfile(legacy):
        if limit is None:
            return legacy
        legacy_iter = read_state_iteration(legacy)
        if legacy_iter is not None and legacy_iter <= limit:
            return legacy
    return None

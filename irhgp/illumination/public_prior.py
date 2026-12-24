"""Offline HDR prior adapter. Linear RGB [H,2H,3], longitude zero +Z, east +X, north +Y.
The caller supplies an explicitly calibrated map-to-world basis for each raw panorama.
All functions expect torch tensors. No dependency on private training code or models.

This file starts from the provided starter kit `public_prior.py` (functions unchanged:
directions/sample/to_world/energy/fuse/prior_loss/parc) and appends the IRGS EnvLight
integration helpers (init_env_from_prior / query_env_world / prior_weight_schedule /
load_prior_npz).  See docs/method_mapping.md for evidence levels.
"""
import json
import math

import torch
from torch.nn import functional as F


def directions(h, device=None):
    y = (0.5 - (torch.arange(h, device=device) + 0.5) / h) * math.pi
    x = ((torch.arange(2 * h, device=device) + 0.5) / (2 * h) - 0.5) * (2 * math.pi)
    lat, lon = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()), -1)


def _check(x):
    if x.ndim != 3 or x.shape[1:] != (2 * x.shape[0], 3) or x.shape[0] < 2:
        raise ValueError("expected a full H x 2H x 3 panorama")
    if not torch.isfinite(x).all() or (x < 0).any() or x.max() <= 0:
        raise ValueError("invalid or black linear radiance")


def sample(pano, rays):
    """Look up a canonical latlong panorama, wrapping the horizontal seam.
    rays: arbitrary batch of nonzero vectors [...,3] pointing *toward* the source.
    """
    if rays.shape[-1] != 3:
        raise ValueError("expected directions [...,3]")
    if isinstance(pano, torch.Tensor) and not pano.is_floating_point():
        pano = pano.float()
    d = F.normalize(rays.float(), dim=-1)
    u = torch.atan2(d[..., 0], d[..., 2]) / (2 * math.pi) + 0.5
    v = 0.5 - torch.asin(d[..., 1].clamp(-1, 1)) / math.pi
    width = pano.shape[1]
    u = (u * width + 1) / (width + 2)
    grid = torch.stack((2 * u - 1, 2 * v - 1), -1).reshape(1, 1, -1, 2)
    wrapped = torch.cat((pano[:, -1:], pano, pano[:, :1]), 1).float()
    data = F.grid_sample(wrapped.permute(2, 0, 1)[None], grid,
                         padding_mode="border", align_corners=False)
    return data[0, :, 0].T.reshape(rays.shape)


def to_world(pano, basis, height=None):
    """basis columns are the world directions of local (+X,+Y,+Z).
    An orthogonal reflection is allowed for an explicitly verified handedness change.
    """
    _check(pano)
    b = torch.as_tensor(basis, device=pano.device, dtype=torch.float32)
    if b.shape != (3, 3) or not torch.allclose(b.T @ b, torch.eye(3, device=b.device), atol=2e-4):
        raise ValueError("expected orthonormal 3x3 basis")
    return sample(pano, directions(height or pano.shape[0], pano.device) @ b)


def _area(x):
    h = x.shape[0]
    a = torch.sin((torch.arange(h, device=x.device) + 0.5) * (math.pi / h))
    return a[:, None, None].expand(h, 2 * h, 1)


def energy(x):
    lum = (x * x.new_tensor([0.2126, 0.7152, 0.0722])).sum(-1, keepdim=True)
    w = _area(x)
    return (lum * w).sum() / w.sum()


def _pool(x, h):
    if h > x.shape[0] or h < 1:
        raise ValueError("low-resolution height must fit input")

    def reduce(a):
        return F.adaptive_avg_pool2d(a.permute(2, 0, 1), (h, 2 * h)).permute(1, 2, 0)
    w = _area(x)
    return reduce(x * w) / reduce(w).clamp_min(1e-9)


@torch.no_grad()
def fuse(panoramas, bases, height=256, low=16):
    """One object, one lighting setup, train views only. Returns relative radiance and confidence.
    Single-map confidence is a conservative heuristic, never evidence of agreement.
    """
    if not len(panoramas) or len(panoramas) != len(bases):
        raise ValueError("supply one basis per HDR prediction")
    logs = []
    for p, b in zip(panoramas, bases):
        x = to_world(p.float(), b, height)
        _check(x)
        e = energy(x)
        if e < 1e-9:
            raise ValueError("underexposed map")
        logs.append(torch.log1p(x / e))
    logs = torch.stack(logs)
    mid = torch.quantile(logs, 0.5, dim=0)
    dev = (logs - mid).abs().mean(-1, keepdim=True)
    weight = 1 / (1 + (dev / 0.25) ** 2)
    avg = ((logs * weight).sum(0) / weight.sum(0)).expm1()
    conf = _pool(torch.exp(-dev.mean(0) / 0.3), low)
    if len(panoramas) == 1:
        conf = torch.full_like(conf, 0.25)
    return avg / energy(avg), conf


def prior_loss(env, target, confidence):
    """Scale-invariant weak shape constraint. Keep env connected to IRGS autograd.
    target and confidence are detached. Pass positive linear radiance at the same orientation.
    """
    h = confidence.shape[0]
    if confidence.shape != (h, 2 * h, 1):
        raise ValueError("expected [h,2h,1] confidence")

    def shape(x):
        x = x.float()
        return torch.log1p(_pool(x, h) / energy(x).clamp_min(1e-8))
    a, b = shape(env), shape(target.detach())
    diff = F.smooth_l1_loss(a, b, reduction="none", beta=0.1).mean(-1, keepdim=True)
    w = _area(diff)
    return (w * confidence.detach().clamp(0, 1) * diff).sum() / w.sum()


def parc(linear, raw_beta):
    x = linear.float().clamp_min(0) * F.softplus(raw_beta.float())
    return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)


# ---------------------------------------------------------------------------
# IRGS EnvLight integration (added for this re-implementation)
# ---------------------------------------------------------------------------
def _inverse_activation(env_map, values):
    name = getattr(env_map, "activation_name", "none")
    if name == "exp":
        return torch.log(values.clamp_min(1e-6))
    if name == "sigmoid":
        v = values.clamp(1e-5, 1.0 - 1e-5)
        return torch.log(v / (1.0 - v))
    return values


@torch.no_grad()
def init_env_from_prior(env_map, target, init_value=1.5, verbose=True):
    """One-shot prior initialisation of IRGS native EnvLight (latlong base parameter).

    target: [H,2H,3] linear relative radiance in canonical world convention (npz `env`).
    Native base texel world directions are queried through `sample(target, dirs)`;
    values are rescaled to match the baseline's constant initial energy `init_value`
    and written through the inverse positive activation under no_grad, then mip/pdf
    caches are refreshed.  Call BEFORE constructing the optimizer.
    """
    if isinstance(target, torch.Tensor):
        target_t = target
    else:
        import numpy as np
        target_t = torch.from_numpy(np.asarray(target))
    base = env_map.base
    Hb, Wb = base.shape[:2]
    device = base.device
    target_t = target_t.to(device=device, dtype=torch.float32)
    from irhgp.scene.conventions import irgs_native_directions, spherical_mean_luminance
    local_dirs = irgs_native_directions(Hb, Wb, device=device)
    if getattr(env_map, "transform", None) is not None:
        world_dirs = local_dirs @ env_map.transform.to(device=device, dtype=torch.float32)
    else:
        world_dirs = local_dirs
    vals = sample(target_t, world_dirs.reshape(-1, 3)).reshape(Hb, Wb, 3).clamp_min(1e-4)
    mean_lum = spherical_mean_luminance(vals, local_dirs).clamp_min(1e-8)
    vals = vals * (float(init_value) / float(mean_lum.item()))
    base.data.copy_(_inverse_activation(env_map, vals))
    refreshed = []
    try:
        env_map.build_mips()
        refreshed.append("mips")
    except Exception as e:
        print("[prior] build_mips failed (continuing):", repr(e))
    try:
        env_map.update_pdf()
        refreshed.append("pdf")
    except Exception as e:
        print("[prior] update_pdf failed (continuing):", repr(e))
    if verbose:
        print(f"[prior] initialised EnvLight base {Hb}x{Wb}; prior_mean_lum={mean_lum.item():.4f} "
              f"-> init_value={init_value}; refreshed={refreshed}")
    return {"base_shape": [Hb, Wb], "prior_mean_lum": float(mean_lum.item()),
            "init_value": float(init_value), "refreshed": refreshed}


def query_env_world(env_map, H=128, W=None):
    """Differentiable native query of the current linear world env on canonical grid [H,2H,3]."""
    if W is None:
        W = 2 * H
    dirs = directions(H, env_map.base.device)
    env = env_map(dirs.reshape(-1, 3), mode="pure_env").reshape(H, W, 3)
    return env, dirs


def prior_weight_schedule(step, total_steps, base_weight=0.01, decay_fraction=0.6):
    t_end = max(1.0, decay_fraction * total_steps)
    return base_weight * max(0.0, 1.0 - float(step) / t_end)


def load_prior_npz(path):
    import numpy as np
    d = np.load(path, allow_pickle=False)
    if "env" in d.files:
        target = d["env"].astype(np.float32)
        conf = d["confidence"].astype(np.float32)
        meta = {}
        if "manifest" in d.files:
            meta["manifest"] = json.loads(str(d["manifest"]))
        if "meta" in d.files:
            meta["meta"] = json.loads(str(d["meta"]))
        return {"target": target, "confidence": conf, "meta": meta}
    # legacy layout produced by earlier local prototypes (kept only for backwards compatibility)
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    tgt = d["target"].astype(np.float32)
    conf = d["confidence"].astype(np.float32)
    if conf.ndim == 2:
        conf = conf[..., None]
    return {"target": tgt, "confidence": conf, "meta": meta}


# thin aliases matching the earlier internal function names
def sample_target_world(target, dirs_world):
    return sample(target, dirs_world)

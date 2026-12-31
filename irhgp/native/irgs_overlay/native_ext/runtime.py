"""Runtime helpers: world-space environment prior and HVD attachment for native IRGS."""
import os

import torch

from native_ext import public_prior as pp
from native_ext.prior import make_prior_state, prior_loss


def neutralize_prior_chroma(state, verbose=True):
    """Convert prior target/low to linear Rec.709 luminance; never supervise RGB/chroma/energy."""
    lw = torch.tensor([0.2126, 0.7152, 0.0722], device=state["target"].device, dtype=torch.float32)
    x0 = state.get("target")
    if torch.is_tensor(x0) and x0.ndim == 3 and x0.shape[-1] == 3:
        lum = (x0.clamp_min(0.0) * lw).sum(-1).clamp_min(1e-8)
        state["target_lum"] = lum.contiguous()
    for key in ("target", "low"):
        x = state.get(key)
        if torch.is_tensor(x) and x.ndim == 3 and x.shape[-1] == 3:
            lum3 = (x.clamp_min(0.0) * lw).sum(-1, keepdim=True).clamp_min(1e-8)
            state[key] = lum3.expand_as(x).contiguous()
    state["luminance_only"] = True
    if verbose:
        print("[prior-native] luminance-only prior target (Rec709); chroma/RGB/energy supervision disabled", flush=True)
    return state


def load_native_prior(npz_path, chroma_neutral=True, min_conf=0.20, verbose=True):
    """Load and validate the public illumination prior; never silently disables it."""
    if not npz_path or not os.path.exists(npz_path):
        raise FileNotFoundError(
            "public illumination prior NPZ not found: %s. Generate it with scripts/generate_prior.py / "
            "scripts/fuse_prior.py, pass --prior_npz PATH, or pass --no_prior explicitly to disable the prior." % npz_path)
    state = make_prior_state(npz_path, verbose=verbose, luminance_only=True)
    gc = float(state.get("global_conf", 0.0))
    if gc < min_conf:
        raise RuntimeError(
            "public illumination prior global_conf %.3f < %.2f; refusing to silently disable the prior. "
            "Supply a reliable prior or pass --no_prior explicitly." % (gc, min_conf))
    # Public prior is always a pure luminance-structure prior (no chroma/RGB/energy supervision).
    state = neutralize_prior_chroma(state, verbose=verbose)
    return state


def query_env_world(env_map, H=128, device="cuda"):
    """Differentiable query of the IRGS EnvLight on a canonical world latlong grid [H,2H,3]."""
    dirs = pp.directions(H, device)
    env = env_map(dirs.reshape(-1, 3), mode="pure_env").reshape(H, 2 * H, 3)
    return env, dirs


def prior_regularization(env_map, state, height=128, device="cuda",
                         lam_multi=1.0, lam_dir=0.15, lam_grad=0.1, lam_local=0.25):
    env_grid, dirs = query_env_world(env_map, H=height, device=device)
    loss, comps = prior_loss(env_grid, state, lam_multi=lam_multi, lam_dir=lam_dir,
                             lam_grad=lam_grad, lam_local=lam_local)
    return loss, comps


def attach_hvd(gaussians, cameras, pipe, model_path, opt, scene_scale=None):
    """Build/load HVD TSDF proxy and attach HybridVisibility to the native IRGS model."""
    from native_ext.hvd import HVDMeshManager
    from native_ext.hybrid import HybridVisibility
    out_dir = os.path.join(model_path, "hvd")
    os.makedirs(out_dir, exist_ok=True)
    hm = HVDMeshManager(out_dir=out_dir)
    hv = None
    if hm.load_latest():
        hv = HybridVisibility(manager=hm, enabled=True, mode="hybrid")
        print("[hvd-native] loaded existing mesh", flush=True)
    else:
        from types import SimpleNamespace
        pipe_tmp = SimpleNamespace(depth_ratio=0.0, debug=False, light_t_min=float(getattr(pipe, "light_t_min", 0.05)))
        # allow a few training cameras for fusion (old IRHGP uses up to 16)
        cams = cameras[:min(16, len(cameras))]
        info = hm.build_from_gaussians(gaussians, cams, pipe_tmp, iteration=0,
                                       voxel_res=int(getattr(opt, "hvd_voxel_res", 160)),
                                       max_views=16, alpha_thr=0.5, tag="initial")
        print("[hvd-native] build:", info, flush=True)
        if hm.load_latest():
            hv = HybridVisibility(manager=hm, enabled=True, mode="hybrid")
    gaussians._hvd_vis = hv
    gaussians._hvd_alpha = 0.0
    # Single canonical scale used identically by training, NVS eval, relighting eval and export.
    xyz = gaussians.get_xyz.detach()
    q = (torch.quantile(xyz, 0.99, dim=0) - torch.quantile(xyz, 0.01, dim=0))
    scene_scale = float(q.norm().item())
    gaussians._scene_scale = float(scene_scale)
    print("[hvd-native] effective=%s scene_scale=%.3f" %
          (hv is not None and bool(hv.has_mesh), float(scene_scale)), flush=True)
    return hv

"""Safe wrappers for the IRGS OptiX Gaussian BVH.

Bug fixed here: IRGS ``GaussianModel.build_bvh``/``update_bvh`` hand a temporary
``vertices_b[faces_b]`` tensor to the OptiX build/update call and then drop it.
OptiX builds asynchronously and may use internal streams, so the caching allocator
can recycle that vertex buffer (e.g. for rasteriser outputs) before OptiX finishes,
corrupting the BVH and causing out-of-bounds ``gs_idxs`` accesses / illegal memory
accesses during ``trace``.  We keep the triangle buffer alive and synchronise until
the build completes.
"""
import torch


def _triangle_buffers(gaussians, alpha_min=None):
    from utils.general_utils import build_scaling_rotation
    mu = gaussians.get_xyz
    opacity = gaussians.get_opacity
    scale = gaussians.get_scaling
    scale = torch.cat([scale, torch.full_like(scale, 1e-6)], dim=-1)
    L = build_scaling_rotation(scale, gaussians._rotation)
    a_min = float(gaussians.alpha_min if alpha_min is None else alpha_min)
    vb = (2 * (opacity / a_min).log()).sqrt()[:, None] * (
        gaussians.unit_icosahedron_vertices[None] @ L.transpose(-1, -2)) + mu[:, None]
    fb = (gaussians.unit_icosahedron_faces[None]
          + torch.arange(mu.shape[0], device=mu.device)[:, None, None] * 12)
    gs = torch.arange(mu.shape[0], device=mu.device)[:, None].expand(-1, fb.shape[1])
    vb = vb.reshape(-1, 3)
    fb = fb.reshape(-1, 3).contiguous()
    gs = gs.reshape(-1).int().contiguous()
    tris = vb[fb].contiguous()
    return tris, fb, gs


def build_bvh_safe(gaussians, alpha_min=None, sync=True):
    tris, fb, gs = _triangle_buffers(gaussians, alpha_min)
    gt = gaussians.gaussian_tracer
    gt.faces_b = fb
    gt.gs_idxs = gs
    gt.impl.build_bvh(tris)
    if sync:
        torch.cuda.synchronize()
    del tris
    return gt


def update_bvh_safe(gaussians, alpha_min=None, sync=True):
    tris, fb, gs = _triangle_buffers(gaussians, alpha_min)
    gt = gaussians.gaussian_tracer
    if getattr(gt, "faces_b", None) is not None:
        if gt.faces_b.shape != fb.shape or not bool((gt.faces_b == fb).all()):
            raise RuntimeError("update_bvh_safe requires unchanged face topology; rebuild instead")
    else:
        gt.faces_b = fb
    gt.gs_idxs = gs
    gt.impl.update_bvh(tris)
    if sync:
        torch.cuda.synchronize()
    del tris
    return gt

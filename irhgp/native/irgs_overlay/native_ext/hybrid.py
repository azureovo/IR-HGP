"""Hybrid Visibility Decomposition: complementary mesh BVH + Gaussian soft visibility.

V_hybrid = (c_m * V_m + c_g * V_g) / (c_m + c_g)

  * V_m in {0,1}: hard mesh occlusion from the periodically fused TSDF proxy mesh.
  * V_g = 1 - alpha: soft Gaussian-ray-traced visibility (IRGS native, handles thin/edge
    structures and surfaces missing from the TSDF proxy).
  * c_m: mesh reliability, lowered for grazing mesh hits and hits too close to the ray origin
    (self-intersection risks), moderately lower for "no hit" evidence than for a clean hit.
  * c_g: Gaussian reliability, high when alpha is near 0 (clear) or 1 (solid), low at soft
    silhouette edges (alpha ~ 0.5).

Only the global/direct illumination is multiplied by V_hybrid.  IRGS's local indirect light
(inter-reflection radiance) is kept separate and never multiplied by mesh visibility, avoiding
double occlusion / double shadows and incorrect direct-only shadowing of indirect light.
"""
import numpy as np
import torch

from .hvd import HVDMeshManager, _raytrace_visible


class HybridVisibility:
    def __init__(self, manager=None, enabled=True, mode="hybrid", mesh_weight_scale=1.0,
                 min_hit_frac=0.01, verbose=False):
        self.manager = manager
        self.enabled = bool(enabled)
        self.mode = mode  # hybrid | mesh | gaussian
        self.mesh_weight_scale = float(mesh_weight_scale)
        self.min_hit_frac = float(min_hit_frac)
        self.verbose = verbose
        self.stats = {"n": 0, "vm_mean": 0.0, "vg_mean": 0.0, "vh_mean": 0.0, "disagree": 0.0}
        self.last_stats = {"vh": float("nan"), "vm": float("nan"), "vg": float("nan")}

    @property
    def has_mesh(self):
        return self.manager is not None and getattr(self.manager, "valid", False)

    def trace_mesh(self, origins, dirs, tmin=1e-3, max_chunk=400000, miss_depth=10.0 - 1e-4):
        """Mesh visibility + hit depth + face normal. origins [B,3], dirs [B,S,3]."""
        B, S = dirs.shape[0], dirs.shape[1]
        ro = (origins[:, None, :] + dirs * float(tmin)).reshape(-1, 3).contiguous().float()
        rd = dirs.reshape(-1, 3).contiguous().float()
        v = torch.zeros(ro.shape[0], dtype=torch.bool, device=ro.device)
        depth = torch.zeros(ro.shape[0], dtype=torch.float32, device=ro.device)
        fn = torch.zeros(ro.shape[0], 3, dtype=torch.float32, device=ro.device)
        with torch.no_grad():
            for start in range(0, ro.shape[0], max_chunk):
                end = min(start + max_chunk, ro.shape[0])
                _, nrm, d = self.manager.tracer.trace(ro[start:end], rd[start:end])
                hit = (d > 1e-5) & (d < miss_depth)
                v[start:end] = ~hit
                depth[start:end] = torch.where(hit, d, torch.full_like(d, miss_depth))
                fn[start:end] = nrm
        return {"visible": v.reshape(B, S), "depth": depth.reshape(B, S),
                "normal": fn.reshape(B, S, 3)}

    def hybrid_weights(self, V_mesh, mesh_depth, mesh_normal, dirs, V_gauss, alpha_gauss,
                       scene_scale=1.0, tmin=1e-3):
        """Reliability-adaptive hybrid visibility given mesh and Gaussian evidence.

        Principles:
          * Gaussian trace is authoritative when reliable and consistent; if both agree,
            the convex blend returns V_gauss unchanged (native preservation).
          * When Gaussian visibility is uncertain (soft alpha ~0.5) and mesh geometry is
            reliable, mesh weight dominates.
          * Mesh weight is reduced for grazing hits, hits too close to the ray origin
            (near-surface self-intersection risk), and no-hit/miss evidence (possible mesh
            holes); Gaussian trace remains authoritative there.
          * Under severe disagreement, use a reliability-margin gate rather than a fixed ratio.
        Inputs are [B,S] tensors.  Only global/direct visibility is fused.
        """
        V_g = V_gauss.float().clamp(0, 1)
        if not self.enabled or self.mode == "gaussian" or not self.has_mesh:
            return V_g, V_g, V_mesh.float() if self.has_mesh else V_g
        V_m = V_mesh.float()
        if self.mode == "mesh":
            return V_m, V_g, V_m
        scale = max(float(scene_scale), 1e-3)
        dirs_n = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        nrm = mesh_normal / mesh_normal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        align = (nrm * dirs_n).sum(-1).abs().clamp(0, 1)
        # distance confidence for a mesh hit: suppress near-origin false/self hits,
        # and smoothly saturate at ~4% of scene scale.
        near_min = self.min_hit_frac * scale
        near_thr = max(near_min + 1e-3 * scale, 0.04 * scale)
        dist_conf = ((mesh_depth - near_min) / max(near_thr - near_min, 1e-8)).clamp(0, 1)
        dist_conf = dist_conf * dist_conf * (3.0 - 2.0 * dist_conf)
        # grazing-angle confidence; hits at grazing angles are less reliable.
        grazing_conf = align.clamp_min(0.05).pow(1.5)
        hit_conf = 0.92 * grazing_conf * (0.12 + 0.88 * dist_conf)
        # no-hit evidence: moderate confidence, deliberately below reliable Gaussian
        # evidence so a mesh hole cannot override a confident Gaussian occluder.
        miss_conf = torch.full_like(hit_conf, 0.35)
        V_mesh_bool = V_mesh.bool()
        c_m = torch.where(V_mesh_bool, miss_conf, hit_conf) * self.mesh_weight_scale
        c_m = c_m.clamp(0.0, 1.5)

        # Gaussian visibility confidence: high near alpha=0 or 1, low at soft edges.
        alpha = alpha_gauss.float().clamp(0, 1)
        c_g = ((alpha * 2.0 - 1.0).abs()).clamp_min(0.05)

        # Confidence-sharpened convex weights (not a fixed 50/50 blend).
        w_base = (c_m * c_m) / (c_m * c_m + c_g * c_g + 1e-8)
        agree = (1.0 - (V_g - V_m).abs()).clamp(0, 1)
        # Preserve native result when Gaussian is reliable and both agree.
        w_base = w_base * (1.0 - 0.5 * agree * c_g)

        # Severe conflict: choose by reliability margin (smooth gate), avoiding fixed average.
        conflict = (V_g - V_m).abs()
        t = ((conflict - 0.35) / 0.40).clamp(0, 1)
        severe = t * t * (3.0 - 2.0 * t)
        w_margin = torch.sigmoid(10.0 * (c_m - c_g))
        w_m = ((1.0 - severe) * w_base + severe * w_margin).clamp(0, 1)

        V = (w_m * V_m + (1.0 - w_m) * V_g).clamp(0, 1)
        return V, V_g, V_m

    def __call__(self, origins, dirs, trace_alpha, tmin=1e-3, scene_scale=1.0, track=False):
        """Return hybrid visibility [B,S] given Gaussian trace alpha [B,S]."""
        V_g = (1.0 - trace_alpha.float()).clamp(0, 1)
        if not self.has_mesh or not self.enabled or self.mode == "gaussian":
            vg = float(V_g.detach().mean().item())
            self.last_stats = {"vh": vg, "vm": float("nan"), "vg": vg}
            if track:
                self._track(V_g, V_g, V_g)
            return V_g
        m = self.trace_mesh(origins, dirs, tmin=tmin)
        V, V_g2, V_m = self.hybrid_weights(m["visible"], m["depth"], m["normal"], dirs,
                                           V_g, trace_alpha, scene_scale=scene_scale, tmin=tmin)
        vals = torch.stack([V.detach().mean(), V_m.detach().float().mean(), V_g.detach().mean()]).tolist()
        self.last_stats = {"vh": float(vals[0]), "vm": float(vals[1]), "vg": float(vals[2])}
        if track:
            self._track(V, V_m, V_g)
        return V

    def _track(self, Vh, Vm, Vg):
        with torch.no_grad():
            s = self.stats
            s["n"] += 1
            k = 0.05
            s["vh_mean"] = (1 - k) * s["vh_mean"] + k * float(Vh.mean().item())
            s["vm_mean"] = (1 - k) * s["vm_mean"] + k * float(Vm.mean().item())
            s["vg_mean"] = (1 - k) * s["vg_mean"] + k * float(Vg.mean().item())
            dis = (((Vm > 0.5).float() - Vg).abs() > 0.5).float().mean()
            s["disagree"] = (1 - k) * s["disagree"] + k * float(dis.item())

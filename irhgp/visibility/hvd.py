"""Hybrid Visibility Decomposition (HVD) support for IR-HGP public implementation.

Paper Sec. 3.2 / supplement Sec. 6:
  * 2D Gaussian surfels are kept as the differentiable geometry/material G-buffer.
  * Periodically (every 5k steps in the paper) an explicit TSDF mesh is fused from
    the current rendered depth / alpha / normal of training cameras and used as a
    coarse mesh proxy for hard visibility V(p, d) in {0, 1}.  The mesh/BVH is not
    differentiated; visibility is 1 when the ray from the shaded point toward the
    light is unobstructed.

Engineering choices (documented):
  * The mesh is built once immediately after a valid geometry checkpoint is loaded.
  * Voxel size / truncation are derived from the rendered foreground bounding box.
  * If a refresh yields an empty/invalid mesh the previous valid mesh is kept.
  * Mesh versions and metadata are saved for resumption; the BVH is rebuilt on load.
"""
import json
import os
import time

import numpy as np
import torch

from irhgp.scene.conventions import canonical_directions  # noqa: F401 (re-export convenience)


def _percentile_bbox(points, lo=1.0, hi=99.0, margin=0.08):
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape[0] == 0:
        return None
    qlo = np.percentile(pts, lo, axis=0)
    qhi = np.percentile(pts, hi, axis=0)
    ext = qhi - qlo
    ext = np.maximum(ext, 1e-4)
    center = 0.5 * (qlo + qhi)
    half = 0.5 * ext * (1.0 + 2.0 * margin)
    return center - half, center + half, float(np.linalg.norm(ext))


def render_geometry_maps(gaussians, cameras, pipe, alpha_thr=0.5, min_depth=1e-3, max_depth=None):
    """Render depth/alpha/normal/color maps for TSDF fusion (no shading, no grad)."""
    from gaussian_renderer import render_ir
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    maps = []
    with torch.no_grad():
        for cam in cameras:
            pkg = render_ir(cam, gaussians, pipe, bg, material_only=True)
            alpha = pkg["rend_alpha"][0]                       # [H,W]
            depth = pkg["surf_depth"][0]                       # z-depth (camera optical axis)
            normal = pkg["rend_normal"]                        # [3,H,W] (accum alpha weighted)
            n_valid = pkg["rend_alpha"].clamp_min(1e-6)
            normal = normal / n_valid
            normal = torch.nan_to_num(normal, nan=0.0, posinf=0.0, neginf=0.0)
            color = pkg["base_color"].clamp(0.0, 1.0)          # [3,H,W] sRGB * alpha
            color = color / n_valid
            valid = (alpha > alpha_thr) & torch.isfinite(depth) & (depth > min_depth)
            if max_depth is not None:
                valid = valid & (depth < max_depth)
            maps.append({
                "camera": cam,
                "alpha": alpha.detach().cpu().numpy().astype(np.float32),
                "depth": depth.detach().cpu().numpy().astype(np.float32),
                "normal": normal.detach().cpu().numpy().astype(np.float32),
                "color": color.detach().cpu().numpy().transpose(1, 2, 0).astype(np.float32),
                "valid": valid.detach().cpu().numpy(),
            })
    return maps


def _unproject_points(maps, cameras):
    """Unproject valid z-depth pixels using IRGS camera rays (z-depth == forward axis)."""
    pts_all = []
    for m, cam in zip(maps, cameras):
        H, W = m["depth"].shape
        rays = cam.rays_d_hw_unnormalized.detach().cpu().numpy()  # [H,W,3], z=1 in camera frame
        cc = cam.camera_center.detach().cpu().numpy()
        d = m["depth"][..., None]
        pts = cc[None, None, :] + d * rays
        pts_all.append(pts[m["valid"]])
    return np.concatenate(pts_all, axis=0) if pts_all else np.zeros((0, 3), dtype=np.float32)


def fuse_tsdf_mesh(maps, cameras, voxel_size, sdf_trunc, depth_trunc, min_triangles=50):
    """Open3D ScalableTSDFVolume fusion + mesh extraction + cleanup."""
    import open3d as o3d
    from utils.mesh_utils import to_cam_open3d

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_size),
        sdf_trunc=float(sdf_trunc),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    cam_o3d_list = to_cam_open3d(cameras)
    for m, co3d in zip(maps, cam_o3d_list):
        depth = np.ascontiguousarray(m["depth"], dtype=np.float32).copy()
        depth[~m["valid"]] = 0.0
        rgb = np.ascontiguousarray(np.clip(m["color"] * 255.0, 0, 255).astype(np.uint8))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),
            o3d.geometry.Image(depth),
            depth_trunc=float(depth_trunc),
            convert_rgb_to_intensity=False,
            depth_scale=1.0,
        )
        volume.integrate(rgbd, intrinsic=co3d.intrinsic, extrinsic=co3d.extrinsic)
    mesh = volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) < min_triangles:
        return None, {"n_vertices": len(mesh.vertices), "n_triangles": len(mesh.triangles)}
    mesh.compute_vertex_normals()
    # keep significant connected components
    import trimesh
    tm = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.triangles), process=False)
    try:
        comps = tm.split(only_watertight=False)
    except Exception:
        comps = [tm]
    if len(comps) > 1:
        areas = np.array([c.area for c in comps], dtype=np.float64)
        total = float(areas.sum())
        keep = []
        order = np.argsort(-areas)
        for k, idx in enumerate(order):
            if areas[idx] >= 0.01 * total or k < 3 and areas[idx] >= 0.002 * total:
                keep.append(idx)
        if keep:
            tm = trimesh.util.concatenate([comps[i] for i in keep])
        else:
            tm = comps[order[0]]
    tm.remove_unreferenced_vertices()
    return tm, {"n_vertices": int(len(tm.vertices)), "n_triangles": int(len(tm.faces)), "area": float(tm.area)}


def _raytrace_visible(tracer, origins, dirs, tmin=1e-3, max_chunk=400000, miss_depth=10.0 - 1e-4):
    """Return bool visibility [B,S] for rays origins[B,3] + dirs[B,S,3]."""
    B, S = dirs.shape[0], dirs.shape[1]
    ro = (origins[:, None, :] + dirs * float(tmin)).reshape(-1, 3).contiguous().float()
    rd = dirs.reshape(-1, 3).contiguous().float()
    vis = torch.zeros(ro.shape[0], dtype=torch.bool, device=ro.device)
    with torch.no_grad():
        for start in range(0, ro.shape[0], max_chunk):
            end = min(start + max_chunk, ro.shape[0])
            _, _, depth = tracer.trace(ro[start:end], rd[start:end])
            # ray_tracing returns depth == 10.0 for misses (verified empirically)
            hit = (depth > 1e-5) & (depth < miss_depth)
            vis[start:end] = ~hit
    return vis.reshape(B, S)


class HVDMeshManager:
    """Owns the current coarse TSDF mesh + triangle BVH and its versioned files."""

    def __init__(self, out_dir=None, verbose=True):
        self.out_dir = out_dir
        self.verbose = verbose
        self.version = 0
        self.mesh = None            # trimesh.Trimesh or None
        self.vertices = None
        self.faces = None
        self.tracer = None
        self.meta = {}
        self.history = []

    # -- persistence -------------------------------------------------------
    def _latest_json(self):
        return os.path.join(self.out_dir, "hvd_latest.json")

    def load_latest(self):
        if self.out_dir is None:
            return False
        p = self._latest_json()
        if not os.path.exists(p):
            return False
        try:
            with open(p) as f:
                info = json.load(f)
            mp = info.get("mesh_path")
            if mp and not os.path.isabs(mp):
                mp = os.path.join(self.out_dir, mp)
            if not mp or not os.path.exists(mp):
                return False
            import trimesh
            tm = trimesh.load(mp, process=False)
            if len(tm.faces) < 9:
                return False
            self.mesh = tm
            self.vertices = np.asarray(tm.vertices, dtype=np.float32)
            self.faces = np.asarray(tm.faces, dtype=np.int32)
            self.version = int(info.get("version", 1))
            self.meta = info.get("meta", {})
            self.history.append(info)
            # BVH is rebuilt on load (not serialised)
            from raytracing.raytracer import RayTracer
            self.tracer = RayTracer(self.vertices, self.faces)
            if self.verbose:
                print(f"[hvd] loaded mesh v{self.version} ({len(self.faces)} tris) from {mp}")
            return True
        except Exception as e:
            if self.verbose:
                print(f"[hvd] load_latest failed: {repr(e)}")
            return False

    # -- build -------------------------------------------------------------
    def build_from_gaussians(self, gaussians, cameras, pipe, iteration, voxel_res=160,
                             voxel_size=None, sdf_trunc=None, depth_trunc=None,
                             max_views=24, alpha_thr=0.5, min_depth=1e-3, tag="init"):
        t0 = time.time()
        info = {"iteration": int(iteration), "tag": tag, "status": "failed_no_mesh"}
        if not cameras:
            return info
        # evenly spaced subset including first/last
        if len(cameras) > max_views:
            idx = np.linspace(0, len(cameras) - 1, max_views).round().astype(int)
            cams = [cameras[i] for i in idx]
        else:
            cams = list(cameras)
        maps_all = render_geometry_maps(gaussians, cams, pipe, alpha_thr=alpha_thr, min_depth=min_depth)
        pts = _unproject_points(maps_all, cams)
        if pts.shape[0] < 1000:
            info.update({"status": "failed_empty_maps", "n_points": int(pts.shape[0])})
            self.history.append(info)
            return info
        bbox = _percentile_bbox(pts, margin=0.08)
        if bbox is None:
            info["status"] = "failed_empty_bbox"
            return info
        lo, hi, diag = bbox
        if voxel_size is None:
            voxel_size = float(diag / float(voxel_res))
        if sdf_trunc is None:
            sdf_trunc = float(4.0 * voxel_size)
        if depth_trunc is None:
            depth_trunc = float(np.percentile(pts[:, :], 99.5) if False else max(2.0 * diag, 1e-2))
            # simpler, robust: cap at 1.6 x 99th percentile camera distance
            dists = []
            for m, cam in zip(maps_all, cams):
                d = m["depth"][m["valid"]]
                if d.size:
                    dists.append(float(np.percentile(d, 99.5)))
            if dists:
                depth_trunc = float(max(dists) * 1.25)
        info.update({"voxel_size": voxel_size, "sdf_trunc": sdf_trunc, "depth_trunc": depth_trunc,
                     "bbox_lo": lo.tolist(), "bbox_hi": hi.tolist(), "diag": diag, "n_views": len(cams)})
        try:
            tm, stats = fuse_tsdf_mesh(maps_all, cams, voxel_size, sdf_trunc, depth_trunc)
        except Exception as e:
            info.update({"status": "failed_exception", "error": repr(e)})
            self.history.append(info)
            if self.verbose:
                print("[hvd] fusion failed:", repr(e))
            return info
        info.update(stats)
        if tm is None or len(tm.faces) < 50:
            info["status"] = "failed_empty_mesh"
            self.history.append(info)
            if self.verbose:
                print(f"[hvd] refresh at iter {iteration}: empty mesh, keeping previous={self.tracer is not None}")
            return info
        # validate bbox plausibility (mesh centred within 3x diag of rendered points)
        mc = tm.bounds.mean(axis=0)
        if np.linalg.norm(mc - 0.5 * (lo + hi)) > 2.0 * max(diag, 1e-3):
            info["status"] = "failed_bbox_outlier"
            self.history.append(info)
            return info
        try:
            from raytracing.raytracer import RayTracer
            vertices = np.asarray(tm.vertices, dtype=np.float32)
            faces = np.asarray(tm.faces, dtype=np.int32)
            tracer = RayTracer(vertices, faces)
        except Exception as e:
            info.update({"status": "failed_bvh", "error": repr(e)})
            self.history.append(info)
            return info
        self.version += 1
        self.mesh = tm
        self.vertices = vertices
        self.faces = faces
        self.tracer = tracer
        self.meta = info
        info["status"] = "ok"
        info["version"] = self.version
        info["seconds"] = float(time.time() - t0)
        if self.out_dir is not None:
            os.makedirs(self.out_dir, exist_ok=True)
            mp = os.path.join(self.out_dir, f"hvd_mesh_v{self.version:04d}.ply")
            tm.export(mp)
            rel = os.path.basename(mp)
            info["mesh_path"] = rel
            with open(os.path.join(self.out_dir, f"hvd_mesh_v{self.version:04d}.json"), "w") as f:
                json.dump(info, f, indent=1)
            with open(self._latest_json(), "w") as f:
                json.dump({"version": self.version, "mesh_path": rel, "meta": info}, f, indent=1)
        self.history.append(info)
        if self.verbose:
            print(f"[hvd] built mesh v{self.version} at iter {iteration}: {info['n_vertices']} verts, "
                  f"{info['n_triangles']} tris, voxel={voxel_size:.4g}, trunc={sdf_trunc:.4g}, {info['seconds']:.1f}s")
        return info

    # -- query -------------------------------------------------------------
    @property
    def valid(self):
        return self.tracer is not None and self.vertices is not None

    def visibility(self, origins, dirs, tmin=1e-3):
        """Hard visibility [B,S] (True=visible). origins [B,3], dirs [B,S,3]."""
        if not self.valid:
            raise RuntimeError("HVD mesh/BVH is not available")
        return _raytrace_visible(self.tracer, origins, dirs, tmin=tmin)

    def stats(self):
        return {"valid": bool(self.valid), "version": self.version,
                "n_vertices": int(0 if self.vertices is None else len(self.vertices)),
                "n_triangles": int(0 if self.faces is None else len(self.faces))}

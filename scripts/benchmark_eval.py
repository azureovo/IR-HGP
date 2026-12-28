#!/usr/bin/env python3
"""Official IRGS benchmark evaluation for IR-HGP (Synthetic4Relight / TensoIR / ReCap).

Implements the official evaluation protocols (not only NVS):
  * Synthetic4Relight: NVS, albedo (official scale alignment), roughness MSE, relighting env6/env12.
  * TensoIR: NVS, albedo (official scale alignment), normal MAE, relighting on 5 env maps.
  * ReCap: delegates to the existing evaluate.py for the preserved ReCap workflow.

Metrics use the official IRGS utility definitions (PSNR/SSIM/LPIPS VGG, masked albedo/roughness/normal
and albedo-scale JSON keys 0/1/2/3). The model loader is IR-HGP's own; IRGS checkpoint/model classes are
never used to load an IR-HGP checkpoint. eval.sh never invokes training.
"""
import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import benchmark_data as bd


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Official IRGS-protocol evaluation for IR-HGP checkpoints (never trains).",
        epilog="Examples:\n"
               "  bash eval.sh --dataset tensoir --scene lego\n"
               "  bash eval.sh --dataset syn4relight --scene all\n"
               "  bash eval.sh --dataset tensoir --scene lego --iteration 20000\n"
               "  bash eval.sh --dataset tensoir --scene all --dry_run",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["auto", "native", "legacy"], default="auto",
                    help="backend selection: auto (default: native when a native Synthetic4Relight model is present, legacy when a legacy model is auto-detected; TensoIR/ReCap use legacy), native, legacy")
    ap.add_argument("--dataset", required=True, help="tensoir | syn4relight | recap")
    ap.add_argument("--scene", default="all", help="scene name or all")
    ap.add_argument("--data_root", default=None, help="official dataset root")
    ap.add_argument("--output_root", default=None, help="output root used by train.sh (default <repo>/outputs/benchmark_update)")
    ap.add_argument("--env_root", default=None, help="environment-map root (Syn4Relight: assets/env_map; TensoIR: high_res_envmaps_2k)")
    ap.add_argument("--iteration", type=int, default=None, help="checkpoint iteration (default 20000 Syn4/TensoIR, 10000 ReCap)")
    ap.add_argument("--num_samples", type=int, default=512, help="IR-HGP MIS incident samples per shaded pixel (default 512)")
    ap.add_argument("--albedo_rescale", type=int, choices=[0, 1, 2, 3], default=None,
                    help="0 no scale, 1 single-channel median, 2 per-channel median, 3 per-channel mean; default official per scene")
    ap.add_argument("--tasks", nargs="+", default=["nvs", "material", "relighting"], choices=["nvs", "material", "relighting"])
    ap.add_argument("--max_views", type=int, default=0, help="0 = all official test views; >0 only for smoke tests")
    ap.add_argument("--chunk_pixels", type=int, default=1024, help="renderer pixel chunk size for 512-sample evaluation")
    ap.add_argument("--no_lpips", action="store_true", help="skip LPIPS")
    ap.add_argument("--save_images", type=int, default=0, help="save N comparison PNGs (0 default)")
    ap.add_argument("--output_dir", default=None, help="override evaluation output directory for a single scene")
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value for child/eval job")
    ap.add_argument("--dry_run", action="store_true", help="print plan/commands only; no CUDA, no evaluation")
    return ap.parse_args(argv)


def _child_env(a, repo_root):
    env = os.environ.copy()
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    elif not env.get("CUDA_VISIBLE_DEVICES"):
        print("[eval] note: CUDA_VISIBLE_DEVICES is unset; PyTorch will use the default visible device. "
              "On multi-GPU hosts export CUDA_VISIBLE_DEVICES to the desired GPU id/UUID.", file=sys.stderr, flush=True)
    irgs_root = env.get("IRGS_ROOT") or os.path.join(repo_root, "submodules", "IRGS")
    env["IRGS_ROOT"] = irgs_root
    env["PYTHONPATH"] = irgs_root + os.pathsep + repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env, irgs_root


def recap_source_dir(scene, data_root, repo_root):
    candidates = []
    if data_root:
        p = os.path.abspath(data_root)
        candidates += [os.path.join(p, f"{scene}_relight", "fireplace"),
                       os.path.join(p, "AboutData", f"{scene}_relight", "fireplace")]
    candidates += [os.path.join(repo_root, "data", "AboutData", f"{scene}_relight", "fireplace"),
                   os.path.join(repo_root, "data_splits", f"{scene}_relight", "fireplace")]
    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "transforms_train.json")):
            return os.path.abspath(c)
    return candidates[0] if candidates else os.path.join(repo_root, "data_splits", f"{scene}_relight", "fireplace")


def _model_dir(dataset, scene, output_root):
    spec = bd.dataset_spec(dataset)
    if dataset == "recap":
        return os.path.join(os.path.abspath(output_root), "recap", scene, "irhgp_10k")
    return os.path.join(os.path.abspath(output_root), dataset, scene, spec["stage2_dir"])


def _view_indices(n, max_views):
    if max_views and max_views > 0 and max_views < n:
        import numpy as np
        return sorted(set(np.linspace(0, n - 1, max_views).round().astype(int).tolist()))
    return list(range(n))


def _write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# --------------------------- IRGS math/metric helpers (imported lazily) ---------------------------
def _load_irgs_modules():
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    return psnr, ssim


def _make_lpips(no_lpips):
    if no_lpips:
        return None
    from lpipsPyTorch.modules.lpips import LPIPS
    fn = LPIPS("vgg", "0.1").cuda().eval()
    for p in fn.parameters():
        p.requires_grad_(False)
    return fn


def _metrics_image(img, gt, lpips_fn):
    import torch
    psnr, ssim = _load_irgs_modules()
    with torch.no_grad():
        r = img.clamp(0, 1)
        g = gt.clamp(0, 1)
        out = {"psnr": float(psnr(r, g).mean().item()), "ssim": float(ssim(r, g).mean().item())}
        if lpips_fn is not None:
            out["lpips"] = float(lpips_fn(r, g).mean().item())
        else:
            out["lpips"] = float("nan")
    return out


def _scales_from_ratios(r):
    """Official albedo-scale dictionary from per-pixel gt/pred ratios [N,3]."""
    return {
        "0": [1.0, 1.0, 1.0],
        "1": [float(r[..., 0].median().item())] * 3,
        "2": [float(x) for x in r.median(dim=0).values.tolist()],
        "3": [float(x) for x in r.mean(dim=0).tolist()],
    }


def _normal_mae_deg(gt_normal, normal):
    """Official IRGS normal MAE: mean angle between unit normals in degrees."""
    return float(((gt_normal * normal).sum(0).clamp(-1, 1).arccos().mean() * 180.0 / math.pi).item())


def _roughness_mse_masked(rough, gt_rough, mask):
    """Official Syn4 roughness MSE after applying the foreground mask to both tensors."""
    return float((((rough * mask) - (gt_rough * mask)) ** 2).mean().item())


def _load_official_test_cameras(dataset, scene_dir):
    from types import SimpleNamespace
    from scene.dataset_readers import readCamerasFromTransforms3, readCamerasFromTransforms
    from utils.camera_utils import cameraList_from_camInfos
    ns = SimpleNamespace(resolution=-1, data_device="cuda", white_background=False)
    if dataset == "syn4relight":
        infos = readCamerasFromTransforms3(scene_dir, "transforms_test.json", False, "_rgba.png")
    else:
        infos = readCamerasFromTransforms(scene_dir, "transforms_test.json", False, ".png")
    cams = cameraList_from_camInfos(infos, 1.0, ns)
    return cams


def _load_irhgp_model(model_dir, iteration):
    import torch
    from scene.gaussian_model import GaussianModel
    from irhgp.visibility.hvd import HVDMeshManager
    from irhgp.visibility.hybrid import HybridVisibility
    from irhgp.visibility.bvh import build_bvh_safe
    ply = os.path.join(model_dir, "point_cloud", f"iteration_{iteration}", "point_cloud.ply")
    if not os.path.exists(ply):
        raise FileNotFoundError(
            f"model checkpoint not found: {ply}. eval.sh does not train; run train.sh first.")
    g = GaussianModel(3)
    g.load_ply(ply)
    nr_p = os.path.join(os.path.dirname(ply), "normal_res.pt")
    if os.path.exists(nr_p):
        nr = torch.load(nr_p, map_location="cuda", weights_only=False)
        g._normal_res = torch.nn.Parameter(torch.as_tensor(nr["normal_res"], device="cuda", dtype=torch.float32), requires_grad=False)
        g._normal_res_max = float(nr.get("normal_res_max", 0.035))
        g._normal_res_mode = str(nr.get("normal_res_mode", "tanh"))
    me_p = os.path.join(os.path.dirname(ply), "materials_extra.pt")
    if os.path.exists(me_p):
        me = torch.load(me_p, map_location="cuda", weights_only=False)
        if me.get("coat_weight") is not None:
            g._coat_weight = torch.nn.Parameter(torch.as_tensor(me["coat_weight"], device="cuda", dtype=torch.float32), requires_grad=False)
            g._coat_rough = torch.nn.Parameter(torch.as_tensor(me["coat_rough"], device="cuda", dtype=torch.float32), requires_grad=False)
    if g.env_map is None:
        raise RuntimeError("env map not loaded from point_cloud1.map")
    try:
        g.env_map.update_pdf()
        g.env_map._pdf_dirty = False
        g.env_map.build_mips()
    except Exception as e:
        print("[eval] env cache refresh note:", repr(e))
    build_bvh_safe(g)
    hv = None
    hvd = HVDMeshManager(out_dir=os.path.join(model_dir, "hvd"))
    if hvd.load_latest():
        hv = HybridVisibility(manager=hvd, enabled=True, mode="hybrid")
    xyz = g.get_xyz.detach()
    scene_scale = float((torch.quantile(xyz, 0.99, dim=0) - torch.quantile(xyz, 0.01, dim=0)).norm().item())
    return g, hv, scene_scale


def _make_render_cfg(num_samples, chunk_pixels, hv, scene_scale):
    from types import SimpleNamespace
    return SimpleNamespace(
        num_samples=int(num_samples), sampling_fractions=[0.3, 0.4, 0.3], train_pixels=0,
        chunk_pixels=int(chunk_pixels), patch_samples=32, patch_size=64, stratified=False,
        hybrid_vis=hv, scene_scale=float(scene_scale), track_vis=False, indirect_mode="irgs",
        sh_indirect=None, physical_indirect_blend=0.0, return_ind_components=False,
        hybrid_blend=1.0, material_gate_sampling=False, active_sampling_fractions=None,
        highlight_sampling=False)


def _make_pipe(light_t_min=0.05):
    from types import SimpleNamespace
    return SimpleNamespace(depth_ratio=0.0, debug=False, diffuse_sample_num=0, light_sample_num=0,
                           specular_sample_num=0, light_t_min=float(light_t_min), wo_indirect=False,
                           wo_indirect_relight=False, detach_indirect=False)


def _rasterize_material(cam, g, pipe, bg):
    from irhgp.gaussian_renderer.renderer import rasterize
    gb = rasterize(cam, g, pipe, bg)
    base_lin = gb["base_color_map"] * gb["render_alpha"]
    rough = gb["roughness_map"] * gb["render_alpha"]
    return {"base_linear": base_lin, "roughness": rough, "rend_normal": gb["render_normal"],
            "alpha": gb["render_alpha"], "rough_map": gb["roughness_map"]}


def _render_relight_scaled(cam, g, pipe, bg, cfg, env_override, base_color_scale):
    """Replicate render_scene(non-training, relight) with an IRGS-style base_color_scale."""
    import torch
    import torch.nn.functional as F
    from irhgp.gaussian_renderer.renderer import rasterize, shade_pixels
    from irhgp.materials.brdf import linear_to_srgb
    gb = rasterize(cam, g, pipe, bg)
    H, W = int(cam.image_height), int(cam.image_width)
    alpha = gb["render_alpha"][0]
    fg = alpha > 0
    valid_geo = torch.isfinite(gb["points"]).all(-1) & (gb["normal_map"].norm(dim=-1) > 1e-3)
    mask = fg & valid_geo
    base_map = gb["base_color_map"].permute(1, 2, 0)
    if base_color_scale is not None:
        base_map = base_map * base_color_scale[None, None, :]
    rough_map = gb["roughness_map"][0]
    metal_map = gb["metallic_map"][0]
    coat_w_map = gb["coat_weight_map"][0]
    coat_r_map = gb["coat_rough_map"][0]
    normals = gb["normal_map"]
    points = gb["points"]
    rd = cam.rays_d_hw_unnormalized
    w_o = -(F.normalize(rd, dim=-1))
    B = int(mask.sum().item())
    if B > 0:
        nm_sel = normals[mask]
        bad = nm_sel.norm(dim=-1) <= 1e-4
        if bad.any():
            nm_sel = nm_sel.clone()
            nm_sel[bad] = torch.tensor([0.0, 0.0, 1.0], device=nm_sel.device, dtype=nm_sel.dtype)
        res = shade_pixels(base_map[mask], rough_map[mask], metal_map[mask], nm_sel,
                           points[mask], w_o[mask], g, pipe, cfg, env_override,
                           relight=True, training=False, camera_center=cam.camera_center,
                           track_vis=False, chunk_pixels=getattr(cfg, "chunk_pixels", 1024),
                           coat_w=coat_w_map[mask], coat_r=coat_r_map[mask])
    else:
        z = torch.zeros(0, 3, device=alpha.device)
        res = {"diffuse": z, "specular": z}
    def fill(vals, C):
        m = torch.zeros((H, W, C), dtype=vals.dtype, device=vals.device)
        if vals.shape[0] > 0:
            m[mask] = vals
        return m.permute(2, 0, 1)
    diff_map = fill(res["diffuse"], 3)
    spec_map = fill(res["specular"], 3)
    total = diff_map + spec_map
    srgb_lin = linear_to_srgb(total.clamp_min(0)).clamp(0, 1)
    return srgb_lin * gb["render_alpha"] + bg[:, None, None] * (1 - gb["render_alpha"])


def _make_env_override(path):
    import torch
    from scene.light import EnvLight
    env = EnvLight(path=path, device="cuda", max_res=1024, activation="none").cuda()
    env.build_mips()
    env.update_pdf()
    env._pdf_dirty = False
    T = torch.tensor([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]], dtype=torch.float32, device="cuda")
    env.set_transform(T)
    return env


def _compute_albedo_scales(dataset, scene_dir, frames, cams, g, pipe, bg, indices, lpips_fn=None):
    import torch
    from utils.graphics_utils import srgb_to_rgb
    from scene.dataset_readers import load_img_rgb
    ratios = []
    with torch.no_grad():
        for idx in indices:
            cam = cams[idx]
            fr = frames[idx]
            m = _rasterize_material(cam, g, pipe, bg)
            base_lin = m["base_linear"]  # [3,H,W]
            if dataset == "syn4relight":
                p = bd.syn4_paths(scene_dir, fr)
                alb_np = load_img_rgb(p["test_albedo"])
                mask = torch.from_numpy(alb_np[..., 3:4]).permute(2, 0, 1).float().cuda()
                gt = torch.from_numpy(alb_np[..., :3] * alb_np[..., 3:4]).permute(2, 0, 1).float().cuda()
                gt = srgb_to_rgb(gt)
                sel = mask[0] > 0
            else:
                p = bd.tensoir_paths(scene_dir, fr, idx)
                alb_np = load_img_rgb(p["albedo"])
                gt = torch.from_numpy(alb_np[..., :3] * alb_np[..., 3:4]).permute(2, 0, 1).float().cuda()
                mask = torch.from_numpy(alb_np[..., 3:]).permute(2, 0, 1).float().cuda()
                sel = torch.logical_and(mask[0] > 0, (gt > 0).all(dim=0))
            gt_v = gt.permute(1, 2, 0)[sel]
            our_v = base_lin.permute(1, 2, 0)[sel]
            if gt_v.numel() == 0:
                continue
            ratios.append(gt_v / our_v.clamp_min(1e-6))
    if not ratios:
        raise RuntimeError("could not compute albedo scale: no foreground pixels")
    r = torch.cat(ratios, dim=0)
    return _scales_from_ratios(r)


def _scale_tensor(scales, mode):
    import torch
    if int(mode) == 0:
        return torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    return torch.tensor(scales[str(int(mode))], dtype=torch.float32, device="cuda")


def _eval_nvs(dataset, scene_dir, frames, cams, indices, g, hv, pipe, bg, cfg, out_dir, lpips_fn, save_images=0):
    import torch
    from irhgp.gaussian_renderer.renderer import render_scene
    rows = []
    for vi in indices:
        cam = cams[vi]
        with torch.no_grad():
            pkg = render_scene(cam, g, pipe, bg, cfg, iteration=-1, training=False, relight=False)
            img = pkg["render"].clamp(0, 1)
            gt = cam.original_image.cuda().clamp(0, 1)
            m = _metrics_image(img, gt, lpips_fn)
        row = {"view": vi, "image_name": cam.image_name, "psnr": m["psnr"], "ssim": m["ssim"], "lpips": m["lpips"]}
        rows.append(row)
        if vi % 20 == 0:
            print(f"[nvs {vi}/{len(cams)}] psnr={m['psnr']:.3f} ssim={m['ssim']:.4f} lpips={m['lpips']:.4f}", flush=True)
        if save_images and len(rows) <= save_images:
            try:
                from torchvision.utils import save_image
                save_image(torch.stack([gt, img, (img - gt).abs().clamp(0, 1)], 0), os.path.join(out_dir, f"nvs_{vi:04d}.png"))
            except Exception:
                pass
    agg = {"n_views": len(rows),
           "psnr_avg": float(sum(r["psnr"] for r in rows) / max(len(rows), 1)),
           "ssim_avg": float(sum(r["ssim"] for r in rows) / max(len(rows), 1)),
           "lpips_avg": float(sum(r["lpips"] for r in rows) / max(len(rows), 1))}
    _write_csv(os.path.join(out_dir, "metrics.csv"), rows)
    _write_json(os.path.join(out_dir, "metrics.json"), agg)
    return agg, rows


def _eval_material(dataset, scene_dir, frames, cams, indices, g, pipe, bg, out_dir, lpips_fn,
                   scales, rescale_mode):
    import torch
    import torch.nn.functional as F
    from utils.graphics_utils import srgb_to_rgb
    from scene.dataset_readers import load_img_rgb
    rows = []
    scale_off = _scale_tensor(scales, 0)
    scale_eval = _scale_tensor(scales, rescale_mode)
    for vi in indices:
        fr = frames[vi]
        cam = cams[vi]
        with torch.no_grad():
            m = _rasterize_material(cam, g, pipe, bg)
            base_lin = m["base_linear"]
            rough = m["roughness"]
            rend_normal = m["rend_normal"]
            alpha = m["alpha"]
            if dataset == "syn4relight":
                p = bd.syn4_paths(scene_dir, fr)
                rgba_np = load_img_rgb(p["test_rgba"])
                mask = torch.from_numpy(rgba_np[..., 3:]).permute(2, 0, 1).float().cuda()
                alb_np = load_img_rgb(p["test_albedo"])
                gt_albedo = torch.from_numpy(alb_np[..., :3] * alb_np[..., 3:4]).permute(2, 0, 1).float().cuda()
                gt_albedo = srgb_to_rgb(gt_albedo)
                rough_np = load_img_rgb(p["test_rough"])
                gt_rough = torch.from_numpy(rough_np[..., :3] * rough_np[..., 3:4]).permute(2, 0, 1).float().cuda()
                # official evaluation: multiply both by render/rgba mask
                pred_al = base_lin * scale_eval[:, None, None] * mask
                gt_al = gt_albedo * mask
                mo = _metrics_image(pred_al, gt_al, lpips_fn)
                pred_un = base_lin * scale_off[:, None, None] * mask
                mu = _metrics_image(pred_un, gt_al, lpips_fn)
                rmse = _roughness_mse_masked(rough, gt_rough, mask)
                extra = {"mse_roughness": rmse, "mae_normal": float("nan")}
                row = {"view": vi, "image_name": cam.image_name,
                       "psnr_albedo": mo["psnr"], "ssim_albedo": mo["ssim"], "lpips_albedo": mo["lpips"],
                       "psnr_albedo_unaligned": mu["psnr"], "ssim_albedo_unaligned": mu["ssim"],
                       "lpips_albedo_unaligned": mu["lpips"], "mse_roughness": rmse}
            else:
                p = bd.tensoir_paths(scene_dir, fr, vi)
                alb_np = load_img_rgb(p["albedo"])
                gt_albedo = torch.from_numpy(alb_np[..., :3] * alb_np[..., 3:4]).permute(2, 0, 1).float().cuda()
                mask = torch.from_numpy(alb_np[..., 3:]).permute(2, 0, 1).float().cuda()
                pred_al = base_lin * scale_eval[:, None, None] * mask
                gt_al = gt_albedo * mask
                mo = _metrics_image(pred_al, gt_al, lpips_fn)
                pred_un = base_lin * scale_off[:, None, None] * mask
                mu = _metrics_image(pred_un, gt_al, lpips_fn)
                # official IRGS normal metric (uses raw rasterizer normal, not normal residual)
                normal_bg = torch.tensor([0.0, 0.0, 1.0], device="cuda")
                normal = rend_normal * alpha + normal_bg[:, None, None] * (1.0 - alpha)
                normal = F.normalize(normal, dim=0)
                n_np = load_img_rgb(p["normal"])
                gt_n_img = torch.from_numpy(n_np[..., :3]).float().cuda().permute(2, 0, 1)
                gt_n = (gt_n_img - 0.5) * 2.0
                gt_n = gt_n * mask + normal_bg[:, None, None] * (1.0 - mask)
                gt_n = F.normalize(gt_n, dim=0)
                mae = _normal_mae_deg(gt_n, normal)
                row = {"view": vi, "image_name": cam.image_name,
                       "psnr_albedo": mo["psnr"], "ssim_albedo": mo["ssim"], "lpips_albedo": mo["lpips"],
                       "psnr_albedo_unaligned": mu["psnr"], "ssim_albedo_unaligned": mu["ssim"],
                       "lpips_albedo_unaligned": mu["lpips"], "mae_normal": mae}
        rows.append(row)
        if vi % 20 == 0:
            print(f"[material {vi}/{len(cams)}] alb_psnr={mo['psnr']:.3f} (unaligned {mu['psnr']:.3f})", flush=True)
    n = max(len(rows), 1)
    agg = {"n_views": len(rows), "albedo_rescale": int(rescale_mode),
           "psnr_albedo_avg": float(sum(r["psnr_albedo"] for r in rows) / n),
           "ssim_albedo_avg": float(sum(r["ssim_albedo"] for r in rows) / n),
           "lpips_albedo_avg": float(sum(r["lpips_albedo"] for r in rows) / n),
           "psnr_albedo_unaligned_avg": float(sum(r["psnr_albedo_unaligned"] for r in rows) / n),
           "ssim_albedo_unaligned_avg": float(sum(r["ssim_albedo_unaligned"] for r in rows) / n),
           "lpips_albedo_unaligned_avg": float(sum(r["lpips_albedo_unaligned"] for r in rows) / n)}
    if dataset == "syn4relight":
        agg["mse_roughness_avg"] = float(sum(r["mse_roughness"] for r in rows) / n)
    else:
        agg["mae_normal_avg"] = float(sum(r["mae_normal"] for r in rows) / n)
    agg["albedo_scales"] = scales
    _write_json(os.path.join(out_dir, "albedo_scale.json"), scales)
    _write_csv(os.path.join(out_dir, "metrics.csv"), rows)
    _write_json(os.path.join(out_dir, "metrics.json"), agg)
    return agg, rows


def _eval_relight(dataset, scene_dir, frames, cams, indices, g, pipe, bg, cfg, env_files, out_dir,
                  lpips_fn, scales, rescale_mode):
    import torch
    from scene.dataset_readers import load_img_rgb
    rows = []
    per_env = {}
    scale_eval = _scale_tensor(scales, rescale_mode)
    if dataset == "syn4relight":
        # env_files keys are envmap6/envmap12; official result JSON task keys are env6/env12
        env_names = [("envmap6", "env6"), ("envmap12", "env12")]
    else:
        env_names = [(e, f"envmap_{e}") for e in ["bridge", "city", "fireplace", "forest", "night"]]
    for env_name, task_name in env_names:
        env_path = env_files[env_name]
        env = _make_env_override(env_path)
        task_rows = []
        for vi in indices:
            cam = cams[vi]
            fr = frames[vi]
            with torch.no_grad():
                render = _render_relight_scaled(cam, g, pipe, bg, cfg, env, scale_eval).clamp(0, 1)
                if dataset == "syn4relight":
                    p = bd.syn4_paths(scene_dir, fr)
                    image_path = p["relight"](env_name)
                else:
                    p = bd.tensoir_paths(scene_dir, fr, vi)
                    image_path = p["relight"](env_name)
                gt_np = load_img_rgb(image_path)  # H,W,4
                image = torch.from_numpy(gt_np[..., :3]).permute(2, 0, 1).float().cuda()
                mask = torch.from_numpy(gt_np[..., 3:]).permute(2, 0, 1).float().cuda()
                gt_image = image * mask
                bg_val = torch.tensor(0.0, device="cuda")
                render_final = render * mask + (1.0 - mask) * bg_val
                m = _metrics_image(render_final, gt_image, lpips_fn)
            row = {"environment": env_name, "task_name": task_name, "view": vi,
                   "image_name": cam.image_name, "psnr_pbr": m["psnr"], "ssim_pbr": m["ssim"],
                   "lpips_pbr": m["lpips"]}
            rows.append(row); task_rows.append(row)
            if vi % 20 == 0:
                print(f"[relight {env_name} {vi}/{len(cams)}] psnr={m['psnr']:.3f} ssim={m['ssim']:.4f} lpips={m['lpips']:.4f}", flush=True)
        n = max(len(task_rows), 1)
        per_env[task_name] = {
            "environment": env_name, "n_views": len(task_rows),
            "psnr_pbr": float(sum(r["psnr_pbr"] for r in task_rows) / n),
            "ssim_pbr": float(sum(r["ssim_pbr"] for r in task_rows) / n),
            "lpips_pbr": float(sum(r["lpips_pbr"] for r in task_rows) / n),
        }
        del env
        torch.cuda.empty_cache()
    tn = list(per_env.keys())
    agg = dict(per_env)
    agg["psnr_pbr_avg"] = float(sum(per_env[t]["psnr_pbr"] for t in tn) / max(len(tn), 1))
    agg["ssim_pbr_avg"] = float(sum(per_env[t]["ssim_pbr"] for t in tn) / max(len(tn), 1))
    agg["lpips_pbr_avg"] = float(sum(per_env[t]["lpips_pbr"] for t in tn) / max(len(tn), 1))
    _write_csv(os.path.join(out_dir, "metrics.csv"), rows)
    _write_json(os.path.join(out_dir, "metrics.json"), agg)
    return agg, rows


def _summary_rows(dataset, scene, rescale_mode, nvs_agg, mat_agg, rel_agg):
    out = []
    if nvs_agg:
        for k, key in [("psnr", "psnr_avg"), ("ssim", "ssim_avg"), ("lpips", "lpips_avg")]:
            out.append({"dataset": dataset, "scene": scene, "task": "nvs", "environment": "train_light",
                        "method": "IR-HGP", "metric": k, "value": nvs_agg.get(key), "n_views": nvs_agg.get("n_views")})
    if mat_agg:
        for k in ["psnr_albedo_avg", "ssim_albedo_avg", "lpips_albedo_avg",
                  "psnr_albedo_unaligned_avg", "ssim_albedo_unaligned_avg", "lpips_albedo_unaligned_avg",
                  "mse_roughness_avg", "mae_normal_avg"]:
            if k in mat_agg:
                out.append({"dataset": dataset, "scene": scene, "task": "material", "environment": "material_gt",
                            "method": "IR-HGP", "metric": k, "value": mat_agg.get(k), "n_views": mat_agg.get("n_views"),
                            "albedo_rescale": rescale_mode})
    if rel_agg:
        for k, v in rel_agg.items():
            if isinstance(v, dict):
                env = v.get("environment", k)
                for m in ["psnr_pbr", "ssim_pbr", "lpips_pbr"]:
                    out.append({"dataset": dataset, "scene": scene, "task": "relighting", "environment": env,
                                "method": "IR-HGP", "metric": m, "value": v.get(m), "n_views": v.get("n_views")})
        for k in ["psnr_pbr_avg", "ssim_pbr_avg", "lpips_pbr_avg"]:
            if k in rel_agg:
                out.append({"dataset": dataset, "scene": scene, "task": "relighting", "environment": "AVG",
                            "method": "IR-HGP", "metric": k, "value": rel_agg.get(k), "n_views": None})
    return out


def _run_benchmark_scene(a, dataset, scene, repo_root, output_root, env, irgs_root, env_is_dir):
    os.chdir(irgs_root)
    import torch
    spec = bd.dataset_spec(dataset)
    sdir, root = bd.scene_dir_for(dataset, scene, a.data_root, repo_root)
    report = bd.validate_scene(dataset, scene, a.data_root, a.env_root, repo_root, sample_check=True)
    if not report["available"]:
        raise RuntimeError("dataset validation failed for %s/%s: %s" % (dataset, scene, "; ".join(report["errors"][:5])))
    env_info = bd.resolve_env_maps(dataset, a.env_root, a.data_root, repo_root)
    if env_info["missing"]:
        raise RuntimeError("missing environment maps: " + ", ".join(env_info["missing"]))
    model_dir = _model_dir(dataset, scene, output_root)
    if a.iteration is not None:
        iteration = int(a.iteration)
    else:
        iteration = int(spec["iterations"])
    ply = os.path.join(model_dir, "point_cloud", f"iteration_{iteration}", "point_cloud.ply")
    if not os.path.exists(ply):
        raise FileNotFoundError(f"model checkpoint not found: {ply}. eval.sh never invokes training; run train.sh first.")
    from utils.general_utils import safe_state
    safe_state(True)
    out_dir = os.path.abspath(a.output_dir or os.path.join(model_dir, f"eval_official_{iteration}"))
    os.makedirs(out_dir, exist_ok=True)
    print(f"[eval] {dataset}/{scene}: iteration={iteration} samples={a.num_samples} tasks={a.tasks} "
          f"out={out_dir}", flush=True)
    frames = bd._natural_frames(sdir, "transforms_test.json")[0]
    cams = _load_official_test_cameras(dataset, sdir)
    if len(cams) != len(frames):
        print(f"[eval] note: loaded {len(cams)} cameras for {len(frames)} transforms frames", flush=True)
    n_use = min(len(cams), len(frames))
    indices = _view_indices(n_use, a.max_views)
    g, hv, scene_scale = _load_irhgp_model(model_dir, iteration)
    pipe = _make_pipe()
    bg = torch.zeros(3, device="cuda")
    cfg = _make_render_cfg(a.num_samples, a.chunk_pixels, hv, scene_scale)
    lpips_fn = _make_lpips(a.no_lpips)
    official_mode = spec["default_albedo_rescale"].get(scene, 2)
    rescale_mode = int(a.albedo_rescale) if a.albedo_rescale is not None else int(official_mode)
    scales = _compute_albedo_scales(dataset, sdir, frames, cams, g, pipe, bg, indices)
    nvs_agg, mat_agg, rel_agg = None, None, None
    if "nvs" in a.tasks:
        ndir = os.path.join(out_dir, "nvs"); os.makedirs(ndir, exist_ok=True)
        nvs_agg, _ = _eval_nvs(dataset, sdir, frames, cams, indices, g, hv, pipe, bg, cfg, ndir, lpips_fn, a.save_images)
    if "material" in a.tasks:
        mdir = os.path.join(out_dir, "material"); os.makedirs(mdir, exist_ok=True)
        mat_agg, _ = _eval_material(dataset, sdir, frames, cams, indices, g, pipe, bg, mdir, lpips_fn, scales, rescale_mode)
    if "relighting" in a.tasks:
        rdir = os.path.join(out_dir, "relighting"); os.makedirs(rdir, exist_ok=True)
        rel_agg, _ = _eval_relight(dataset, sdir, frames, cams, indices, g, pipe, bg, cfg, env_info["files"],
                                   rdir, lpips_fn, scales, rescale_mode)
    srows = _summary_rows(dataset, scene, rescale_mode, nvs_agg, mat_agg, rel_agg)
    _write_csv(os.path.join(out_dir, "summary.csv"), srows)
    _write_json(os.path.join(out_dir, "summary.json"),
                {"dataset": dataset, "scene": scene, "iteration": iteration, "num_samples": a.num_samples,
                 "albedo_rescale": rescale_mode, "albedo_rescale_official": official_mode,
                 "n_views_evaluated": len(indices), "n_views_available": len(frames),
                 "nvs": nvs_agg, "material": mat_agg, "relighting": rel_agg})
    print(f"[eval] done {dataset}/{scene} -> {out_dir}/summary.csv", flush=True)
    return srows


def _dry_run_scene(a, dataset, scene, repo_root, output_root, env, irgs_root):
    spec = bd.dataset_spec(dataset)
    model_dir = _model_dir(dataset, scene, output_root)
    iteration = int(a.iteration) if a.iteration is not None else int(spec["iterations"])
    ply = os.path.join(model_dir, "point_cloud", f"iteration_{iteration}", "point_cloud.ply")
    official_mode = spec["default_albedo_rescale"].get(scene, 2)
    rescale = int(a.albedo_rescale) if a.albedo_rescale is not None else int(official_mode)
    out_dir = os.path.abspath(a.output_dir or os.path.join(model_dir, f"eval_official_{iteration}"))
    print("=" * 78)
    print(f"[dry-run] dataset={dataset} ({spec['name']}) scene={scene}")
    if dataset == "recap":
        src = recap_source_dir(scene, a.data_root, repo_root)
        print(f"  source={src}")
        print(f"  model_dir={model_dir}")
        print(f"  checkpoint={ply}  ({'exists' if os.path.exists(ply) else 'missing; eval.sh will not train'})")
        print(f"  iteration={iteration}")
        cmd = [sys.executable, os.path.join(repo_root, "evaluate.py"), "-m", model_dir, "-s", src,
               "--iteration", str(iteration), "--split", "test", "--num_samples", str(a.num_samples),
               "--save_images", "0", "--output_dir", out_dir]
        if a.no_lpips:
            cmd.append("--no_lpips")
        print(f"  eval_cmd (cwd={repo_root}, CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}):")
        print("    " + " ".join(shlex.quote(str(x)) for x in cmd))
        return
    report = bd.validate_scene(dataset, scene, a.data_root, a.env_root, repo_root, sample_check=False)
    env_info = bd.resolve_env_maps(dataset, a.env_root, a.data_root, repo_root)
    print(f"  data_root={report['data_root']} scene_dir={report['scene_dir']}")
    print(f"  data_available={report['available']} counts={report['counts']}")
    for e in report.get("errors", [])[:3]:
        print("  [dry-run] WARNING:", e)
    print(f"  env_dir={env_info['env_dir']} env_files={sorted(env_info['files'].keys())}")
    for m in env_info.get("missing", [])[:5]:
        print("  [dry-run] WARNING: missing env map:", m)
    print(f"  model_dir={model_dir}")
    print(f"  checkpoint={ply}  ({'exists' if os.path.exists(ply) else 'missing; eval.sh will not train'})")
    print(f"  iteration={iteration} tasks={a.tasks} num_samples={a.num_samples} chunk_pixels={a.chunk_pixels}")
    print(f"  albedo_rescale={rescale} (official per-scene default={official_mode}; 0=unaligned raw also reported)")
    print(f"  output_dir={out_dir}")
    cmd = [sys.executable, os.path.join(repo_root, "scripts", "benchmark_eval.py")]
    if dataset == "syn4relight":
        cmd += ["--backend", "legacy"]
    cmd += ["--dataset", dataset, "--scene", scene, "--iteration", str(iteration),
            "--num_samples", str(a.num_samples), "--albedo_rescale", str(rescale),
            "--tasks"] + a.tasks + ["--chunk_pixels", str(a.chunk_pixels)]
    if a.data_root:
        cmd += ["--data_root", a.data_root]
    if a.env_root:
        cmd += ["--env_root", a.env_root]
    cmd += ["--output_root", output_root]
    if a.max_views:
        cmd += ["--max_views", str(a.max_views)]
    if a.no_lpips:
        cmd += ["--no_lpips"]
    print(f"  eval_cmd (cwd={repo_root}, CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}):")
    print("    " + " ".join(shlex.quote(str(x)) for x in cmd))
    print(f"  expected_outputs: {out_dir}/nvs/metrics.json, material/metrics.json, relighting/metrics.json, summary.csv")


def main(argv=None):
    a = parse_args(argv)
    if a.data_root:
        a.data_root = os.path.abspath(a.data_root)
    if a.env_root:
        a.env_root = os.path.abspath(a.env_root)
    if a.output_dir:
        a.output_dir = os.path.abspath(a.output_dir)
    try:
        dataset = bd.normalize_dataset(a.dataset)
        scenes = bd.expand_scene_arg(dataset, a.scene)
    except ValueError as e:
        raise SystemExit(f"[eval] error: {e}")
    if len(scenes) > 1 and a.output_dir:
        raise SystemExit("[eval] error: --output_dir is only allowed with a single scene")
    repo_root = bd.repo_root_from_script()
    output_root = os.path.abspath(a.output_root or os.path.join(repo_root, "outputs", "benchmark_update"))
    env, irgs_root = _child_env(a, repo_root)
    backend = getattr(a, "backend", "auto")
    if dataset != "syn4relight" and backend == "native":
        raise SystemExit("[eval] error: --backend native is only supported for Synthetic4Relight; TensoIR/ReCap use the existing evaluator")
    selected_backend = "legacy"
    if dataset == "syn4relight":
        from irhgp.native import compat as native_compat
        if backend == "native":
            selected_backend = "native"
        elif backend == "legacy":
            selected_backend = "legacy"
        else:
            formats = []
            for sc in scenes:
                mdl = _model_dir(dataset, sc, output_root)
                it = int(a.iteration) if a.iteration is not None else int(bd.dataset_spec(dataset)["iterations"])
                fmt = native_compat.detect_model_format(mdl, it)
                if native_compat.model_dir_has_native(mdl):
                    fmt = "native" if fmt not in ("native", "ambiguous") else fmt
                if native_compat.model_dir_has_legacy(mdl):
                    fmt = "legacy" if fmt not in ("legacy", "ambiguous") else fmt
                formats.append(fmt)
            has_legacy = any(f == "legacy" for f in formats)
            has_native = any(f == "native" for f in formats)
            has_amb = any(f == "ambiguous" for f in formats)
            if has_amb or (has_legacy and has_native):
                raise SystemExit("[eval] error: mixed/ambiguous legacy and native Synthetic4Relight models under %s; "
                                 "specify --backend legacy or --backend native" % output_root)
            if has_legacy:
                selected_backend = "legacy"
                print("[eval] auto-detected legacy IR-HGP Synthetic4Relight checkpoint -> using legacy evaluator "
                      "(--backend legacy)", flush=True)
            else:
                selected_backend = "native"
        if selected_backend == "native":
            print(f"[eval] dataset={dataset} scenes={scenes} output_root={output_root} backend=native "
                  f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}", flush=True)
            from irhgp.native.evaluator import run_native_evaluation
            if a.dry_run:
                for scene in scenes:
                    try:
                        run_native_evaluation(a, dataset, scene, repo_root, output_root, env, irgs_root)
                    except Exception as e:
                        print(f"[dry-run] WARNING: could not fully plan {dataset}/{scene}: {e}")
                print("[dry-run] completed; evaluation was not executed and no GPU was used.")
                return 0
            all_rows = []
            rc = 0
            for scene in scenes:
                try:
                    all_rows.extend(run_native_evaluation(a, dataset, scene, repo_root, output_root, env, irgs_root))
                except Exception as e:
                    print(f"[eval] ERROR {dataset}/{scene}: {e}", file=sys.stderr, flush=True)
                    rc = 1
                    break
            if rc == 0 and len(scenes) > 1:
                agg_dir = os.path.join(output_root, dataset, "eval_official_summary")
                os.makedirs(agg_dir, exist_ok=True)
                _write_csv(os.path.join(agg_dir, "summary.csv"), all_rows)
                _write_json(os.path.join(agg_dir, "summary.json"), {
                    "dataset": dataset, "scenes": scenes, "backend": "native",
                    "num_samples": a.num_samples,
                    "iteration": a.iteration if a.iteration is not None else bd.dataset_spec(dataset)["iterations"],
                    "rows": all_rows})
                print(f"[eval] aggregate summary -> {agg_dir}/summary.csv", flush=True)
            return rc
        # legacy Auto/forced: refuse to load native models with the legacy evaluator.
        for sc in scenes:
            mdl = _model_dir(dataset, sc, output_root)
            if native_compat.model_dir_has_native(mdl):
                raise SystemExit("[eval] error: found native IR-HGP Synthetic4Relight checkpoint under %s; "
                                 "use --backend native or choose a different --output_root to avoid mixing outputs." % mdl)
    print(f"[eval] dataset={dataset} scenes={scenes} output_root={output_root} backend=legacy "
          f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    if a.dry_run:
        for scene in scenes:
            try:
                _dry_run_scene(a, dataset, scene, repo_root, output_root, env, irgs_root)
            except Exception as e:
                print(f"[dry-run] WARNING: could not fully plan {dataset}/{scene}: {e}")
        print("[dry-run] completed; evaluation was not executed and no GPU was used.")
        return 0
    if not os.path.isdir(irgs_root):
        raise SystemExit("[eval] error: IRGS_ROOT not found: " + irgs_root)
    if dataset == "recap":
        all_rows = []
        rc = 0
        for scene in scenes:
            src = recap_source_dir(scene, a.data_root, repo_root)
            if not (os.path.isdir(src) and os.path.exists(os.path.join(src, "transforms_test.json"))):
                print(f"[eval] ERROR recap/{scene}: source split missing: {src}", file=sys.stderr)
                rc = 1; break
            model_dir = _model_dir(dataset, scene, output_root)
            it = int(a.iteration) if a.iteration is not None else int(bd.dataset_spec(dataset)["iterations"])
            if not os.path.exists(os.path.join(model_dir, "point_cloud", f"iteration_{it}", "point_cloud.ply")):
                print(f"[eval] ERROR recap/{scene}: checkpoint missing for iteration {it} under {model_dir}; eval.sh does not train.", file=sys.stderr)
                rc = 1; break
            out_dir = os.path.abspath(a.output_dir or os.path.join(model_dir, f"eval_recap_{it}"))
            cmd = [sys.executable, os.path.join(repo_root, "evaluate.py"), "-m", model_dir, "-s", src,
                   "--iteration", str(it), "--split", "test", "--num_samples", str(a.num_samples),
                   "--save_images", "0", "--output_dir", out_dir]
            if a.no_lpips:
                cmd.append("--no_lpips")
            print("[eval] recap:", " ".join(shlex.quote(str(x)) for x in cmd), flush=True)
            r = subprocess.run(cmd, cwd=repo_root, env=env)
            if r.returncode != 0:
                print(f"[eval] ERROR recap/{scene}: evaluate.py failed rc={r.returncode}", file=sys.stderr)
                rc = 1; break
        if rc == 0 and len(scenes) > 1:
            agg_dir = os.path.join(output_root, "recap", "eval_recap_summary")
            os.makedirs(agg_dir, exist_ok=True)
            rows = []
            for sc in scenes:
                p = os.path.join(_model_dir(dataset, sc, output_root), f"eval_recap_{a.iteration or bd.dataset_spec(dataset)['iterations']}", "eval_summary.json")
                if os.path.exists(p):
                    s = json.load(open(p)); c = s.get("composite", {}); n = s.get("nvs", {}); rl = s.get("relight", {})
                    rows.append({"dataset": "recap", "scene": sc, "task": "nvs", "method": "IR-HGP",
                                 "psnr": n.get("psnr"), "ssim": n.get("ssim"), "lpips": n.get("lpips")})
            _write_json(os.path.join(agg_dir, "summary.json"), rows)
            _write_csv(os.path.join(agg_dir, "summary.csv"), rows)
        return rc
    all_rows = []
    rc = 0
    for scene in scenes:
        try:
            rows = _run_benchmark_scene(a, dataset, scene, repo_root, output_root, env, irgs_root, False)
            all_rows.extend(rows)
        except Exception as e:
            print(f"[eval] ERROR {dataset}/{scene}: {e}", file=sys.stderr, flush=True)
            rc = 1
            break
    if rc == 0 and len(scenes) > 1:
        agg_dir = os.path.join(output_root, dataset, "eval_official_summary")
        os.makedirs(agg_dir, exist_ok=True)
        _write_csv(os.path.join(agg_dir, "summary.csv"), all_rows)
        _write_json(os.path.join(agg_dir, "summary.json"), {
            "dataset": dataset, "scenes": scenes, "num_samples": a.num_samples,
            "iteration": a.iteration if a.iteration is not None else bd.dataset_spec(dataset)["iterations"],
            "rows": all_rows})
        print(f"[eval] aggregate summary -> {agg_dir}/summary.csv", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())

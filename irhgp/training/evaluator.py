"""IR-HGP evaluation: NVS, paired relighting, foreground/highlight metrics, environment diagnostics
and visualisation grids (including clearcoat/material maps when present).
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from irhgp.scene.conventions import canonical_directions, solid_angle_weights_from_dirs
from irhgp.materials.brdf import linear_to_srgb
from irhgp.visibility.bvh import build_bvh_safe, update_bvh_safe


def _setup_root():
    r = os.environ.get("IRGS_ROOT")
    if r is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cand = os.path.join(here, "vendor", "IRGS")
        r = cand if os.path.isdir(cand) else None
    if r is None:
        raise RuntimeError("IRGS_ROOT not found")
    if r not in sys.path:
        sys.path.insert(0, r)
    os.environ["IRGS_ROOT"] = r
    return r


IRGS_ROOT = _setup_root()


def parse_args(argv=None):
    ap = argparse.ArgumentParser("IR-HGP evaluate")
    ap.add_argument("--source_path", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--iteration", type=int, default=-1)
    ap.add_argument("--split", default="test")
    ap.add_argument("--transforms_file", default=None, help="explicit transforms json for NVS evaluation")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--resolution", type=int, default=-1)
    ap.add_argument("--white_background", action="store_true")
    ap.add_argument("--max_views", type=int, default=0)
    ap.add_argument("--save_images", type=int, default=3)
    ap.add_argument("--no_lpips", action="store_true")
    ap.add_argument("--lpips_net", default="vgg")
    # renderer settings
    ap.add_argument("--use_hvd", action="store_true")
    ap.add_argument("--hybrid_visibility", action="store_true", default=True)
    ap.add_argument("--hvd_mode", choices=["hybrid", "mesh", "gaussian"], default="hybrid")
    ap.add_argument("--num_samples", type=int, default=96)
    ap.add_argument("--sampling_fractions", nargs=3, type=float, default=[0.3, 0.4, 0.3])
    ap.add_argument("--light_t_min", type=float, default=0.05)
    ap.add_argument("--chunk_pixels", type=int, default=4096)
    ap.add_argument("--indirect_mode", choices=["irgs", "none"], default="irgs")
        # relight
    ap.add_argument("--relight_env_path", default=None)
    ap.add_argument("--relight_env_scale", type=float, default=1.0)
    ap.add_argument("--relight_env_transform", default=None)
    ap.add_argument("--relight_source_path", default=None)
    ap.add_argument("--relight_transforms_file", default=None)
    ap.add_argument("--relight_split", default="val")
    ap.add_argument("--relight_env_max_res", type=int, default=256)
    # env diagnostics
    ap.add_argument("--gt_env_path", default=None)
    ap.add_argument("--gt_env_scale", type=float, default=1.0)
    ap.add_argument("--gt_env_transform", default=None)
    ap.add_argument("--env_eval_height", type=int, default=64)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    return args


def _load_transform(s):
    if s is None:
        return None
    if os.path.exists(s):
        with open(s) as f:
            s = json.load(f)
    if isinstance(s, str):
        if s.lower() in ("identity", "none"):
            return None
        s = json.loads(s)
    t = torch.tensor(s, dtype=torch.float32)
    if t.shape != (3, 3):
        raise ValueError("transform must be 3x3")
    return t


def _load_cameras_subset(source_path, transforms_file, dataset_ns, max_views=0):
    from irhgp.scene.camera import load_cameras_from_transforms
    return load_cameras_from_transforms(source_path, transforms_file, dataset_ns, max_views)


def _make_env_override(path, scale, transform, max_res):
    from scene.light import EnvLight
    env = EnvLight(path=path, device="cuda", max_res=max_res, activation="none", init_value=1.0).cuda()
    with torch.no_grad():
        env.base.data.mul_(float(scale))
    if transform is not None:
        env.set_transform(transform.to("cuda"))
    env.build_mips()
    env.update_pdf()
    env._pdf_dirty = False
    return env


def _metrics(render, gt, mask, lpips_fn=None):
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    out = {}
    with torch.no_grad():
        r = render.clamp(0, 1); g = gt.clamp(0, 1)
        out["psnr"] = float(psnr(r, g).mean().item())
        out["ssim"] = float(ssim(r[None], g[None]).item())
        if lpips_fn is not None:
            try:
                out["lpips"] = float(lpips_fn(r, g).mean().item())
            except Exception:
                out["lpips"] = float("nan")
        if mask is not None and mask.sum() > 0:
            m = mask[None].float(); diff = (r - g).abs()
            mse_fg = (diff.pow(2) * m).sum() / (3.0 * m.sum())
            out["fg_psnr"] = float(-10.0 * torch.log10(mse_fg.clamp_min(1e-12)).item())
            out["fg_mae"] = float((diff * m).sum() / (3.0 * m.sum()))
            out["fg_frac"] = float(mask.float().mean().item())
            out["fg_ssim"] = float(ssim((r * m)[None], (g * m)[None]).item())
            lum_g = (0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2]) * mask
            vals = lum_g[mask]
            if vals.numel() > 0:
                thr = max(0.6, float(torch.quantile(vals, 0.95).item()))
                hm = (lum_g >= thr) & mask
                if hm.sum() > 0:
                    out["highlight_frac"] = float(hm.float().sum() / mask.float().sum())
                    out["highlight_mae"] = float(((r - g).abs() * hm[None]).sum() / (3.0 * hm.sum()))
                    out["highlight_rel"] = float((((r - g).abs() * hm[None]).sum() / (3.0 * hm.sum())) / max(float((g * hm[None]).sum() / (3.0 * hm.sum())), 1e-6))
    return out


def _env_quality(learned_env, gt_env, H=64):
    with torch.no_grad():
        dirs = canonical_directions(H, 2 * H, device="cuda")
        pred = learned_env(dirs.reshape(-1, 3), mode="pure_env").reshape(H, 2 * H, 3).clamp_min(0.0)
        gt = gt_env(dirs.reshape(-1, 3), mode="pure_env").reshape(H, 2 * H, 3).clamp_min(0.0)
        w = solid_angle_weights_from_dirs(dirs).clamp_min(0.0)
        lw = torch.tensor([0.2126, 0.7152, 0.0722], device="cuda")
        lp = (pred * lw).sum(-1).clamp_min(1e-8); lg = (gt * lw).sum(-1).clamp_min(1e-8)
        a = torch.log1p(lp).flatten(); b = torch.log1p(lg).flatten()
        wf = w.flatten()
        a0 = a - (a * wf).sum() / wf.sum(); b0 = b - (b * wf).sum() / wf.sum()
        corr = float((a0 * b0 * wf).sum() / ((a0 * a0 * wf).sum().sqrt() * (b0 * b0 * wf).sum().sqrt() + 1e-8))
        mean_p = float((lp * w).sum() / w.sum()); mean_g = float((lg * w).sum() / w.sum())
        mse = float(((a - b) ** 2 * wf).sum() / wf.sum())
        return {"env_log_lum_corr": corr, "env_log_lum_mse": mse, "env_mean_lum_pred": mean_p,
                "env_mean_lum_gt": mean_g, "env_energy_ratio": mean_p / max(mean_g, 1e-8)}


def _aggregate(rows):
    keys = [k for k in rows[0].keys() if k not in ("view", "image_name")]
    out = {"n_views": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and not (isinstance(r.get(k), float) and math.isnan(r[k]))]
        if vals:
            out[k] = float(np.mean(vals))
    return out


def _write_csv(path, rows):
    keys = sorted({k for r in rows for k in r.keys()})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow(r)


def _save_vis(out_dir, vi, render_pkg, gt, cam, env_img, env_gt_img=None):
    from torchvision.utils import save_image
    try:
        maps = [
            ("gt", gt.clamp(0, 1)),
            ("render", render_pkg["render"].clamp(0, 1)),
            ("error", (render_pkg["render"].clamp(0, 1) - gt.clamp(0, 1)).abs().clamp(0, 1)),
            ("albedo", render_pkg["base_color_srgb_map"].clamp(0, 1)),
            ("roughness", render_pkg["roughness_map"].repeat(3, 1, 1).clamp(0, 1)),
            ("metallic", render_pkg["metallic_map"].repeat(3, 1, 1).clamp(0, 1)),
            ("normal", (render_pkg["normal_map"].permute(2, 0, 1) * 0.5 + 0.5).clamp(0, 1)),
            ("visibility", render_pkg["visibility_map"].repeat(3, 1, 1).clamp(0, 1)),
            ("direct", linear_to_srgb(render_pkg["direct_map"].clamp_min(0)).clamp(0, 1)),
            ("indirect", linear_to_srgb(render_pkg["indirect_map"].clamp_min(0)).clamp(0, 1)),
            ("render_env_bg", env_img.clamp(0, 1)),
        ]
        th, tw = gt.shape[-2], gt.shape[-1]
        imgs = []
        for _, im in maps:
            if im.shape[-2] != th or im.shape[-1] != tw:
                im = F.interpolate(im[None], size=(th, tw), mode="bilinear", align_corners=False)[0]
            imgs.append(im)
        grid = torch.stack(imgs, 0)
        # downsample grid tiles for compact preview
        scale = grid.shape[-2] / 400.0
        if scale > 1.0:
            nh = int(grid.shape[-2] / scale); nw = int(grid.shape[-1] / scale)
            grid = F.interpolate(grid, size=(nh, nw), mode="area")
        save_image(grid, os.path.join(out_dir, f"vis_{vi:03d}_grid.png"), nrow=4, padding=2)
    except Exception as e:
        print("[eval] visualization failed:", repr(e))


def main(argv=None):
    args = parse_args(argv)
    for attr in ("source_path", "model_path", "output_dir", "transforms_file", "relight_env_path",
                 "relight_source_path", "relight_transforms_file", "gt_env_path"):
        v = getattr(args, attr, None)
        if isinstance(v, str) and v and not os.path.isabs(v):
            setattr(args, attr, os.path.abspath(v))
    os.chdir(IRGS_ROOT)
    from utils.general_utils import safe_state
    from utils.system_utils import searchForMaxIteration
    from scene.gaussian_model import GaussianModel
    from scene.light import EnvLight
    from torchvision.utils import save_image
    from irhgp.gaussian_renderer.renderer import render_scene
    from irhgp.visibility.hvd import HVDMeshManager
    from irhgp.visibility.hybrid import HybridVisibility
    
    from irhgp.scene.conventions import canonical_directions
    from lpipsPyTorch.modules.lpips import LPIPS

    safe_state(True)
    it = args.iteration
    if it < 0:
        it = searchForMaxIteration(os.path.join(args.model_path, "point_cloud"))
    out_dir = args.output_dir or os.path.join(args.model_path, f"eval_{args.tag or args.split}_{it}")
    os.makedirs(out_dir, exist_ok=True)
    dataset_ns = type("NS", (), {})()
    dataset_ns.resolution = args.resolution; dataset_ns.white_background = args.white_background
    ply = os.path.join(args.model_path, "point_cloud", f"iteration_{it}", "point_cloud.ply")
    gaussians = GaussianModel(3)
    gaussians.load_ply(ply)
    nr_path = os.path.join(os.path.dirname(ply), "normal_res.pt")
    if os.path.exists(nr_path):
        nr = torch.load(nr_path, map_location="cuda", weights_only=False)
        gaussians._normal_res = torch.nn.Parameter(
            torch.as_tensor(nr["normal_res"], device="cuda", dtype=torch.float32), requires_grad=False)
        gaussians._normal_res_max = float(nr.get("normal_res_max", 0.035))
        gaussians._normal_res_mode = str(nr.get("normal_res_mode", "tanh"))
        print(f"[eval] loaded normal residual {tuple(gaussians._normal_res.shape)} max={gaussians._normal_res_max} mode={gaussians._normal_res_mode}")
    me_path = os.path.join(os.path.dirname(ply), "materials_extra.pt")
    if os.path.exists(me_path):
        me = torch.load(me_path, map_location="cuda", weights_only=False)
        if me.get("coat_weight") is not None:
            gaussians._coat_weight = torch.nn.Parameter(torch.as_tensor(me["coat_weight"], device="cuda", dtype=torch.float32), requires_grad=False)
            gaussians._coat_rough = torch.nn.Parameter(torch.as_tensor(me["coat_rough"], device="cuda", dtype=torch.float32), requires_grad=False)
            print(f"[eval] loaded clearcoat params shape={tuple(gaussians._coat_weight.shape)}")
    if gaussians.env_map is None:
        raise RuntimeError("env map not loaded from point_cloud1.map")
    try:
        gaussians.env_map.update_pdf(); gaussians.env_map._pdf_dirty = False
        gaussians.env_map.build_mips()
    except Exception as e:
        print("[eval] env cache refresh:", repr(e))
    if args.indirect_mode == "irgs":
        build_bvh_safe(gaussians)
    hv = None
    if args.use_hvd:
        hvd = HVDMeshManager(out_dir=os.path.join(args.model_path, "hvd"))
        if hvd.load_latest():
            hv = HybridVisibility(manager=hvd, enabled=args.hybrid_visibility, mode=args.hvd_mode)
    # scene scale
    xyz = gaussians.get_xyz.detach()
    qlo = torch.quantile(xyz, 0.01, dim=0); qhi = torch.quantile(xyz, 0.99, dim=0)
    scene_scale = float((qhi - qlo).norm().item())
    cfg = type("CFG", (), {})()
    cfg.num_samples = args.num_samples; cfg.sampling_fractions = list(args.sampling_fractions)
    cfg.train_pixels = 0; cfg.chunk_pixels = args.chunk_pixels; cfg.stratified = False
    cfg.hybrid_vis = hv; cfg.scene_scale = scene_scale; cfg.track_vis = False
    cfg.indirect_mode = args.indirect_mode; cfg.sh_indirect = None
    cfg.hybrid_blend = 1.0; cfg.material_gate_sampling = False; cfg.active_sampling_fractions = None
    cfg.highlight_sampling = False; cfg.physical_indirect_blend = 0.0; cfg.return_ind_components = False
    pipe = type("PIPE", (), {})()
    pipe.depth_ratio = 0.0; pipe.debug = False; pipe.diffuse_sample_num = 0; pipe.light_sample_num = 0
    pipe.specular_sample_num = 0; pipe.light_t_min = args.light_t_min
    pipe.wo_indirect = False; pipe.wo_indirect_relight = False; pipe.detach_indirect = False
    bg_color = torch.tensor([1., 1., 1.] if args.white_background else [0., 0., 0.], device="cuda")
    lpips_fn = None if args.no_lpips else LPIPS(args.lpips_net, "0.1").cuda().eval()
    summary = {"args": vars(args), "loaded_iteration": int(it), "nvs": {}, "relight": {}, "env": {}}
    t0 = time.time()

    # env preview
    def env_preview(env, H=32):
        with torch.no_grad():
            dirs = canonical_directions(H, 2 * H, device="cuda")
            e = env(dirs.reshape(-1, 3), mode="pure_env").reshape(H, 2 * H, 3).clamp_min(0)
            return linear_to_srgb(e).permute(2, 0, 1).clamp(0, 1)

    learned_env_img = env_preview(gaussians.env_map)

    # ------------- NVS ----------------
    tfile = args.transforms_file or os.path.join(args.source_path, f"transforms_{args.split}.json")
    cams = _load_cameras_subset(args.source_path, tfile, dataset_ns, args.max_views)
    nvs_rows = []
    for vi, cam in enumerate(cams):
        with torch.no_grad():
            pkg = render_scene(cam, gaussians, pipe, bg_color, cfg, iteration=-1, training=False, relight=False)
        render = pkg["render"].clamp(0, 1); gt = cam.original_image.cuda().clamp(0, 1)
        mask = cam.mask[0] if cam.mask is not None else None
        m = _metrics(render, gt, mask, lpips_fn)
        m.update({"view": vi, "image_name": cam.image_name}); nvs_rows.append(m)
        if vi < args.save_images:
            save_image(torch.stack([gt, render, (render - gt).abs().clamp(0, 1)], 0), os.path.join(out_dir, f"nvs_{vi:03d}.png"))
            # compose render over learned env background for visualization
            env_bg_map = gaussians.env_map(cam.rays_d_hw, mode="pure_env").permute(2, 0, 1)
            env_bg_srgb = linear_to_srgb(env_bg_map.clamp_min(0)).clamp(0, 1)
            pkg_vis = dict(pkg)
            pkg_vis["render"] = render * pkg["rend_alpha"] + env_bg_srgb * (1 - pkg["rend_alpha"])
            _save_vis(out_dir, vi, pkg_vis, gt, cam, learned_env_img)
        if vi % 5 == 0:
            print(f"[nvs {vi}/{len(cams)}] psnr={m['psnr']:.2f} ssim={m['ssim']:.4f} fg={m.get('fg_psnr', float('nan')):.2f}", flush=True)
    if nvs_rows:
        summary["nvs"] = _aggregate(nvs_rows); _write_csv(os.path.join(out_dir, "nvs_metrics.csv"), nvs_rows)

    # ------------- Relight ----------------
    if args.relight_env_path and args.relight_source_path:
        T = _load_transform(args.relight_env_transform)
        env_new = _make_env_override(args.relight_env_path, args.relight_env_scale, T, args.relight_env_max_res)
        rtfile = args.relight_transforms_file or os.path.join(args.relight_source_path, f"transforms_{args.relight_split}.json")
        rcams = _load_cameras_subset(args.relight_source_path, rtfile, dataset_ns, args.max_views)
        rel_rows = []
        for vi, cam in enumerate(rcams):
            with torch.no_grad():
                pkg = render_scene(cam, gaussians, pipe, bg_color, cfg, iteration=-1, training=False,
                                relight=(args.indirect_mode == "irgs"), env_override=env_new)
            render = pkg["render"].clamp(0, 1); gt = cam.original_image.cuda().clamp(0, 1)
            mask = cam.mask[0] if cam.mask is not None else None
            m = _metrics(render, gt, mask, lpips_fn)
            m.update({"view": vi, "image_name": cam.image_name}); rel_rows.append(m)
            if vi < args.save_images:
                save_image(torch.stack([gt, render, (render - gt).abs().clamp(0, 1)], 0), os.path.join(out_dir, f"relight_{vi:03d}.png"))
            if vi % 5 == 0:
                print(f"[relight {vi}/{len(rcams)}] psnr={m['psnr']:.2f} ssim={m['ssim']:.4f} fg={m.get('fg_psnr', float('nan')):.2f}", flush=True)
        if rel_rows:
            summary["relight"] = _aggregate(rel_rows); _write_csv(os.path.join(out_dir, "relight_metrics.csv"), rel_rows)

    # ------------- env diagnostics ----------------
    if args.gt_env_path:
        Tgt = _load_transform(args.gt_env_transform)
        gt_env = _make_env_override(args.gt_env_path, args.gt_env_scale, Tgt, args.relight_env_max_res)
        q = _env_quality(gaussians.env_map, gt_env, H=args.env_eval_height)
        summary["env"] = q
        print("[env]", q)
        gt_img = env_preview(gt_env)
        save_image(torch.stack([gt_img, learned_env_img], 0), os.path.join(out_dir, "env_gt_vs_learned.png"))

    # composite metrics (NVS 50% + Relight 50%)
    nvs = summary["nvs"]; rel = summary["relight"]
    comp = {}
    if nvs and rel:
        for k in ("psnr", "ssim", "lpips", "fg_psnr", "fg_mae", "highlight_mae"):
            if k in nvs and k in rel:
                comp["composite_" + k] = 0.5 * (nvs[k] + rel[k])
            if k in nvs:
                comp["nvs_" + k] = nvs[k]
            if k in rel:
                comp["relight_" + k] = rel[k]
        summary["composite"] = comp
        print("[composite] PSNR=%.3f SSIM=%.4f LPIPS=%.4f (NVS %.3f / RL %.3f)" % (
            comp.get("composite_psnr", float("nan")), comp.get("composite_ssim", float("nan")),
            comp.get("composite_lpips", float("nan")), nvs.get("psnr", float("nan")), rel.get("psnr", float("nan"))))
    summary["wall_time_s"] = time.time() - t0
    json.dump(summary, open(os.path.join(out_dir, "eval_summary.json"), "w"), indent=1, default=str)
    print(f"[eval] done in {summary['wall_time_s']:.1f}s -> {out_dir}/eval_summary.json")


if __name__ == "__main__":
    main()

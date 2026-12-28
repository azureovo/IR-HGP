#!/usr/bin/env python3
"""Official-protocol Synthetic4Relight evaluator using the IRGS renderer and metrics.

Evaluates NVS, material (official per-scene albedo scale and roughness MSE) and relighting
(envmap6/envmap12) on the fixed test views, writing per-view CSVs and summary JSON files.
"""
import argparse, csv, json, math, os, sys
import highlight_metrics
import numpy as np
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from scene import GaussianModel
from scene.light import EnvLight
from scene.cameras import Camera
from scene.dataset_readers import load_img_rgb, readCamerasFromTransforms3
from utils.camera_utils import cameraList_from_camInfos
from utils.graphics_utils import focal2fov, fov2focal, rgb_to_srgb, srgb_to_rgb
from utils.system_utils import searchForMaxIteration
from lpipsPyTorch.modules.lpips import LPIPS
from utils.loss_utils import ssim
from utils.image_utils import psnr
from gaussian_renderer import render_ir
from native_ext.conventions import IRGS_ENV_ROTATION

_LPIPS_CACHE = {}
_NO_LPIPS = False
def _lpips_metric(r, g, net_type="vgg", version="0.1"):
    """Same LPIPS model/forward as lpipsPyTorch.lpips, cached instead of re-instantiating per view."""
    key = (net_type, version, str(r.device))
    if key not in _LPIPS_CACHE:
        _LPIPS_CACHE[key] = LPIPS(net_type, version).to(r.device).eval()
    # lpipsPyTorch.lpips() passes [3,H,W] directly to criterion(x,y)
    return _LPIPS_CACHE[key](r, g)


def metrics_image(img, gt):
    r = torch.clamp(img, 0.0, 1.0)
    g = torch.clamp(gt, 0.0, 1.0)
    lp = float("nan") if _NO_LPIPS else float(_lpips_metric(r, g, net_type="vgg").mean().double().item())
    return {"psnr": float(psnr(r, g).mean().double().item()),
            "ssim": float(ssim(r[None], g[None]).mean().double().item()),
            "lpips": lp}


def make_custom_cam(frame, fovx):
    c2w = np.array(frame["transform_matrix"])
    c2w[:3, 1:3] *= -1
    w2c = np.linalg.inv(c2w)
    R = np.transpose(w2c[:3, :3]); T = w2c[:3, 3]
    # H,W are 800x800 for Synthetic4Relight
    H = W = 800
    fovy = focal2fov(fov2focal(fovx, W), H)
    return Camera(colmap_id=0, R=R, T=T, FoVx=fovx, FoVy=fovy,
                  image=torch.zeros(3, H, W), gt_alpha_mask=None, image_name=None, uid=0)


def load_official_cams(source_path):
    ns = type("NS", (), {})(); ns.resolution = -1; ns.white_background = False; ns.data_device = "cuda"
    infos = readCamerasFromTransforms3(source_path, "transforms_test.json", False, "_rgba.png")
    return cameraList_from_camInfos(infos, 1.0, ns)


def compute_scales(g, pipe, bg, frames, source_path, fovx, max_views=0, view_indices=""):
    scale_lists_gt, scale_lists_pred = [], []
    if view_indices:
        idxs = [int(x) for x in view_indices.split(",") if x.strip() != ""]
    else:
        idxs = list(range(len(frames))) if not max_views else list(range(min(max_views, len(frames))))
    rk = {"pc": g, "pipe": pipe, "bg_color": bg, "training": False, "relight": False,
          "base_color_scale": None, "material_only": True}
    for idx in idxs:
        fr = frames[idx]
        base = fr["file_path"].split("/")[-1]
        alb = load_img_rgb(os.path.join(source_path, "test", base + "_albedo.png"))
        mask = torch.from_numpy(alb[..., 3:4]).permute(2, 0, 1).float().cuda()
        gt = torch.from_numpy(alb[..., :3] * alb[..., 3:4]).permute(2, 0, 1).float().cuda()
        cam = make_custom_cam(fr, fovx)
        with torch.no_grad():
            pkg = render_ir(viewpoint_camera=cam, **rk)
        scale_lists_gt.append(srgb_to_rgb(gt).permute(1, 2, 0)[mask[0] > 0])
        scale_lists_pred.append(pkg["base_color_linear"].permute(1, 2, 0)[mask[0] > 0])
    gt = torch.cat(scale_lists_gt, 0); pred = torch.cat(scale_lists_pred, 0)
    return {"0": [1.0, 1.0, 1.0],
            "1": [(gt / pred.clamp_min(1e-6))[..., 0].median().item()] * 3,
            "2": (gt / pred.clamp_min(1e-6)).median(dim=0).values.tolist(),
            "3": (gt / pred.clamp_min(1e-6)).mean(dim=0).tolist()}


def main():
    parser = argparse.ArgumentParser("IRGS unified Protocol-B evaluator (Syn4)")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--albedo_rescale", default=2, type=int)
    parser.add_argument("--max_views", default=0, type=int)
    parser.add_argument("--tasks", default="nvs,material,relighting")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--save_views", default="", help="comma-separated view IDs to save PNGs")
    parser.add_argument("--save_all_images", action="store_true")
    parser.add_argument("--view_indices", default="", help="optional CSV subset of view ids (for resumable sharded eval)")
    parser.add_argument("--scale_json", default="", help="optional precomputed albedo_scale.json (for relight shards)")
    # Note: --diffuse_sample_num / --light_sample_num are defined by IRGS PipelineParams.
    parser.add_argument("--no_lpips", action="store_true", help="skip LPIPS computation")
    parser.add_argument("--env_root", default="", help="directory containing envmap6.exr and envmap12.exr (default: IRGS_ROOT/assets/env_map)")
    parser.add_argument("--chunk_pixels", default=1024, type=int, help="accepted for CLI compatibility; IRGS renderer uses its official chunking")
    args = get_combined_args(parser)
    global _NO_LPIPS
    _NO_LPIPS = bool(args.no_lpips)
    dataset = model.extract(args)
    # Protocol-B evaluator uses the SAME official evaluation sample counts as the official scripts:
    # render.py NVS passes --diffuse_sample_num 512 (light_sample_num stays 0 from cfg_args);
    # eval_relighting_syn4.py passes --diffuse_sample_num 512 --light_sample_num 256 (mixture 512+256).
    # (cfg_args from training store diffuse_sample_num=256, light_sample_num=0.)
    pipe = pipeline.extract(args)
    pipe.diffuse_sample_num = int(getattr(args, "diffuse_sample_num", 512))
    pipe.light_sample_num = 0
    os.chdir(os.environ.get("IRGS_ROOT", os.getcwd()))
    os.makedirs(args.output_dir, exist_ok=True)
    g = GaussianModel(3)
    loaded_iter = searchForMaxIteration(os.path.join(args.model_path, "point_cloud")) if args.iteration < 0 else args.iteration
    g.load_ply(os.path.join(args.model_path, "point_cloud", "iteration_" + str(loaded_iter), "point_cloud.ply"))
    g.build_bvh()
    # Match official render.py: initialize trained envmap PDF and camera/world-transform convention before rendering.
    _env_transform = torch.tensor(IRGS_ENV_ROTATION, dtype=torch.float32, device="cuda")
    g.env_map.update_pdf()
    g.env_map.set_transform(_env_transform)
    _meta_path = os.path.join(args.model_path, "native_modules.json")
    if os.path.isfile(_meta_path):
        _meta = json.load(open(_meta_path))
        if "env_rotation" in _meta and _meta["env_rotation"] != IRGS_ENV_ROTATION:
            raise RuntimeError("model env rotation %r does not match evaluator convention %r" %
                               (_meta["env_rotation"], IRGS_ENV_ROTATION))
        if _meta.get("use_hvd") and not os.path.isdir(os.path.join(args.model_path, "hvd")):
            raise RuntimeError("model metadata requests HVD but %s/hvd is missing" % args.model_path)
    # Optional HVD hybrid visibility: enabled automatically when the trained model directory contains one.
    _hvd_dir = os.path.join(args.model_path, "hvd")
    if os.path.isdir(_hvd_dir):
        try:
            from native_ext.hvd import HVDMeshManager
            from native_ext.hybrid import HybridVisibility
            _hm = HVDMeshManager(out_dir=_hvd_dir)
            if _hm.load_latest():
                _hv = HybridVisibility(manager=_hm, enabled=True, mode="hybrid")
                g._hvd_vis = _hv
                g._hvd_alpha = 1.0
                _xyz = g.get_xyz.detach()
                g._scene_scale = float((torch.quantile(_xyz, 0.99, dim=0) - torch.quantile(_xyz, 0.01, dim=0)).norm().item())
                print("[eval-native] HVD hybrid visibility enabled (scene_scale=%.3f)" % g._scene_scale, flush=True)
        except Exception as _he:
            print("[eval-native] HVD load note:", repr(_he), flush=True)
    contents = json.load(open(os.path.join(args.source_path, "transforms_test.json")))
    fovx = contents["camera_angle_x"]; frames = contents["frames"]
    n_use = len(frames) if args.max_views <= 0 else min(args.max_views, len(frames))
    indices = list(range(n_use))
    if getattr(args, "view_indices", ""):
        indices = [int(x) for x in args.view_indices.split(",") if x.strip() != ""]
    save_set = set(int(x) for x in args.save_views.split(",") if x.strip() != "")
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    # shared explicit camera manifest
    with open(os.path.join(args.output_dir, "camera_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["view_id", "frame_file_path", "gt_rgba_path", "gt_albedo_path", "gt_rough_path", "gt_env6_path", "gt_env12_path"])
        for vi in indices:
            fr = frames[vi]; base = fr["file_path"].split("/")[-1]
            w.writerow([vi, fr["file_path"], f"test/{base}_rgba.png", f"test/{base}_albedo.png", f"test/{base}_rough.png",
                        f"test_rli/envmap6_{base}.png", f"test_rli/envmap12_{base}.png"])

    scales = None
    if getattr(args, "scale_json", "") and os.path.exists(args.scale_json):
        scales = json.load(open(args.scale_json))
    elif "material" in tasks or "relighting" in tasks:
        scales = compute_scales(g, pipe, bg, frames, args.source_path, fovx, args.max_views, getattr(args, "view_indices", ""))
        json.dump(scales, open(os.path.join(args.output_dir, "albedo_scale.json"), "w"), indent=1)
    scale_eval = torch.tensor(scales[str(args.albedo_rescale)], dtype=torch.float32, device="cuda") if scales else None

    if "nvs" in tasks:
        out = os.path.join(args.output_dir, "nvs"); os.makedirs(out, exist_ok=True)
        if save_set or args.save_all_images:
            os.makedirs(os.path.join(out, "images"), exist_ok=True)
        cams = load_official_cams(args.source_path)
        assert len(cams) == len(frames)
        rows = []
        # also write a manifest with camera flags/uid
        with open(os.path.join(out, "camera_manifest.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["view_id", "image_name", "frame_file_path", "gt_path"])
            for vi in indices:
                fr = frames[vi]; base = fr["file_path"].split("/")[-1]
                w.writerow([vi, cams[vi].image_name, fr["file_path"], f"test/{base}_rgba.png"])
        rk = {"pc": g, "pipe": pipe, "bg_color": bg, "training": False, "relight": False, "base_color_scale": None, "material_only": False}
        for vi in tqdm(indices, desc="IRGS NVS"):
            cam = cams[vi]
            with torch.no_grad():
                pkg = render_ir(viewpoint_camera=cam, **rk)
                img = torch.clamp(pkg["render"], 0, 1)
                gt = torch.clamp(cam.original_image.cuda(), 0, 1)
                m = metrics_image(img, gt)
            _row = {"view_id": vi, "image_name": cam.image_name, "frame_file_path": frames[vi]["file_path"], **m}
            try:
                _base = frames[vi]["file_path"].split("/")[-1]
                _a = load_img_rgb(os.path.join(args.source_path, "test", _base + "_rgba.png"))
                _fg = torch.from_numpy(_a[..., 3] > 0.5).cuda()
                if _fg.shape != gt.shape[1:]:
                    _fg = torch.nn.functional.interpolate(_fg.float()[None, None], size=tuple(gt.shape[1:]), mode="nearest")[0, 0] > 0.5
                _row.update(highlight_metrics.highlight_diagnostics(img, gt, _fg, prefix="nvs_"))
            except Exception as _he:
                _row["nvs_highlight_error"] = repr(_he)
            rows.append(_row)
            if args.save_all_images or vi in save_set:
                save_image(img, os.path.join(out, "images", f"nvs_{vi:04d}.png"))
                save_image(gt, os.path.join(out, "images", f"gt_nvs_{vi:04d}.png"))
        n = max(len(rows), 1)
        summary = {"n_views": len(rows), "psnr_avg": sum(r["psnr"] for r in rows) / n,
                   "ssim_avg": sum(r["ssim"] for r in rows) / n, "lpips_avg": sum(r["lpips"] for r in rows) / n}
        _ks = []
        for _r in rows:
            for _k in _r:
                if _k not in _ks: _ks.append(_k)
        with open(os.path.join(out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_ks, extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in rows]
        json.dump(summary, open(os.path.join(out, "metrics.json"), "w"), indent=1)
        print("IRGS UNIFIED NVS", summary, flush=True)

    if "material" in tasks:
        out = os.path.join(args.output_dir, "material"); os.makedirs(out, exist_ok=True)
        if save_set or args.save_all_images:
            os.makedirs(os.path.join(out, "images"), exist_ok=True)
        rows = []
        rk = {"pc": g, "pipe": pipe, "bg_color": bg, "training": False, "relight": False,
              "base_color_scale": None, "material_only": True}
        for vi in tqdm(indices, desc="IRGS Material"):
            fr = frames[vi]; base = fr["file_path"].split("/")[-1]
            cam = make_custom_cam(fr, fovx)
            rgba = load_img_rgb(os.path.join(args.source_path, "test", base + "_rgba.png"))
            mask = torch.from_numpy(rgba[..., 3:]).permute(2, 0, 1).float().cuda()
            alb = load_img_rgb(os.path.join(args.source_path, "test", base + "_albedo.png"))
            gt_alb = torch.from_numpy(alb[..., :3] * alb[..., 3:4]).permute(2, 0, 1).float().cuda()
            gt_alb = srgb_to_rgb(gt_alb)
            rough = load_img_rgb(os.path.join(args.source_path, "test", base + "_rough.png"))
            gt_rough = torch.from_numpy(rough[..., :3] * rough[..., 3:4]).permute(2, 0, 1).float().cuda()
            with torch.no_grad():
                pkg = render_ir(viewpoint_camera=cam, **rk)
            raw = pkg["base_color_linear"]
            pred = raw * scale_eval[:, None, None] * mask
            pred0 = raw * mask
            gt_m = gt_alb * mask
            mo = metrics_image(pred, gt_m); mu = metrics_image(pred0, gt_m)
            rmse = float((((pkg["roughness"] * mask) - (gt_rough * mask)) ** 2).mean().double().item())
            rows.append({"view_id": vi, "frame_file_path": fr["file_path"], "image_name": base,
                         "psnr_albedo": mo["psnr"], "ssim_albedo": mo["ssim"], "lpips_albedo": mo["lpips"],
                         "psnr_albedo_unaligned": mu["psnr"], "ssim_albedo_unaligned": mu["ssim"],
                         "lpips_albedo_unaligned": mu["lpips"], "mse_roughness": rmse,
                         "gt_normal": "N/A (Syn4 has no GT normal)"})
            if args.save_all_images or vi in save_set:
                save_image(pred.clamp(0, 1), os.path.join(out, "images", f"albedo_{vi:04d}.png"))
                save_image(gt_m.clamp(0, 1), os.path.join(out, "images", f"gt_albedo_{vi:04d}.png"))
                rimg = pkg["roughness"].repeat(3, 1, 1).clamp(0, 1) * mask
                save_image(rimg, os.path.join(out, "images", f"roughness_{vi:04d}.png"))
                save_image(gt_rough.clamp(0, 1) * mask, os.path.join(out, "images", f"gt_roughness_{vi:04d}.png"))
        n = max(len(rows), 1)
        summary = {"n_views": len(rows), "albedo_rescale": args.albedo_rescale,
                   "psnr_albedo_avg": sum(r["psnr_albedo"] for r in rows) / n,
                   "ssim_albedo_avg": sum(r["ssim_albedo"] for r in rows) / n,
                   "lpips_albedo_avg": sum(r["lpips_albedo"] for r in rows) / n,
                   "psnr_albedo_unaligned_avg": sum(r["psnr_albedo_unaligned"] for r in rows) / n,
                   "ssim_albedo_unaligned_avg": sum(r["ssim_albedo_unaligned"] for r in rows) / n,
                   "lpips_albedo_unaligned_avg": sum(r["lpips_albedo_unaligned"] for r in rows) / n,
                   "mse_roughness_avg": sum(r["mse_roughness"] for r in rows) / n}
        fields = ["view_id", "frame_file_path", "image_name", "psnr_albedo", "ssim_albedo", "lpips_albedo",
                  "psnr_albedo_unaligned", "ssim_albedo_unaligned", "lpips_albedo_unaligned", "mse_roughness", "gt_normal"]
        with open(os.path.join(out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); [w.writerow(r) for r in rows]
        json.dump(summary, open(os.path.join(out, "metrics.json"), "w"), indent=1)
        print("IRGS UNIFIED MATERIAL", summary, flush=True)

    if "relighting" in tasks:
        out = os.path.join(args.output_dir, "relighting"); os.makedirs(out, exist_ok=True)
        if save_set or args.save_all_images:
            os.makedirs(os.path.join(out, "images"), exist_ok=True)
        rows = []; per_env = {}
        pipe.diffuse_sample_num = int(getattr(args, "diffuse_sample_num", 512))
        _relight_light = int(getattr(args, "light_sample_num", 256))
        pipe.light_sample_num = _relight_light if _relight_light > 0 else 256
        transform = torch.tensor(IRGS_ENV_ROTATION, dtype=torch.float32, device="cuda")
        _env_root = getattr(args, "env_root", "")
        for env_name in ["envmap6", "envmap12"]:
            if _env_root:
                env_path = os.path.join(os.path.abspath(_env_root), env_name + ".exr")
            else:
                env_path = os.path.join(os.environ.get("IRGS_ROOT", "."), "assets", "env_map", env_name + ".exr")
            if not os.path.isfile(env_path):
                raise FileNotFoundError("missing relighting environment map: %s (pass --env_root or check $IRGS_ROOT/assets/env_map)" % env_path)
            g.env_map = EnvLight(path=env_path, device="cuda", max_res=1024, activation="none").cuda()
            g.env_map.build_mips(); g.env_map.update_pdf(); g.env_map.set_transform(transform)
            rk = {"pc": g, "pipe": pipe, "bg_color": bg, "training": False, "relight": True, "base_color_scale": scale_eval}
            trows = []
            for vi in tqdm(indices, desc=f"IRGS Relight {env_name}"):
                fr = frames[vi]; base = fr["file_path"].split("/")[-1]
                cam = make_custom_cam(fr, fovx)
                gt_np = load_img_rgb(os.path.join(args.source_path, "test_rli", f"{env_name}_{base}.png"))
                image = torch.from_numpy(gt_np[..., :3]).permute(2, 0, 1).float().cuda()
                mask = torch.from_numpy(gt_np[..., 3:]).permute(2, 0, 1).float().cuda()
                gt_image = image * mask
                with torch.no_grad():
                    pkg = render_ir(viewpoint_camera=cam, **rk)
                    render = pkg["render"] * mask + (1.0 - mask) * 0.0
                    m = metrics_image(render, gt_image)
                row = {"environment": env_name, "view_id": vi, "frame_file_path": fr["file_path"], "image_name": base,
                       "psnr_pbr": m["psnr"], "ssim_pbr": m["ssim"], "lpips_pbr": m["lpips"]}
                try:
                    row.update(highlight_metrics.highlight_diagnostics(render, gt_image, mask[0] > 0.5, prefix="rel_"))
                except Exception as _he:
                    row["rel_highlight_error"] = repr(_he)
                rows.append(row); trows.append(row)
                if args.save_all_images or vi in save_set:
                    save_image(render.clamp(0, 1), os.path.join(out, "images", f"{env_name}_render_{vi:04d}.png"))
                    save_image(gt_image.clamp(0, 1), os.path.join(out, "images", f"{env_name}_gt_{vi:04d}.png"))
            n = max(len(trows), 1)
            per_env[env_name] = {"n_views": len(trows),
                                 "psnr_pbr": sum(r["psnr_pbr"] for r in trows) / n,
                                 "ssim_pbr": sum(r["ssim_pbr"] for r in trows) / n,
                                 "lpips_pbr": sum(r["lpips_pbr"] for r in trows) / n}
            del g.env_map; torch.cuda.empty_cache()
        summary = dict(per_env)
        summary["psnr_pbr_avg"] = sum(per_env[e]["psnr_pbr"] for e in per_env) / len(per_env)
        summary["ssim_pbr_avg"] = sum(per_env[e]["ssim_pbr"] for e in per_env) / len(per_env)
        summary["lpips_pbr_avg"] = sum(per_env[e]["lpips_pbr"] for e in per_env) / len(per_env)
        _ks2 = []
        for _r in rows:
            for _k in _r:
                if _k not in _ks2: _ks2.append(_k)
        with open(os.path.join(out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_ks2, extrasaction="ignore"); w.writeheader(); [w.writerow(r) for r in rows]
        json.dump(summary, open(os.path.join(out, "metrics.json"), "w"), indent=1)
        print("IRGS UNIFIED RELIGHT", summary, flush=True)

    json.dump({"dataset": "Synthetic4Relight", "scene": os.path.basename(args.source_path.rstrip("/")),
               "method": "IR-HGP", "iteration": loaded_iter, "n_views_evaluated": n_use,
               "n_views_available": len(frames), "tasks": tasks, "albedo_rescale": args.albedo_rescale,
               "diffuse_sample_num": int(getattr(args, "diffuse_sample_num", 512)),
               "light_sample_num": int(getattr(args, "light_sample_num", 256)), "no_lpips": bool(args.no_lpips),
               "env_root": os.path.abspath(getattr(args, "env_root", "")) if getattr(args, "env_root", "") else "",
               "env_rotation": IRGS_ENV_ROTATION},
              open(os.path.join(args.output_dir, "run_manifest.json"), "w"), indent=1)
    print("IRGS UNIFIED DONE", args.output_dir, flush=True)


if __name__ == "__main__":
    main()

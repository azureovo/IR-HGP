#!/usr/bin/env python3
"""Material / lighting diagnostics export (histograms, decomposition maps, energy ratio, luminance).

Outputs histograms (PNG + JSON + CSV), per-view material/direct/indirect/specular maps,
diffuse/specular energy ratio, normal residual angle distribution, foreground luminance stats.
"""
import argparse, csv, json, math, os, sys
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
IRGS_ROOT = os.environ.get("IRGS_ROOT", os.path.join(REPO, "submodules", "IRGS"))
sys.path.insert(0, IRGS_ROOT)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", default=os.environ.get("IRHGP_REPO_ROOT", REPO))
    ap.add_argument("--about_root", default=os.environ.get("IRHGP_ABOUT_ROOT", "data/AboutData"))
    ap.add_argument("--model_dir", default=None)
    ap.add_argument("--iteration", type=int, default=10000)
    ap.add_argument("--source_path", default=None)
    ap.add_argument("--transforms_file", default=None)
    ap.add_argument("--num_views", type=int, default=3)
    ap.add_argument("--num_samples", type=int, default=128)
    ap.add_argument("--out_dir", required=True)
    return ap.parse_args()


def hist_counts(x, bins, lo, hi):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    edges = np.linspace(lo, hi, bins + 1)
    cnt, _ = np.histogram(x, bins=edges)
    return edges, cnt


def save_hist_png(path, series, bins, lo, hi, title, colors):
    W, H = 760, 360; m = 46
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    from PIL import Image, ImageDraw
    im = Image.fromarray(canvas); dr = ImageDraw.Draw(im)
    dr.text((m, 6), title, fill=(0, 0, 0))
    maxc = 1
    allh = []
    for name, x in series:
        e, c = hist_counts(x, bins, lo, hi); allh.append((name, e, c)); maxc = max(maxc, int(c.max()))
    for si, (name, e, c) in enumerate(allh):
        col = colors[si % len(colors)]
        pts = []
        for i, v in enumerate(c):
            x0 = m + int((e[i] - lo) / max(hi - lo, 1e-9) * (W - m - 12))
            x1 = m + int((e[i + 1] - lo) / max(hi - lo, 1e-9) * (W - m - 12))
            y0 = H - m - int(v / maxc * (H - m - 30))
            pts.append((x0, y0, x1))
        for x0, y0, x1 in pts:
            dr.line([(x0, y0), (x1, y0)], fill=col, width=2)
        dr.text((m + 10 + si * 170, 22), name, fill=col)
    dr.line([(m, H - m), (W - 12, H - m)], fill=(0, 0, 0))
    im.save(path)


def main():
    a = parse_args()
    ROOT = os.path.abspath(a.repo_root)
    if not a.model_dir or not a.source_path:
        raise SystemExit("--model_dir and --source_path are required")
    md = os.path.abspath(a.model_dir)
    src = os.path.abspath(a.source_path)
    tf = os.path.abspath(a.transforms_file or os.path.join(src, "transforms_test.json"))
    out_dir = os.path.abspath(a.out_dir); os.makedirs(out_dir, exist_ok=True)
    os.chdir(IRGS_ROOT)
    torch.manual_seed(0); np.random.seed(0)
    from utils.general_utils import safe_state, build_rotation
    safe_state(True)
    from scene.gaussian_model import GaussianModel
    from irhgp.scene.camera import load_cameras_from_transforms
    from irhgp.visibility.bvh import build_bvh_safe
    from irhgp.visibility.hvd import HVDMeshManager
    from irhgp.visibility.hybrid import HybridVisibility
    from irhgp.gaussian_renderer.renderer import render_scene
    from irhgp.materials.brdf import linear_to_srgb
    from irhgp.training.evaluator import _metrics
    from PIL import Image, ImageDraw

    ply = os.path.join(md, "point_cloud", f"iteration_{a.iteration}", "point_cloud.ply")
    g = GaussianModel(3); g.load_ply(ply)
    nr_path = os.path.join(os.path.dirname(ply), "normal_res.pt")
    nr = torch.load(nr_path, map_location="cuda", weights_only=False) if os.path.exists(nr_path) else None
    if nr is not None:
        g._normal_res = torch.nn.Parameter(torch.as_tensor(nr["normal_res"], device="cuda", dtype=torch.float32), requires_grad=False)
        g._normal_res_max = float(nr.get("normal_res_max", 0.035)); g._normal_res_mode = str(nr.get("normal_res_mode", "tanh"))
    me_path = os.path.join(os.path.dirname(ply), "materials_extra.pt")
    if os.path.exists(me_path):
        me = torch.load(me_path, map_location="cuda", weights_only=False)
        if me.get("coat_weight") is not None:
            g._coat_weight = torch.nn.Parameter(torch.as_tensor(me["coat_weight"], device="cuda", dtype=torch.float32), requires_grad=False)
            g._coat_rough = torch.nn.Parameter(torch.as_tensor(me["coat_rough"], device="cuda", dtype=torch.float32), requires_grad=False)
    try:
        g.env_map.update_pdf(); g.env_map.build_mips()
    except Exception:
        pass
    build_bvh_safe(g)
    hm = HVDMeshManager(out_dir=os.path.join(md, "hvd"))
    hv = HybridVisibility(manager=hm, enabled=True, mode="hybrid") if hm.load_latest() else None
    ds = SimpleNamespace(resolution=-1, white_background=False, sh_degree=3)
    cams = load_cameras_from_transforms(src, tf, ds, max_views=a.num_views)
    xyz = g.get_xyz.detach(); scene_scale = float((torch.quantile(xyz, 0.99, dim=0) - torch.quantile(xyz, 0.01, dim=0)).norm().item())
    pipe = SimpleNamespace(depth_ratio=0.0, debug=False, diffuse_sample_num=0, light_sample_num=0,
                           specular_sample_num=0, light_t_min=0.05, wo_indirect=False, wo_indirect_relight=False, detach_indirect=False)
    cfg = SimpleNamespace(num_samples=a.num_samples, sampling_fractions=[0.3, 0.4, 0.3], train_pixels=0,
                          chunk_pixels=2048, patch_samples=32, patch_size=64, stratified=False,
                          hybrid_vis=hv, scene_scale=scene_scale, track_vis=False, indirect_mode="irgs",
                          sh_indirect=None, physical_indirect_blend=0.0, return_ind_components=False,
                          hybrid_blend=1.0, material_gate_sampling=False, active_sampling_fractions=None,
                          highlight_sampling=False)
    bg = torch.zeros(3, device="cuda")

    # per-Gaussian distributions
    metal = g.get_metallic.detach().reshape(-1).cpu().numpy()
    rough = g.get_rough.detach().reshape(-1).cpu().numpy()
    base = g.get_base_color.detach().cpu().numpy()  # [N,3]
    # normal residual angle distribution
    if nr is not None:
        R = build_rotation(g._rotation)
        Nn = F.normalize(R[:, :, 2], dim=-1)
        up = torch.where((Nn[:, 0].abs() < 0.9)[:, None],
                         torch.tensor([1., 0., 0.], device="cuda").expand_as(Nn),
                         torch.tensor([0., 1., 0.], device="cuda").expand_as(Nn))
        T1 = F.normalize(torch.cross(Nn, up, dim=-1), dim=-1); T2 = torch.cross(Nn, T1, dim=-1)
        uv = g._normal_res
        nrm = uv.norm(-1, keepdim=True).clamp_min(1e-8)
        ang = g._normal_res_max * torch.tanh(nrm)
        delta = (uv / nrm * ang)[:, 0:1] * T1 + (uv / nrm * ang)[:, 1:2] * T2
        nr_ang = (delta.norm(dim=-1)).detach().cpu().numpy() * 180.0 / math.pi
    else:
        nr_ang = np.zeros(1, dtype=np.float32)
    # render maps / luminance / energy ratios
    views_stats = []; diff_spec_energy = {"diffuse": 0.0, "specular": 0.0}
    for vi, cam in enumerate(cams):
        with torch.no_grad():
            pkg = render_scene(cam, g, pipe, bg, cfg, iteration=-1, training=False, relight=False)
        alpha = pkg["rend_alpha"][0] > 0.5
        mask_gt = cam.mask[0] if cam.mask is not None else alpha
        m = (alpha & mask_gt)
        gt = cam.original_image.cuda().clamp(0, 1)
        pred = pkg["render"].clamp(0, 1)
        lw = torch.tensor([0.2126, 0.7152, 0.0722], device="cuda")
        gt_lum = (gt.permute(1, 2, 0).clamp(0, 1) * lw).sum(-1)
        pr_lum = (pred.permute(1, 2, 0) * lw).sum(-1)
        diff = pkg["diffuse_map"].clamp_min(0); spec = pkg["specular_map"].clamp_min(0)
        d_en = float(((diff * lw[:, None, None]).sum(0))[m].sum().item()) if m.any() else 0.0
        s_en = float(((spec * lw[:, None, None]).sum(0))[m].sum().item()) if m.any() else 0.0
        diff_spec_energy["diffuse"] += d_en; diff_spec_energy["specular"] += s_en
        def stats(x):
            v = x[m].detach().cpu().numpy() if m.any() else np.array([0.0])
            return {"mean": float(v.mean()), "median": float(np.median(v)), "std": float(v.std()),
                    "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}
        views_stats.append({"view": vi, "gt_lum": stats(gt_lum), "pred_lum": stats(pr_lum),
                            "fg_pixels": int(m.sum().item())})
        # save maps for first view
        if vi == 0:
            def save_map(name, t):
                arr = (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                Image.fromarray(arr).save(os.path.join(out_dir, f"map_view0_{name}.png"))
            save_map("albedo", linear_to_srgb(pkg["base_color_linear_map"].clamp_min(0)).clamp(0, 1))
            save_map("roughness", pkg["roughness_map"].repeat(3, 1, 1))
            save_map("metallic", pkg["metallic_map"].repeat(3, 1, 1))
            save_map("normal", pkg["normal_map"].permute(2, 0, 1) * 0.5 + 0.5)
            save_map("direct", linear_to_srgb(pkg["direct_map"].clamp_min(0)).clamp(0, 1))
            save_map("indirect", linear_to_srgb(pkg["indirect_map"].clamp_min(0)).clamp(0, 1))
            save_map("diffuse", linear_to_srgb(diff).clamp(0, 1))
            save_map("specular", linear_to_srgb(spec).clamp(0, 1))
            save_map("coat_weight", pkg["coat_weight_map"].repeat(3, 1, 1))
            save_map("coat_roughness", pkg["coat_rough_map"].repeat(3, 1, 1))

    bins = 40
    hist = {}
    hist["metallic"] = hist_counts(metal, bins, 0, 1)
    hist["roughness"] = hist_counts(rough, bins, 0, 1)
    for ci, cn in enumerate(["R", "G", "B"]):
        hist[f"albedo_{cn}"] = hist_counts(base[:, ci], bins, 0, 1)
    hist["normal_res_deg"] = hist_counts(nr_ang, bins, 0, max(5.0, float(np.max(nr_ang)) + 1e-3))
    coat_w = torch.sigmoid(getattr(g, "_coat_weight", torch.full((metal.size, 1), -20.0, device="cuda"))).detach().reshape(-1).cpu().numpy()
    coat_r = torch.sigmoid(getattr(g, "_coat_rough", torch.full((metal.size, 1), -2.0, device="cuda"))).detach().reshape(-1).cpu().numpy()
    hist["coat_weight"] = hist_counts(coat_w, bins, 0, 1)
    hist["coat_roughness"] = hist_counts(coat_r, bins, 0, 1)
    save_hist_png(os.path.join(out_dir, "hist_metallic.png"), [("metallic", metal)], bins, 0, 1, "Metallic histogram (per Gaussian)", [(30, 90, 200)])
    save_hist_png(os.path.join(out_dir, "hist_roughness.png"), [("roughness", rough)], bins, 0, 1, "Roughness histogram (per Gaussian)", [(200, 80, 30)])
    save_hist_png(os.path.join(out_dir, "hist_albedo_rgb.png"),
                  [("R", base[:, 0]), ("G", base[:, 1]), ("B", base[:, 2])], bins, 0, 1, "Albedo RGB distribution (per Gaussian)", [(220, 40, 40), (40, 170, 60), (40, 80, 220)])
    save_hist_png(os.path.join(out_dir, "hist_normal_residual_deg.png"), [("|delta_N| deg", nr_ang)], bins, 0, max(5.0, float(np.max(nr_ang)) + 1e-3), "Shading normal residual angle (deg)", [(120, 60, 180)])
    cat = (diff_spec_energy["diffuse"] + diff_spec_energy["specular"])
    ratio = diff_spec_energy["diffuse"] / max(diff_spec_energy["specular"], 1e-9)
    diag = {
        "model_dir": md, "iteration": a.iteration,
        "n_gaussians": int(metal.size),
        "metallic": {"mean": float(metal.mean()), "median": float(np.median(metal)), "p10": float(np.percentile(metal, 10)), "p90": float(np.percentile(metal, 90))},
        "roughness": {"mean": float(rough.mean()), "median": float(np.median(rough)), "p10": float(np.percentile(rough, 10)), "p90": float(np.percentile(rough, 90))},
        "albedo_rgb": [{"channel": cn, "mean": float(base[:, i].mean()), "std": float(base[:, i].std()),
                        "p10": float(np.percentile(base[:, i], 10)), "p50": float(np.percentile(base[:, i], 50)), "p90": float(np.percentile(base[:, i], 90))}
                       for i, cn in enumerate(["R", "G", "B"])],
        "normal_residual_deg": {"mean": float(nr_ang.mean()), "median": float(np.median(nr_ang)), "p90": float(np.percentile(nr_ang, 90)), "max": float(nr_ang.max())},
        "diffuse_specular_energy": {"diffuse": diff_spec_energy["diffuse"], "specular": diff_spec_energy["specular"],
                                    "ratio_diff_over_spec": ratio, "specular_fraction": diff_spec_energy["specular"] / max(cat, 1e-9)},
        "foreground_luminance": views_stats,
        "histograms": {k: {"edges": v[0].tolist(), "counts": v[1].tolist()} for k, v in hist.items()},
        "clearcoat": {"weight_mean": float(coat_w.mean()), "weight_median": float(np.median(coat_w)),
                      "frac_gt_0.05": float((coat_w > 0.05).mean()), "roughness_mean": float(coat_r.mean())},
        "maps_saved": ["albedo", "roughness", "metallic", "normal", "direct", "indirect", "diffuse", "specular", "coat_weight", "coat_roughness"],
    }
    json.dump(diag, open(os.path.join(out_dir, "material_diagnostics.json"), "w"), indent=1)
    with open(os.path.join(out_dir, "material_histograms.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hist", "bin_left", "bin_right", "count"])
        for k, (e, c) in hist.items():
            for i, v in enumerate(c):
                w.writerow([k, float(e[i]), float(e[i + 1]), int(v)])
    print(json.dumps({k: diag[k] for k in ("n_gaussians", "metallic", "roughness", "normal_residual_deg", "diffuse_specular_energy")}, indent=1))
    print(f"[mat-diag] done -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

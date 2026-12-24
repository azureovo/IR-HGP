#!/usr/bin/env python3
"""Final IR-HGP fair evaluation: per object, NVS + multiple unseen lights, 128/256 samples.

Compares official IRGS A vs IR-HGP Full at matched budget (default 10k, 20 test views).
Outputs per-view/all metrics CSV, summary JSON, comparison panels for 6 fixed views at budget 128,
and runtime/peak-memory/FPS JSON. Uses identical test cameras and light pairings for both models.
No test GT is used for training or model selection (evaluation only).
"""
import argparse, csv, json, os, sys, time
from types import SimpleNamespace
import numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
IRGS_ROOT = os.environ.get("IRGS_ROOT", os.path.join(REPO, "submodules", "IRGS"))
sys.path.insert(0, IRGS_ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", default=os.environ.get("IRHGP_REPO_ROOT", REPO))
    ap.add_argument("--about_root", default=os.environ.get("IRHGP_ABOUT_ROOT", "data/AboutData"))
    ap.add_argument("--env_dir", default=os.environ.get("IRHGP_ENV_DIR", "data/Environment_Maps"))
    ap.add_argument("--splits_root", default=None)
    ap.add_argument("--a_root_template", default=None)
    ap.add_argument("--b_root_template", default=None)
    ap.add_argument("--objects", nargs="+", default=["ficus", "musclecar", "toaster", "helmet"])
    ap.add_argument("--lights", nargs="+", default=["courtyard", "forest", "snow", "sunset"])
    ap.add_argument("--budgets", nargs="+", type=int, default=[128, 256])
    ap.add_argument("--num_views", type=int, default=20)
    ap.add_argument("--a_iter", type=int, default=10000)
    ap.add_argument("--b_iter", type=int, default=10000)
    ap.add_argument("--chunk_pixels", type=int, default=2048)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--a_metrics_csv", default=None, help="optional saved IRGS A metrics CSV (same protocol) to avoid re-rendering A on all views")
    ap.add_argument("--save_panels", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    REPO_ABS = os.path.abspath(a.repo_root); out_dir = os.path.abspath(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    splits_root = os.path.abspath(a.splits_root or os.path.join(REPO_ABS, "data_splits"))
    os.chdir(IRGS_ROOT); torch.manual_seed(a.seed); np.random.seed(a.seed)
    from utils.general_utils import safe_state
    safe_state(True)
    from scene.gaussian_model import GaussianModel
    from scene.light import EnvLight
    from irhgp.scene.camera import load_cameras_from_transforms
    from irhgp.visibility.bvh import build_bvh_safe
    from irhgp.visibility.hvd import HVDMeshManager
    from irhgp.visibility.hybrid import HybridVisibility
    from irhgp.gaussian_renderer.renderer import render_scene
    from irhgp.gaussian_renderer.baseline import render_irhgp
    from irhgp.training.evaluator import _metrics
    from lpipsPyTorch.modules.lpips import LPIPS
    from PIL import Image, ImageDraw
    lpips_fn = LPIPS("vgg", "0.1").cuda().eval()
    for p in lpips_fn.parameters(): p.requires_grad_(False)
    T_gt = torch.tensor([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]], device="cuda")
    bg = torch.zeros(3, device="cuda")
    ds = SimpleNamespace(resolution=-1, white_background=False, sh_degree=3)

    def load_gauss(md, it):
        ply = os.path.join(md, "point_cloud", f"iteration_{it}", "point_cloud.ply")
        g = GaussianModel(3); g.load_ply(ply)
        nrf = os.path.join(os.path.dirname(ply), "normal_res.pt")
        if os.path.exists(nrf):
            d = torch.load(nrf, map_location="cuda", weights_only=False)
            g._normal_res = torch.nn.Parameter(torch.as_tensor(d["normal_res"], device="cuda", dtype=torch.float32), requires_grad=False)
            g._normal_res_max = float(d.get("normal_res_max", 0.0436))
            g._normal_res_mode = str(d.get("normal_res_mode", "tanh"))
        mef = os.path.join(os.path.dirname(ply), "materials_extra.pt")
        if os.path.exists(mef):
            me = torch.load(mef, map_location="cuda", weights_only=False)
            if me.get("coat_weight") is not None:
                g._coat_weight = torch.nn.Parameter(torch.as_tensor(me["coat_weight"], device="cuda", dtype=torch.float32), requires_grad=False)
                g._coat_rough = torch.nn.Parameter(torch.as_tensor(me["coat_rough"], device="cuda", dtype=torch.float32), requires_grad=False)
        g.env_map.update_pdf(); g.env_map.build_mips()
        return g

    def to_pil(t):
        arr = (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(arr)

    rows = []; summary = {}; runtime = {}
    a_saved = {}
    if a.a_metrics_csv and os.path.exists(a.a_metrics_csv):
        for r in csv.DictReader(open(a.a_metrics_csv)):
            if r.get("method") == "IRGS":
                key = (r["object"], str(r["budget"]), r["protocol"], r["light"], str(r["view"]))
                a_saved[key] = {k: float(r[k]) for k in ("psnr", "ssim", "lpips", "fg_psnr", "fg_mae", "highlight_mae") if r.get(k) not in ("", None)}
        print(f"[eval] loaded {len(a_saved)} saved IRGS metric rows from {a.a_metrics_csv}", flush=True)
    pipeA = SimpleNamespace(depth_ratio=0.0, debug=False, diffuse_sample_num=128, light_sample_num=0,
                            specular_sample_num=0, light_t_min=0.05, wo_indirect=False, wo_indirect_relight=False, detach_indirect=False)
    pipe2 = SimpleNamespace(depth_ratio=0.0, debug=False, diffuse_sample_num=0, light_sample_num=0,
                            specular_sample_num=0, light_t_min=0.05, wo_indirect=False, wo_indirect_relight=False, detach_indirect=False)
    for obj in a.objects:
        split = os.path.join(splits_root, f"{obj}_relight", "fireplace")
        amd = a.a_root_template.format(obj=obj) if a.a_root_template else os.path.join(REPO_ABS, "outputs", obj, "A_irgs_irgs10k")
        bmd = a.b_root_template.format(obj=obj) if a.b_root_template else os.path.join(REPO_ABS, "outputs", obj, "irhgp_10k")
        if not os.path.exists(os.path.join(amd, "point_cloud", f"iteration_{a.a_iter}", "point_cloud.ply")):
            print("[eval41] skip missing A", obj, amd, flush=True); continue
        if not os.path.exists(os.path.join(bmd, "point_cloud", f"iteration_{a.b_iter}", "point_cloud.ply")):
            print("[eval41] skip missing B", obj, bmd, flush=True); continue
        t_obj = time.time()
        gA = load_gauss(amd, a.a_iter); build_bvh_safe(gA)
        gB = load_gauss(bmd, a.b_iter); build_bvh_safe(gB)
        hm = HVDMeshManager(out_dir=os.path.join(bmd, "hvd"))
        hvB = HybridVisibility(manager=hm, enabled=True, mode="hybrid") if hm.load_latest() else None
        xyz = gB.get_xyz.detach(); ss = float((torch.quantile(xyz, 0.99, 0) - torch.quantile(xyz, 0.01, 0)).norm().item())
        test_json = os.path.join(split, "transforms_test.json")
        tfs = json.load(open(test_json)); frames_all = tfs["frames"]
        idxs = np.linspace(0, len(frames_all) - 1, a.num_views).round().astype(int).tolist()
        sel_frames = [frames_all[i] for i in idxs]
        sel_ids = [int(frames_all[i].get("frame_idx", i)) for i in idxs]
        tmp = os.path.join(out_dir, f"_{obj}_nvs_frames.json")
        json.dump({"camera_angle_x": tfs.get("camera_angle_x"), "frames": sel_frames}, open(tmp, "w"))
        cams_nvs = load_cameras_from_transforms(split, tmp, ds, max_views=0)
        # prepare relight cameras once per light
        cams_by_light = {}
        for lt in a.lights:
            lsrc = os.path.join(a.about_root, f"{obj}_relight", lt)
            ltf_p = os.path.join(lsrc, "transforms_test.json")
            ltf = json.load(open(ltf_p)); lf = ltf["frames"]
            lby = {int(x.get("frame_idx", i)): x for i, x in enumerate(lf)}
            use_by = all(("frame_idx" in x) for x in lf)
            lsel = [lby.get(i, lf[k]) for k, i in enumerate(sel_ids)] if use_by else [lf[i] for i in idxs]
            tmp_l = os.path.join(out_dir, f"_{obj}_{lt}_frames.json")
            json.dump({"camera_angle_x": ltf.get("camera_angle_x"), "frames": lsel}, open(tmp_l, "w"))
            cams_by_light[lt] = load_cameras_from_transforms(lsrc, tmp_l, ds, max_views=0)
        protos = [("nvs", "fireplace")] + [("relight", lt) for lt in a.lights]
        panel_pos = sorted(set(np.linspace(0, a.num_views - 1, 6).round().astype(int).tolist())) if a.num_views >= 6 else list(range(a.num_views))
        obj_rows = []
        for budget in a.budgets:
            pipeA.diffuse_sample_num = budget
            torch.cuda.reset_peak_memory_stats()
            t_budget = time.time(); render_time = 0.0; n_renders = 0
            for proto, light in protos:
                cams = cams_nvs if proto == "nvs" else cams_by_light[light]
                env = None
                if proto == "relight":
                    env = EnvLight(path=os.path.join(a.env_dir, f"{light}.hdr"), device="cuda", max_res=256, activation="none", init_value=1.0).cuda()
                    env.set_transform(T_gt.to("cuda")); env.build_mips(); env.update_pdf(); env._pdf_dirty = False
                    pipeA.diffuse_sample_num = budget
                cfgB = SimpleNamespace(num_samples=budget, sampling_fractions=[0.3, 0.4, 0.3], train_pixels=0,
                                       chunk_pixels=a.chunk_pixels, patch_samples=32, patch_size=64, stratified=True,
                                       hybrid_vis=hvB, scene_scale=ss, track_vis=False, indirect_mode="irgs",
                                       sh_indirect=None, physical_indirect_blend=0.0, return_ind_components=False,
                                       hybrid_blend=1.0, material_gate_sampling=False, active_sampling_fractions=None)
                cfgA = SimpleNamespace(use_hvd=False, hvd_manager=None, indirect_mode="irgs", sh_indirect=None, train_ray=False, trace_num_rays=0)
                panel_imgs = []
                for vi, cam in enumerate(cams):
                    gt = cam.original_image.cuda().clamp(0, 1)
                    mk = cam.mask[0] if getattr(cam, "mask", None) is not None else None
                    skey = (obj, str(budget), proto, light, str(vi))
                    needA = (skey not in a_saved) or (a.save_panels and budget == 128 and vi in panel_pos)
                    with torch.no_grad():
                        tr0 = time.time()
                        if proto == "relight":
                            oB = render_scene(cam, gB, pipe2, bg, cfgB, iteration=-1, training=False, relight=True, env_override=env)["render"].clamp(0, 1)
                            oA = render_irhgp(cam, gA, pipeA, bg, cfgA, iteration=-1, training=False, relight=True, env_override=env)["render"].clamp(0, 1) if needA else None
                        else:
                            oB = render_scene(cam, gB, pipe2, bg, cfgB, iteration=-1, training=False, relight=False)["render"].clamp(0, 1)
                            oA = render_irhgp(cam, gA, pipeA, bg, cfgA, iteration=-1, training=False, relight=False)["render"].clamp(0, 1) if needA else None
                        render_time += time.time() - tr0; n_renders += (2 if needA else 1)
                    mA = a_saved.get(skey) if skey in a_saved else _metrics(oA, gt, mk, lpips_fn)
                    mB = _metrics(oB, gt, mk, lpips_fn)
                    for name, m in (("IRGS", mA), ("IR-HGP", mB)):
                        r = {"object": obj, "method": name, "budget": budget, "protocol": proto, "light": light,
                             "view": vi, "frame_idx": sel_ids[vi], "image_name": cam.image_name}
                        for k in ("psnr", "ssim", "lpips", "fg_psnr", "fg_mae", "highlight_mae"):
                            r[k] = float(m[k]) if m.get(k) is not None else float("nan")
                        rows.append(r); obj_rows.append(r)
                    if a.save_panels and budget == 128 and vi in panel_pos:
                        imd = os.path.join(out_dir, "images", obj, f"{proto}_{light}")
                        os.makedirs(imd, exist_ok=True)
                        to_pil(gt).save(os.path.join(imd, f"v{vi:02d}_gt.png"))
                        to_pil(oA).save(os.path.join(imd, f"v{vi:02d}_IRGS.png"))
                        to_pil(oB).save(os.path.join(imd, f"v{vi:02d}_IRHGP.png"))
                        panel_imgs.append((vi, to_pil(gt), to_pil(oA), to_pil(oB), mA, mB))
                if a.save_panels and budget == 128 and panel_imgs:
                    tile = 300; head = 26; left = 46
                    cv = Image.new("RGB", (left + 3 * tile, head + len(panel_imgs) * tile), (0, 0, 0)); dr = ImageDraw.Draw(cv)
                    for c, lab in enumerate(["GT", "IRGS", "IR-HGP"]):
                        dr.text((left + c * tile + 6, 6), lab, fill=(255, 255, 255))
                    for rr, (vi, gt_i, a_i, b_i, mA, mB) in enumerate(panel_imgs):
                        dr.text((2, head + rr * tile + 6), f"v{vi}", fill=(255, 255, 255))
                        for c, im in enumerate((gt_i, a_i, b_i)):
                            cv.paste(im.resize((tile, tile), Image.LANCZOS), (left + c * tile, head + rr * tile))
                    cv.save(os.path.join(out_dir, f"{obj}_{proto}_{light}_comparison.png"))
                for name in ("IRGS", "IR-HGP"):
                    sub = [r for r in obj_rows if r["method"] == name and r["budget"] == budget and r["protocol"] == proto and r["light"] == light]
                    agg = {"object": obj, "method": name, "budget": budget, "protocol": proto, "light": light, "view": "ALL", "n_views": len(sub)}
                    for k in ("psnr", "ssim", "lpips", "fg_psnr", "fg_mae", "highlight_mae"):
                        vals = [r[k] for r in sub if np.isfinite(r[k])]
                        agg[k] = float(np.mean(vals)) if vals else float("nan")
                    rows.append(agg)
            runtime[f"{obj}_{budget}"] = {"wall_time_s": time.time() - t_budget, "render_time_s": render_time,
                                          "n_renders": n_renders, "fps_pair": n_renders / max(render_time, 1e-6),
                                          "peak_alloc_gb": float(torch.cuda.max_memory_allocated() / 1e9),
                                          "peak_reserved_gb": float(torch.cuda.max_memory_reserved() / 1e9)}
            summary.setdefault(obj, {})
            for name in ("IRGS", "IR-HGP"):
                nvs = [r for r in rows if r["object"] == obj and r["method"] == name and r["budget"] == budget and r["protocol"] == "nvs" and r["view"] == "ALL"]
                rls = [r for r in rows if r["object"] == obj and r["method"] == name and r["budget"] == budget and r["protocol"] == "relight" and r["view"] == "ALL"]
                d = {"nvs": nvs[0] if nvs else None, "relights": {r["light"]: r for r in rls}}
                if nvs and rls:
                    c = {"object": obj, "method": name, "budget": budget, "protocol": "composite", "light": "mean", "view": "ALL"}
                    for k in ("psnr", "ssim", "lpips", "fg_psnr", "fg_mae", "highlight_mae"):
                        rl_mean = float(np.mean([r[k] for r in rls]))
                        c[k] = 0.5 * nvs[0][k] + 0.5 * rl_mean
                    c["relight_mean_psnr"] = float(np.mean([r["psnr"] for r in rls]))
                    c["relight_mean_ssim"] = float(np.mean([r["ssim"] for r in rls]))
                    c["relight_mean_lpips"] = float(np.mean([r["lpips"] for r in rls]))
                    rows.append(c); d["composite"] = c
                summary[obj][f"{name}_{budget}"] = d
        summary[obj]["_meta"] = {"split": split, "a_model": amd, "b_model": bmd, "total_time_s": time.time() - t_obj}
        print(f"[eval41] {obj} done in {time.time()-t_obj:.1f}s rows={len(obj_rows)}", flush=True)
    fields = ["object", "method", "budget", "protocol", "light", "view", "frame_idx", "image_name",
              "n_views", "psnr", "ssim", "lpips", "fg_psnr", "fg_mae", "highlight_mae",
              "relight_mean_psnr", "relight_mean_ssim", "relight_mean_lpips"]
    with open(os.path.join(out_dir, "all_metrics_detailed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    with open(os.path.join(out_dir, "07_Quantitative_Results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            if r.get("view") == "ALL":
                w.writerow({k: r.get(k, "") for k in fields})
    macros = {}
    for budget in a.budgets:
        for name in ("IRGS", "IR-HGP"):
            vals = [summary[o][f"{name}_{budget}"]["composite"] for o in summary if summary[o].get(f"{name}_{budget}", {}).get("composite")]
            if vals:
                macros[f"{name}_{budget}"] = {k: float(np.mean([v[k] for v in vals])) for k in ("psnr", "ssim", "lpips", "fg_psnr", "highlight_mae", "relight_mean_psnr", "relight_mean_ssim", "relight_mean_lpips")}
                macros[f"{name}_{budget}"]["n_objects"] = len(vals)
    json.dump({"args": vars(a), "summary": summary, "macro": macros, "runtime": runtime},
              open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    json.dump(runtime, open(os.path.join(out_dir, "runtime.json"), "w"), indent=1)
    print("[eval41] ALL DONE", json.dumps(macros, indent=1)[:1500], flush=True)


if __name__ == "__main__":
    main()

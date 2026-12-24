#!/usr/bin/env python3
"""Render continuous-view and rotating-environment demonstration GIF/MP4 from a trained IR-HGP model."""
import argparse, os, sys, math, json
import numpy as np, torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
IRGS = os.environ.get("IRGS_ROOT", os.path.join(HERE, "submodules", "IRGS")); sys.path.insert(0, IRGS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--source_path", default=None)
    ap.add_argument("--iteration", type=int, default=10000)
    ap.add_argument("--env", required=True, help="HDR environment for rotation relighting video")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_frames", type=int, default=24)
    ap.add_argument("--num_samples", type=int, default=128)
    ap.add_argument("--tile", type=int, default=512)
    a = ap.parse_args()
    from types import SimpleNamespace
    os.chdir(IRGS); torch.manual_seed(0); np.random.seed(0)
    from utils.general_utils import safe_state
    safe_state(True)
    from scene.gaussian_model import GaussianModel
    from scene.light import EnvLight
    from irhgp.scene.camera import load_cameras_from_transforms
    from irhgp.visibility.bvh import build_bvh_safe
    from irhgp.visibility.hvd import HVDMeshManager
    from irhgp.visibility.hybrid import HybridVisibility
    from irhgp.gaussian_renderer.renderer import render_scene
    from irhgp.materials.brdf import linear_to_srgb
    from PIL import Image
    import csv, tempfile
    out = os.path.abspath(a.out_dir); os.makedirs(out, exist_ok=True)
    src = a.source_path or open(os.path.join(a.model_path, "source_path.txt")).read().strip()
    ply = os.path.join(a.model_path, "point_cloud", f"iteration_{a.iteration}", "point_cloud.ply")
    g = GaussianModel(3); g.load_ply(ply)
    for fn, attr in (("normal_res.pt", "nr"), ("materials_extra.pt", "me")):
        p = os.path.join(os.path.dirname(ply), fn)
        if os.path.exists(p):
            d = torch.load(p, map_location="cuda", weights_only=False)
            if fn == "normal_res.pt":
                g._normal_res = torch.nn.Parameter(torch.as_tensor(d["normal_res"], device="cuda", dtype=torch.float32), requires_grad=False)
                g._normal_res_max = float(d.get("normal_res_max", 0.0436)); g._normal_res_mode = str(d.get("normal_res_mode", "tangent"))
            elif d.get("coat_weight") is not None:
                g._coat_weight = torch.nn.Parameter(torch.as_tensor(d["coat_weight"], device="cuda", dtype=torch.float32), requires_grad=False)
                g._coat_rough = torch.nn.Parameter(torch.as_tensor(d["coat_rough"], device="cuda", dtype=torch.float32), requires_grad=False)
    g.env_map.update_pdf(); g.env_map.build_mips(); build_bvh_safe(g)
    hm = HVDMeshManager(out_dir=os.path.join(a.model_path, "hvd"))
    hv = HybridVisibility(manager=hm, enabled=True, mode="hybrid") if hm.load_latest() else None
    xyz = g.get_xyz.detach(); ss = float((torch.quantile(xyz, 0.99, 0) - torch.quantile(xyz, 0.01, 0)).norm().item())
    ds = SimpleNamespace(resolution=-1, white_background=False, sh_degree=3)
    frames = json.load(open(os.path.join(src, "transforms_test.json")))["frames"]
    idxs = np.linspace(0, len(frames) - 1, a.num_frames).round().astype(int).tolist()
    sel = [frames[i] for i in idxs]
    tmp = os.path.join(out, "_frames.json")
    json.dump({"camera_angle_x": json.load(open(os.path.join(src, "transforms_test.json"))).get("camera_angle_x"), "frames": sel}, open(tmp, "w"))
    cams = load_cameras_from_transforms(src, tmp, ds, max_views=0)
    pipe = SimpleNamespace(depth_ratio=0.0, debug=False, diffuse_sample_num=0, light_sample_num=0,
                           specular_sample_num=0, light_t_min=0.05, wo_indirect=False, wo_indirect_relight=False, detach_indirect=False)
    cfg = SimpleNamespace(num_samples=a.num_samples, sampling_fractions=[0.3, 0.4, 0.3], train_pixels=0,
                          chunk_pixels=2048, patch_samples=32, patch_size=64, stratified=False,
                          hybrid_vis=hv, scene_scale=ss, track_vis=False, indirect_mode="irgs", sh_indirect=None,
                          physical_indirect_blend=0.0, return_ind_components=False, hybrid_blend=1.0,
                          material_gate_sampling=False, active_sampling_fractions=None, highlight_sampling=False)
    bg = torch.zeros(3, device="cuda")
    def to_img(t):
        arr = (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(arr)
    def env_bg(cam, env_obj):
        e = env_obj(cam.rays_d_hw, mode="pure_env").permute(2, 0, 1)
        return linear_to_srgb(e.clamp_min(0)).clamp(0, 1)
    def save_video(frames, gif_path, mp4_path):
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=150, loop=0)
        try:
            import imageio
            imageio.mimsave(mp4_path, [np.asarray(im) for im in frames], fps=8)
        except Exception as e:
            try:
                import subprocess
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", gif_path, "-movflags", "faststart",
                                "-pix_fmt", "yuv420p", "-vf", "fps=8,scale=trunc(iw/2)*2:trunc(ih/2)*2", mp4_path], check=True)
            except Exception as e2:
                print("[video] mp4 skipped:", repr(e), repr(e2))
    # continuous view GIF/MP4
    vframes = []
    for vi, cam in enumerate(cams):
        with torch.no_grad():
            pkg = render_scene(cam, g, pipe, bg, cfg, iteration=-1, training=False, relight=False)
            rgb = pkg["render"].clamp(0, 1) * pkg["rend_alpha"] + env_bg(cam, g.env_map) * (1 - pkg["rend_alpha"])
        vframes.append(to_img(rgb).resize((a.tile, a.tile), Image.LANCZOS))
        print(f"[video] view {vi+1}/{len(cams)}", flush=True)
    save_video(vframes, os.path.join(out, "continuous_view.gif"), os.path.join(out, "continuous_view.mp4"))
    # rotating environment GIF/MP4
    T_gt = torch.tensor([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]], device="cuda")
    env = EnvLight(path=os.path.abspath(a.env), device="cuda", max_res=256, activation="none", init_value=1.0).cuda()
    cam = cams[len(cams) // 2]
    rframes = []
    for fi in range(a.num_frames):
        th = 2.0 * math.pi * fi / a.num_frames
        Ry = torch.tensor([[math.cos(th), 0., math.sin(th)], [0., 1., 0.], [-math.sin(th), 0., math.cos(th)]], device="cuda")
        env.set_transform(Ry @ T_gt); env.build_mips(); env.update_pdf(); env._pdf_dirty = False
        with torch.no_grad():
            pkg = render_scene(cam, g, pipe, bg, cfg, iteration=-1, training=False, relight=True, env_override=env)
            rgb = pkg["render"].clamp(0, 1) * pkg["rend_alpha"] + env_bg(cam, env) * (1 - pkg["rend_alpha"])
        rframes.append(to_img(rgb).resize((a.tile, a.tile), Image.LANCZOS))
        print(f"[video] env {fi+1}/{a.num_frames}", flush=True)
    save_video(rframes, os.path.join(out, "rotating_relight.gif"), os.path.join(out, "rotating_relight.mp4"))
    json.dump({"model_path": a.model_path, "source_path": src, "env": os.path.abspath(a.env), "frames": a.num_frames,
               "tile": a.tile, "samples": a.num_samples}, open(os.path.join(out, "video_meta.json"), "w"), indent=1)
    print("[video] done ->", out)

if __name__ == "__main__":
    main()

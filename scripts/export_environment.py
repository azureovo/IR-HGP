#!/usr/bin/env python3
"""Export per-object environment recovery panels (Prior | GT diagnostic | IRGS | IR-HGP) and metrics."""
import argparse, csv, json, os, sys
import numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
IRGS = os.environ.get("IRGS_ROOT", os.path.join(REPO, "submodules", "IRGS"))
sys.path.insert(0, IRGS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", default=os.environ.get("IRHGP_REPO_ROOT", REPO))
    ap.add_argument("--env_dir", required=True)
    ap.add_argument("--prior_dir", required=True)
    ap.add_argument("--objects", nargs="+", default=["ficus", "musclecar", "toaster", "helmet"])
    ap.add_argument("--a_root_template", default="{repo}/outputs/{obj}/A_irgs_irgs10k")
    ap.add_argument("--b_root_template", default="{repo}/outputs/{obj}/irhgp_10k")
    ap.add_argument("--iteration", type=int, default=10000)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    ROOT = os.path.abspath(a.repo_root); out = os.path.abspath(a.out_dir); os.makedirs(out, exist_ok=True)
    os.chdir(IRGS); torch.manual_seed(0); np.random.seed(0)
    from utils.general_utils import safe_state
    safe_state(True)
    from scene.gaussian_model import GaussianModel
    from scene.light import EnvLight
    from irhgp.materials.brdf import linear_to_srgb
    from irhgp.scene.conventions import canonical_directions
    from irhgp.training.evaluator import _env_quality, _make_env_override, _load_transform
    from irhgp.illumination import public_prior as pp
    from PIL import Image, ImageDraw
    T_gt = torch.tensor([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]], device="cuda")
    Hp = 64; dirs = canonical_directions(Hp, 2 * Hp, device="cuda")

    def env_prev(env):
        with torch.no_grad():
            e = env(dirs.reshape(-1, 3), mode="pure_env").reshape(Hp, 2 * Hp, 3).clamp_min(0)
            return linear_to_srgb(e / (1.0 + e)).permute(2, 0, 1).clamp(0, 1)

    def prev_from_pano(pano):
        with torch.no_grad():
            e = pp.sample(pano, dirs.reshape(-1, 3)).reshape(Hp, 2 * Hp, 3).clamp_min(0)
            return linear_to_srgb(e / (1.0 + e)).permute(2, 0, 1).clamp(0, 1)

    def to_pil(t):
        arr = (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(arr)

    rows = []; all_rows = []
    gt_env = _make_env_override(os.path.join(a.env_dir, "fireplace.hdr"), 1.0, _load_transform(str(T_gt.tolist()).replace(" ", "")), 256)
    for obj in a.objects:
        amd = a.a_root_template.format(repo=ROOT, obj=obj)
        bmd = a.b_root_template.format(repo=ROOT, obj=obj)
        prior_p = os.path.join(a.prior_dir, f"prior_luxdit_{obj}_fireplace.npz")
        if not os.path.exists(prior_p):
            print("warning: prior panorama not found for", obj, prior_p)
        if not (os.path.exists(os.path.join(amd, "point_cloud", f"iteration_{a.iteration}", "point_cloud.ply")) and
                os.path.exists(os.path.join(bmd, "point_cloud", f"iteration_{a.iteration}", "point_cloud.ply"))):
            print("skip", obj); continue
        gA = GaussianModel(3); gA.load_ply(os.path.join(amd, "point_cloud", f"iteration_{a.iteration}", "point_cloud.ply"))
        plyB = os.path.join(bmd, "point_cloud", f"iteration_{a.iteration}", "point_cloud.ply")
        gB = GaussianModel(3); gB.load_ply(plyB)
        me_path = os.path.join(os.path.dirname(plyB), "materials_extra.pt")
        if os.path.exists(me_path):
            me = torch.load(me_path, map_location="cuda", weights_only=False)
            if me.get("coat_weight") is not None:
                gB._coat_weight = torch.nn.Parameter(torch.as_tensor(me["coat_weight"], device="cuda", dtype=torch.float32), requires_grad=False)
                gB._coat_rough = torch.nn.Parameter(torch.as_tensor(me["coat_rough"], device="cuda", dtype=torch.float32), requires_grad=False)
        for g in (gA, gB):
            g.env_map.update_pdf(); g.env_map.build_mips()
        z = np.load(prior_p); pano = torch.from_numpy(np.asarray(z["env"], dtype=np.float32)).cuda()
        tiles = [("LuxDiT public prior (confidence-fused)", prev_from_pano(pano)), ("GT fireplace (diagnostic only)", env_prev(gt_env)),
                 ("IRGS A", env_prev(gA.env_map)), ("IR-HGP", env_prev(gB.env_map))]
        qA = _env_quality(gA.env_map, gt_env, H=64); qB = _env_quality(gB.env_map, gt_env, H=64)
        rows.append({"object": obj, "method": "IRGS_A", **qA}); rows.append({"object": obj, "method": "IR-HGP", **qB})
        tw, th, hd = 384, 192, 22
        im = Image.new("RGB", (4 * tw, hd + th), (0, 0, 0)); dr = ImageDraw.Draw(im)
        for c, (lab, t) in enumerate(tiles):
            dr.text((c * tw + 4, 5), f"{obj} | {lab}", fill=(255, 255, 255))
            im.paste(to_pil(t).resize((tw, th), Image.LANCZOS), (c * tw, hd))
        im.save(os.path.join(out, f"env_{obj}.png")); all_rows.append((obj, im))
        print(f"[env] {obj} IRGS corr={qA['env_log_lum_corr']:.4f} ratio={qA['env_energy_ratio']:.3f} | IR-HGP corr={qB['env_log_lum_corr']:.4f} ratio={qB['env_energy_ratio']:.3f}", flush=True)
    if all_rows:
        w = all_rows[0][1].width; h = sum(im.height for _, im in all_rows)
        comb = Image.new("RGB", (w, h), (0, 0, 0)); y = 0
        for _, im in all_rows:
            comb.paste(im, (0, y)); y += im.height
        comb.save(os.path.join(out, "05_Environment_Recovery.png"))
    with open(os.path.join(out, "env_recovery_metrics.csv"), "w", newline="") as f:
        keys = list(rows[0].keys()) if rows else ["object"]
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    json.dump(rows, open(os.path.join(out, "env_recovery_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build GitHub-quality figures from real IR-HGP evaluation/material outputs (PIL only)."""
import argparse, glob, os, shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont
OBJS = ["ficus", "musclecar", "toaster", "helmet"]


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz)
            except Exception: pass
    return ImageFont.load_default()


def fit(im, w, h):
    r = min(w / im.width, h / im.height)
    im2 = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), (12, 12, 14)); canvas.paste(im2, ((w - im2.width) // 2, (h - im2.height) // 2))
    return canvas


def pipeline_figure(out):
    steps = [("Multi-view\ninput images", (60, 110, 190)), ("Ref-Gaussian\ngeometry", (55, 140, 160)),
             ("Public HDR\nillumination prior", (170, 110, 50)), ("Confidence\nprior fusion", (170, 135, 50)),
             ("Hybrid visibility\n(HVD mesh + Gaussians)", (60, 130, 110)), ("PBR + clearcoat\ninverse rendering", (120, 70, 160)),
             ("Physics-aware\nlosses", (150, 60, 90)), ("Joint material /\nillumination optimisation", (60, 100, 150)),
             ("NVS / materials /\nrelighting", (60, 140, 80))]
    cols, bw, bh, gap, pad, head = 5, 220, 108, 26, 34, 64
    rows = (len(steps) + cols - 1) // cols
    W = pad * 2 + cols * bw + (cols - 1) * gap; H = head + pad + rows * bh + (rows - 1) * gap + pad
    im = Image.new("RGB", (W, H), (250, 250, 252)); dr = ImageDraw.Draw(im)
    dr.text((pad, 18), "IR-HGP pipeline: hybrid visibility, reliable illumination prior, PBR + clearcoat inverse rendering", fill=(20, 20, 30), font=font(20))
    pos = []
    for i, (txt, col) in enumerate(steps):
        r, c = divmod(i, cols)
        x = pad + c * (bw + gap); y = head + pad + r * (bh + gap); pos.append((x, y))
        dr.rounded_rectangle([x, y, x + bw, y + bh], radius=14, fill=col, outline=(30, 30, 40), width=2)
        dr.multiline_text((x + 12, y + 24), txt, fill=(255, 255, 255), font=font(15), spacing=4)
    for i in range(len(steps) - 1):
        x0, y0 = pos[i]; x1, y1 = pos[i + 1]
        if i == cols - 1:  # wrap arrow down
            dr.line([(x0 + bw - 18, y0 + bh + 4), (x0 + bw - 18, y0 + bh + gap // 2), (pad + 18, y0 + bh + gap // 2), (pad + 18, y1 - 5)], fill=(80, 80, 95), width=3)
            dr.polygon([(pad + 18, y1 - 1), (pad + 8, y1 - 14), (pad + 28, y1 - 14)], fill=(80, 80, 95))
        else:
            dr.line([(x0 + bw + 3, y0 + bh // 2), (x1 - 6, y0 + bh // 2)], fill=(80, 80, 95), width=3)
            dr.polygon([(x1 - 1, y0 + bh // 2), (x1 - 14, y0 + bh // 2 - 8), (x1 - 14, y0 + bh // 2 + 8)], fill=(80, 80, 95))
    dr.text((pad, H - 26), "GIFP (closed source) is replaced by an offline public prior interface (reference backend: LuxDiT); no GT scene environment is used as prior.", fill=(70, 70, 85), font=font(12))
    im.save(out); return im


def grid(rows_data, headers, tile, label_w, head_h, out, title=None):
    R = len(rows_data); C = len(headers)
    top = 40 if title else 0
    W = label_w + C * tile; H = top + head_h + R * tile
    im = Image.new("RGB", (W, H), (16, 16, 18)); dr = ImageDraw.Draw(im)
    if title: dr.text((10, 10), title, fill=(255, 255, 255), font=font(20))
    for c, h in enumerate(headers): dr.text((label_w + c * tile + 8, top + 8), h, fill=(255, 235, 120), font=font(15))
    for r, (label, imgs) in enumerate(rows_data):
        dr.text((6, top + head_h + r * tile + 8), label, fill=(255, 255, 255), font=font(15))
        for c, pth in enumerate(imgs):
            cell = Image.new("RGB", (tile, tile), (12, 12, 14))
            if pth and os.path.exists(pth): cell = fit(Image.open(pth).convert("RGB"), tile, tile)
            im.paste(cell, (label_w + c * tile, top + head_h + r * tile))
    im.save(out); return im


def pick_views(obj, proto, light, eval_dir, k=2):
    imd = os.path.join(eval_dir, "images", obj, f"{proto}_{light}")
    gts = sorted(glob.glob(os.path.join(imd, "*_gt.png")))
    if not gts: return []
    sel = gts[::max(1, len(gts) // k)][:k]
    out = []
    for gp in sel:
        base = gp[:-7]
        out.append([base + "_gt.png", base + "_IRGS.png", base + "_IRHGP.png"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True); ap.add_argument("--material_dir", required=True)
    ap.add_argument("--env_dir", required=True); ap.add_argument("--video_dir", default=None)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--objects", nargs="+", default=OBJS)
    a = ap.parse_args(); out = os.path.abspath(a.out_dir); os.makedirs(out, exist_ok=True)
    # pipeline
    pipeline_figure(os.path.join(out, "pipeline.png"))
    # teaser: first NVS view of each object, GT | IRGS | IR-HGP
    rows = []
    for obj in a.objects:
        pv = pick_views(obj, "nvs", "fireplace", a.eval_dir, k=1)
        if pv: rows.append((obj.capitalize(), pv[0]))
    if rows: grid(rows, ["Ground truth", "IRGS", "IR-HGP (ours)"], 320, 95, 34, os.path.join(out, "teaser.png"),
                  title="Novel-view synthesis on ReCap RelightObj (20-view test protocol)")
    # multi-object NVS: two views per object
    rows = []
    for obj in a.objects:
        pv = pick_views(obj, "nvs", "fireplace", a.eval_dir, k=2)
        for i, t in enumerate(pv): rows.append((f"{obj}\nv{i+1}" if i == 0 else "", t))
    if rows: grid(rows, ["GT", "IRGS", "IR-HGP"], 280, 95, 30, os.path.join(out, "multi_object_nvs.png"))
    # multi-environment relighting: courtyard + forest per object
    rows = []
    for obj in a.objects:
        for lt in ("courtyard", "forest"):
            pv = pick_views(obj, "relight", lt, a.eval_dir, k=1)
            if pv: rows.append((f"{obj}\n{lt}", pv[0]))
    if rows: grid(rows, ["GT", "IRGS", "IR-HGP"], 280, 110, 30, os.path.join(out, "multi_env_relighting.png"))
    # highlight comparison: pick brightest GT NVS image per object and crop around highlight
    hr = []
    for obj in a.objects:
        imd = os.path.join(a.eval_dir, "images", obj, "nvs_fireplace")
        gts = sorted(glob.glob(os.path.join(imd, "*_gt.png")))
        best = None
        for gp in gts:
            g = np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32) / 255.0
            lum = 0.2126 * g[..., 0] + 0.7152 * g[..., 1] + 0.0722 * g[..., 2]
            sc = float((lum > max(0.45, np.quantile(lum, 0.99))).mean())
            if best is None or sc > best[0]: best = (sc, gp)
        if best is None: continue
        gp = best[1]; base = gp[:-7]
        ims = {k: Image.open(base + f"_{k}.png").convert("RGB") for k in ("gt", "IRGS", "IRHGP")}
        g = np.asarray(ims["gt"], dtype=np.float32) / 255.0
        lum = 0.2126 * g[..., 0] + 0.7152 * g[..., 1] + 0.0722 * g[..., 2]
        ys, xs = np.nonzero(lum >= np.quantile(lum, 0.98))
        cy, cx = (int(np.median(ys)), int(np.median(xs))) if ys.size else (g.shape[0] // 2, g.shape[1] // 2)
        half = 160; H, W = g.shape[:2]
        y0 = max(0, min(H - 2 * half, cy - half)); x0 = max(0, min(W - 2 * half, cx - half))
        tiles = []
        for k in ("gt", "IRGS", "IRHGP"):
            p = os.path.join(out, f"_hl_{obj}_{k}.png"); ims[k].crop((x0, y0, x0 + 2 * half, y0 + 2 * half)).save(p); tiles.append(p)
        hr.append((obj, tiles))
    if hr:
        grid(hr, ["GT (highlight crop)", "IRGS", "IR-HGP"], 320, 120, 30, os.path.join(out, "highlight_comparison.png"))
        for p in glob.glob(os.path.join(out, "_hl_*.png")): os.remove(p)
    # material decomposition: rows objects, cols albedo/rough/metal/coat/normal
    cols = ["albedo", "roughness", "metallic", "coat_weight", "normal"]
    rows = []
    for obj in a.objects:
        imgs = []
        for c in cols:
            p = os.path.join(a.material_dir, obj, f"map_view0_{c}.png")
            imgs.append(p if os.path.exists(p) else None)
        rows.append((obj, imgs))
    grid(rows, ["Albedo", "Roughness", "Metallic", "Clearcoat w", "Normal"], 260, 95, 30, os.path.join(out, "material_decomposition.png"))
    # environment recovery copy
    ep = os.path.join(a.env_dir, "05_Environment_Recovery.png")
    if os.path.exists(ep): shutil.copy2(ep, os.path.join(out, "environment_recovery.png"))
    # videos
    if a.video_dir and os.path.isdir(a.video_dir):
        for pat in ("*.gif", "*.mp4"):
            for f in glob.glob(os.path.join(a.video_dir, pat)): shutil.copy2(f, out)
    print("assets written ->", out)

if __name__ == "__main__":
    main()

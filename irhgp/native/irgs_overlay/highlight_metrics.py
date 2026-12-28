"""Shared high-illumination diagnostic metrics (GT-only offline regions; never used for training).
Same definitions for IR-HGP and IRGS evaluators. LDR sRGB luminance is a proxy (saturated highlights clip).
"""
import torch
import torch.nn.functional as F

def luminance_srgb(x):
    return 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]


def _mse_psnr(pred, gt, mask):
    if not bool(mask.any()):
        return float("nan"), float("nan")
    p = pred[:, mask]; g = gt[:, mask]
    mse = ((p - g) ** 2).mean()
    psnr = float(-10.0 * torch.log10(mse.clamp_min(1e-12)).item())
    return float(mse.item()), psnr


def region_metrics(pred, gt, mask, sat_thr=0.985):
    """pred, gt [3,H,W] clamped [0,1]; mask [H,W] bool."""
    if not bool(mask.any()):
        return {}
    p = pred[:, mask].clamp(0, 1); g = gt[:, mask].clamp(0, 1)
    diff = p - g
    mse, psnr = _mse_psnr(p, g, torch.ones_like(mask)[mask])
    mae = float(diff.abs().mean().item())
    rmse = float(torch.sqrt((diff ** 2).mean()).item())
    sm_p = float((p.max(dim=0).values >= sat_thr).float().mean().item())
    sm_g = float((g.max(dim=0).values >= sat_thr).float().mean().item())
    bias = float((p - g).mean().item())
    # under/over: fraction of foreground pixels where luminance prediction is < or > GT by >0.02
    lp = luminance_srgb(p); lg = luminance_srgb(g)
    under = float((lp < lg - 0.02).float().mean().item())
    over = float((lp > lg + 0.02).float().mean().item())
    return {"psnr": psnr, "mae": mae, "rmse": rmse, "sat_pred": sm_p, "sat_gt": sm_g, "bias": bias,
            "under_frac": under, "over_frac": over, "n_px": int(p.shape[1])}


def highlight_diagnostics(pred, gt, fg_mask, prefix=""):
    """Compute Top1/Top5/Top10%/rest foreground regions by GT LDR luminance."""
    out = {}
    p = pred.detach().float().clamp(0, 1)
    g = gt.detach().float().clamp(0, 1)
    m = fg_mask.detach().bool()
    if not bool(m.any()):
        return out
    lum = luminance_srgb(g)
    vals = lum[m]
    # quantile thresholds; top q mask
    for name, q in [("top1", 0.99), ("top5", 0.95), ("top10", 0.90)]:
        thr = float(torch.quantile(vals, q).item())
        rm = m & (lum >= thr)
        # if threshold degenerate (all saturated), region nonempty by quantile; guard
        if not bool(rm.any()):
            rm = m & (lum >= vals.max() - 1e-8)
        r = region_metrics(p, g, rm)
        for k, v in r.items():
            out[prefix + name + "_" + k] = v
    # remaining foreground = below top10 threshold
    thr10 = float(torch.quantile(vals, 0.90).item())
    rest = m & (lum < thr10)
    r = region_metrics(p, g, rest)
    for k, v in r.items():
        out[prefix + "rest_" + k] = v
    # all foreground
    r = region_metrics(p, g, m)
    for k, v in r.items():
        out[prefix + "fg_" + k] = v
    return out

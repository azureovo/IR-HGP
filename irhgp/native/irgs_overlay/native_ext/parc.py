"""Additive PARC photometric term for the native IRGS loss (fixed tone curve, no exposure drift)."""
import torch
import torch.nn.functional as F


def srgb_to_linear(c):
    c = c.clamp_min(0.0)
    return torch.where(c <= 0.04045, c / 12.92, torch.pow((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(c):
    c = c.clamp_min(0.0)
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * torch.pow(c.clamp_min(1e-12), 1.0 / 2.4) - 0.055)


def parc_curve(x, beta=1.0):
    if not torch.is_tensor(beta):
        beta = torch.as_tensor(beta, dtype=x.dtype, device=x.device)
    else:
        beta = beta.to(dtype=x.dtype, device=x.device)
    z = x.clamp_min(0.0) * beta
    return z * (2.51 * z + 0.03) / (z * (2.43 * z + 0.59) + 0.14 + 1e-12)


def charbonnier(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps) - eps


def luminance(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def parc_loss_fixed_beta(pred_linear, target_srgb, valid=None):
    """PARC loss with beta fixed at 1.0 (no learnable exposure / env-material scale drift).

    pred_linear: unclipped rendered linear radiance [M,3]
    target_srgb: clamped GT sRGB [M,3]
    valid: optional bool mask [M]

    Both the non-saturated Charbonnier term and the saturated one-sided hinge are
    normalized by the total number of valid pixels (not by tiny per-region counts),
    so rare saturated pixels cannot receive unbounded per-pixel weight.
    """
    pred_linear = pred_linear.clamp_min(0.0)
    target_srgb = target_srgb.clamp(0.0, 1.0)
    if valid is None:
        valid = torch.ones(pred_linear.shape[0], dtype=torch.bool, device=pred_linear.device)
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return pred_linear.sum() * 0.0
    denom = valid.sum().float()
    target_lin = srgb_to_linear(target_srgb)
    tc = parc_curve(target_lin, 1.0)
    pc = parc_curve(pred_linear, 1.0)
    sat = target_srgb.max(dim=-1).values >= 0.985
    ns = valid & (~sat)
    ss = valid & sat
    l_ns = charbonnier(pc[ns] - tc[ns], 0.01).sum() / denom if ns.any() else pc.sum() * 0.0
    hinge = F.relu(tc[ss] - pc[ss]).sum() / denom if ss.any() else pc.sum() * 0.0
    return l_ns + hinge

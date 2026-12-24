"""PARC radiance correction and mixed photometric loss for LDR sRGB supervision.

The local dataset provides 8-bit sRGB RGBA renders.  We keep PARC's learnable exposure and
ACES-like compression, but combine it with direct supervision in sRGB space, a dedicated
highlight term with one-sided constraints for saturated targets, and a spatial SSIM term
computed on rendered image patches (not on random ray sets).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from irhgp.materials.brdf import linear_to_srgb, srgb_to_linear, luminance


def parc_curve(x, beta):
    if not torch.is_tensor(beta):
        beta = torch.as_tensor(beta, dtype=x.dtype, device=x.device)
    beta = beta.to(dtype=x.dtype, device=x.device)
    z = x.clamp_min(0.0) * beta
    return z * (2.51 * z + 0.03) / (z * (2.43 * z + 0.59) + 0.14 + 1e-12)


def charbonnier(x, eps=1e-3):
    return torch.sqrt(x * x + eps * eps) - eps


class ExposureModule(nn.Module):
    def __init__(self, fixed_beta=None, init_beta=1.0):
        super().__init__()
        self.fixed_beta = fixed_beta
        b0 = math.log(math.expm1(float(init_beta)))
        self.b = nn.Parameter(torch.tensor(b0, dtype=torch.float32), requires_grad=(fixed_beta is None))

    def forward(self):
        if self.fixed_beta is not None:
            return torch.as_tensor(self.fixed_beta, dtype=torch.float32, device=self.b.device)
        return F.softplus(self.b)


class MixedPhotometricLoss:
    """L_photo = l_rgb L_rgb + l_parc L_parc + l_hl L_highlight + l_ssim L_dssim (+ beta anchor)."""

    def __init__(self, exposure=None, lam_rgb=1.0, lam_parc=0.5, lam_highlight=0.5,
                 lam_ssim=0.2, lam_beta_anchor=2e-3, sat_threshold=0.985, hl_lum_threshold=0.45,
                 hl_quantile=0.9, parc_eps=1e-2, rgb_eps=1e-3, sat_margin=0.0):
        self.exp_mod = exposure
        self.lam_rgb = float(lam_rgb)
        self.lam_parc = float(lam_parc)
        self.lam_highlight = float(lam_highlight)
        self.lam_ssim = float(lam_ssim)
        self.lam_beta_anchor = float(lam_beta_anchor)
        self.sat_threshold = float(sat_threshold)
        self.hl_lum_threshold = float(hl_lum_threshold)
        self.hl_quantile = float(hl_quantile)
        self.parc_eps = float(parc_eps)
        self.rgb_eps = float(rgb_eps)
        self.sat_margin = float(sat_margin)

    def beta(self):
        if self.exp_mod is None:
            return torch.tensor(1.0, device="cuda")
        return self.exp_mod()

    def __call__(self, pred_linear, target_srgb, valid_mask=None, ssim_dssim=None):
        """pred_linear [M,3] unclipped; target_srgb [M,3] in [0,1]; valid_mask [M] bool."""
        pred_linear = pred_linear.clamp_min(0.0)
        target_srgb = target_srgb.clamp(0.0, 1.0)
        M = pred_linear.shape[0]
        if valid_mask is None:
            valid = torch.ones(M, dtype=torch.bool, device=pred_linear.device)
        else:
            valid = valid_mask.bool()
        if valid.sum() == 0:
            return pred_linear.sum() * 0.0, {}
        pred_srgb = linear_to_srgb(pred_linear)
        pred_srgb_c = pred_srgb.clamp(0.0, 1.0)
        target_lin = srgb_to_linear(target_srgb)
        beta = self.beta()

        # 1) direct sRGB RGB supervision (preserves strong photometric signal on normal regions)
        l_rgb = charbonnier(pred_srgb_c[valid] - target_srgb[valid], self.rgb_eps).mean()

        # 2) PARC loss: same curve on rendered and target; saturated targets get one-sided hinge
        sat = (target_srgb.max(dim=-1).values >= self.sat_threshold)
        non_sat = ~sat
        pc = parc_curve(pred_linear, beta)
        tc = parc_curve(target_lin, beta)
        sel_ns = valid & non_sat
        sel_sat = valid & sat
        if sel_ns.any():
            l_parc_ns = charbonnier(pc[sel_ns] - tc[sel_ns], self.parc_eps).mean()
        else:
            l_parc_ns = torch.zeros((), device=pred_linear.device)
        if sel_sat.any():
            # penalise predicted darker than saturated target, allow brighter than 1
            hinge = F.relu(tc[sel_sat] - pc[sel_sat] - self.sat_margin).mean()
        else:
            hinge = torch.zeros((), device=pred_linear.device)
        l_parc = l_parc_ns + hinge

        # 3) highlight supervision in display space
        lum_t = luminance(target_srgb)
        vals = lum_t[valid]
        thr = max(self.hl_lum_threshold, float(torch.quantile(vals.detach(), self.hl_quantile).item()))
        hl = valid & (lum_t >= thr)
        hl_ns = hl & non_sat
        hl_sat = valid & sat
        if hl_ns.any():
            l_hl_ns = charbonnier(pred_srgb_c[hl_ns] - target_srgb[hl_ns], self.rgb_eps).mean()
        else:
            l_hl_ns = torch.zeros((), device=pred_linear.device)
        if hl_sat.any():
            # one-sided: saturated target channels are lower bounds for real HDR radiance
            l_hl_sat = F.relu(target_srgb[hl_sat] - pred_srgb_c[hl_sat]).mean()
        else:
            l_hl_sat = torch.zeros((), device=pred_linear.device)
        l_highlight = l_hl_ns + l_hl_sat

        total = (self.lam_rgb * l_rgb + self.lam_parc * l_parc + self.lam_highlight * l_highlight)
        if ssim_dssim is not None:
            total = total + self.lam_ssim * ssim_dssim
        # weak anchor to keep beta away from degenerate scaling (beta gradient only from PARC/anchor)
        logb = torch.log(beta.clamp_min(1e-6))
        l_beta = self.lam_beta_anchor * (logb * logb)
        total = total + l_beta

        with torch.no_grad():
            beta_v = float(beta.item())
            lum_pred = luminance(pred_srgb_c[valid]).mean().item()
            lum_tgt = luminance(target_srgb[valid]).mean().item()
            diag = {
                "beta": beta_v,
                "l_rgb": float(l_rgb.item()),
                "l_parc": float(l_parc.item()),
                "l_highlight": float(l_highlight.item()),
                "l_beta_anchor": float(l_beta.item()),
                "linear_residual": float((pred_linear[valid] - target_lin[valid]).abs().mean().item()),
                "pred_mean_lum_srgb": float(lum_pred),
                "target_mean_lum_srgb": float(lum_tgt),
                "target_sat_frac": float(sat[valid].float().mean().item()),
                "pred_sat_frac": float((pred_srgb_c[valid].max(-1).values >= self.sat_threshold).float().mean().item()),
                "n_valid": int(valid.sum().item()),
            }
            if ssim_dssim is not None:
                diag["dssim_patch"] = float(ssim_dssim.item())
        return total, diag


def parc_diagnostics(pred_linear, target_srgb, beta=1.0, valid_mask=None):
    with torch.no_grad():
        pred_linear = pred_linear.clamp_min(0)
        target_srgb = target_srgb.clamp(0, 1)
        target_lin = srgb_to_linear(target_srgb)
        if valid_mask is None:
            valid_mask = torch.ones(pred_linear.shape[0], dtype=torch.bool, device=pred_linear.device)
        p = pred_linear[valid_mask]
        t = target_lin[valid_mask]
        if p.numel() == 0:
            return {}
        b = beta.item() if torch.is_tensor(beta) else float(beta)
        lum_w = torch.tensor([0.2126, 0.7152, 0.0722], device=p.device)
        return {
            "beta": b,
            "linear_residual": float((p - t).abs().mean().item()),
            "pred_mean_lum": float((p * lum_w).sum(-1).mean().item()),
            "target_mean_lum": float((t * lum_w).sum(-1).mean().item()),
            "target_sat_frac": float((target_srgb[valid_mask].max(-1).values >= 0.985).float().mean().item()),
        }

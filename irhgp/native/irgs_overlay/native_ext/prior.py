"""Illumination utilities: confidence-aware multi-scale prior, adaptive weight with gradient conflict, and reflection-guided highlight evidence."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from native_ext import public_prior as pp
from native_ext.conventions import dirs_to_uv_canonical


def validate_prior_state(state, verbose=True):
    t = state["target"]
    ok = bool(torch.isfinite(t).all()) and float(t.min()) >= 0.0 and float(t.max()) > 0.0
    e = float(pp.energy(t))
    ok = ok and math.isfinite(e) and e > 1e-8
    if not ok:
        raise ValueError("invalid prior target (NaN/negative/black)")
    if state.get("conf_dense") is not None:
        c = state["conf_dense"]
        if not bool(torch.isfinite(c).all()):
            state["conf_dense"] = torch.nan_to_num(c, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
    if verbose:
        print(f"[prior] prior OK target={tuple(t.shape)} energy={e:.4f} "
              f"conf_dense={tuple(state['conf_dense'].shape)} mean={float(state['conf_dense'].mean()):.3f}", flush=True)
    return state


def _load_prior_state(npz_path, rotate_deg=0.0, device="cuda", verbose=True):
    d = np.load(npz_path, allow_pickle=False)
    target = torch.from_numpy(np.asarray(d["env"], dtype=np.float32)).to(device)
    if "confidence" in d:
        conf = torch.from_numpy(np.asarray(d["confidence"], dtype=np.float32)).to(device)
        if conf.dim() == 2:
            conf = conf[..., None]
    else:
        conf = torch.ones(16, 32, 1, device=device)
    conf_dense = None
    if "conf_dense" in d:
        conf_dense = torch.from_numpy(np.asarray(d["conf_dense"], dtype=np.float32)).to(device)
        if conf_dense.dim() == 2:
            conf_dense = conf_dense[..., None]
    else:
        conf_dense = F.interpolate(conf.permute(2, 0, 1)[None], size=(64, 128), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    low = None; high_ratio = None
    if "env_low" in d:
        low = torch.from_numpy(np.asarray(d["env_low"], dtype=np.float32)).to(device)
    if "env_high_ratio" in d:
        high_ratio = torch.from_numpy(np.asarray(d["env_high_ratio"], dtype=np.float32)).to(device)
    state = {"target": target, "confidence": conf, "conf_dense": conf_dense,
             "low": low, "high_ratio": high_ratio, "meta": {}, "npz": npz_path, "rotate_deg": float(rotate_deg)}
    return validate_prior_state(state, verbose=verbose)


def _shape_energy(x):
    return torch.log1p(pp._pool(x, x.shape[0]) / pp.energy(x).clamp_min(1e-8)) if False else None


def _lat_area(h, device, dtype):
    return torch.sin((torch.arange(h, device=device, dtype=dtype) + 0.5) * (math.pi / h))[:, None]


def _local_mean(x):
    """3x3 local mean on [H,W] with circular longitude and replicate latitude."""
    xp = torch.cat([x[:, -1:], x, x[:, :1]], dim=1)
    xp = F.pad(xp[None, None], (0, 0, 1, 1), mode="replicate")
    return F.avg_pool2d(xp, kernel_size=3, stride=1)[0, 0]


def prior_loss(env, state, lam_multi=1.0, lam_dir=0.15, lam_grad=0.1, lam_local=0.25, lam_chroma=0.0):
    """Luminance-only, confidence-weighted, scale-invariant illumination structure prior.

    Both the differentiable predicted environment and the LuxDiT prior are converted to
    linear Rec.709 luminance first.  The prior compares only luminance structure:
      * multi-scale spatial structure (two canonical latlong scales)
      * dominant light direction (brightness-weighted resultant vector)
      * spherical luminance gradient
      * confidence-weighted local lighting structure
    Chroma/white-balance/absolute energy are not supervised in luminance-only mode:
    lam_chroma is ignored and no RGB-vs-grayscale comparison is performed.
    """
    target = state["target"]
    conf_dense = state["conf_dense"].detach().clamp(0.0, 1.0)
    lw = env.new_tensor([0.2126, 0.7152, 0.0722])
    env_lum = (env.clamp_min(0.0) * lw).sum(-1).clamp_min(1e-6)
    if "target_lum" in state and torch.is_tensor(state["target_lum"]):
        target_lum = state["target_lum"].detach().to(env.device).float().clamp_min(1e-6)
    else:
        target_lum = (target.detach().clamp_min(0.0) * lw).sum(-1).clamp_min(1e-6)

    Hc = conf_dense.shape[0]
    conf_f = conf_dense[..., 0].to(env.device)
    if env_lum.shape[0] != Hc or env_lum.shape[1] != 2 * Hc:
        env_lum_c = F.interpolate(env_lum[None, None], size=(Hc, 2 * Hc), mode="area")[0, 0].clamp_min(1e-6)
    else:
        env_lum_c = env_lum
    if target_lum.shape[0] != Hc or target_lum.shape[1] != 2 * Hc:
        target_lum_c = F.interpolate(target_lum[None, None], size=(Hc, 2 * Hc), mode="area")[0, 0].clamp_min(1e-6)
    else:
        target_lum_c = target_lum

    area_c = _lat_area(Hc, env.device, env_lum_c.dtype)  # [Hc,1]
    w_c = (area_c * conf_f).clamp_min(0.0)             # [Hc,2Hc]
    w_sum = w_c.sum().clamp_min(1e-8)
    # separate confidence-weighted mean scale for prediction/target => scale-invariant structure
    scale_e = (w_c * env_lum_c).sum() / w_sum
    scale_t = (w_c * target_lum_c).sum().detach() / w_sum
    a0 = torch.log1p(env_lum_c / scale_e.clamp_min(1e-8))
    b0 = torch.log1p(target_lum_c / scale_t.clamp_min(1e-8))

    comps = {}
    l_multi = env_lum.new_zeros(())
    for k, hh in enumerate([Hc, max(8, Hc // 2)]):
        if hh == Hc:
            a, b, c, area = a0, b0, conf_f, area_c
        else:
            a = F.interpolate(a0[None, None], size=(hh, 2 * hh), mode="area")[0, 0]
            b = F.interpolate(b0[None, None], size=(hh, 2 * hh), mode="area")[0, 0]
            c = F.interpolate(conf_f[None, None], size=(hh, 2 * hh), mode="area")[0, 0]
            area = _lat_area(hh, env.device, env_lum_c.dtype)
        diff = F.smooth_l1_loss(a, b, reduction="none", beta=0.1)
        w = (area * c).clamp_min(0.0)
        l = (w * diff).sum() / w.sum().clamp_min(1e-8)
        comps["multi_%d" % hh] = float(l.detach().item())
        l_multi = l_multi + (0.65 if k == 0 else 0.35) * l

    # local lighting structure at the confidence grid (smoothed log-luminance pattern)
    a_loc = _local_mean(a0)
    b_loc = _local_mean(b0)
    diff_loc = F.smooth_l1_loss(a_loc, b_loc, reduction="none", beta=0.1)
    l_local = (w_c * diff_loc).sum() / w_sum

    # dominant luminance direction, confidence/area weighted
    dirs = pp.directions(Hc, env.device)
    lw_pt = (a0 * w_c)[..., None]
    lt_pt = (b0 * w_c)[..., None]
    vec_e = (dirs * lw_pt).sum((0, 1))
    vec_t = (dirs * lt_pt).sum((0, 1))
    l_dir = 1.0 - F.cosine_similarity(vec_e[None], vec_t[None], dim=-1, eps=1e-8)[0]

    # spherical gradient of the normalized log-luminance pattern
    du = ((a0 - torch.roll(a0, 1, dims=1)) - (b0 - torch.roll(b0, 1, dims=1))).abs()
    dv = ((a0[1:] - a0[:-1]) - (b0[1:] - b0[:-1])).abs()
    wu = 0.5 * (w_c + torch.roll(w_c, 1, dims=1))
    wv = 0.5 * (w_c[1:] + w_c[:-1])
    l_grad = ((du * wu).sum() + (dv * wv).sum()) / (w_sum * 2.0)

    # luminance-only mode completely disables chroma loss and RGB 3-channel comparison
    l_chroma = env.new_zeros(())
    total = lam_multi * l_multi + lam_dir * l_dir + lam_grad * l_grad + lam_local * l_local
    comps.update({
        "local": float(l_local.detach().item()),
        "dir": float(l_dir.detach().item()),
        "grad": float(l_grad.detach().item()),
        "chroma": 0.0,
        "luminance_only": 1.0,
        "total": float(total.detach().item()),
        "log_scale_ratio": float(torch.log(scale_e.detach() / scale_t.clamp_min(1e-8)).item()),
    })
    return total, comps


def adaptive_weight_update(prior_w, ratio_target, grad_photo_norm, grad_prior_norm, prior_weight_max=10.0,
                           conflict_cos=None, min_factor=0.35):
    if grad_photo_norm is None or not math.isfinite(grad_photo_norm) or grad_photo_norm <= 1e-12:
        return prior_w, False
    ratio = grad_prior_norm / max(grad_photo_norm, 1e-12)
    new_w = prior_w * (ratio_target / max(ratio, 1e-9)) if ratio > 1e-9 else prior_w * 2.0
    new_w = min(max(new_w, 1e-5), prior_weight_max)
    if conflict_cos is not None and conflict_cos < 0.0:
        # prior opposes photometric gradient: reduce prior pressure on conflicting directions
        new_w = new_w * max(min_factor, 1.0 + conflict_cos)
    return new_w, True


class ReflectionEvidence:
    """Multi-view reflection-guided lighting evidence (periodic updates).

    Accumulates mirror directions r=2(N.V)N-V of reliable training highlights with
    roughness/Fresnel/metallic/visibility-ish weights and confidence; supports a
    one-sided hinge on environment radiance at supported directions.
    """

    def __init__(self, height=32, device="cuda", ema=0.85, min_lum=0.45):
        self.H = int(height); self.W = 2 * self.H; self.device = device
        self.ema = float(ema); self.min_lum = float(min_lum)
        self.hist = torch.zeros(self.H, self.W, device=device)
        self.n_updates = 0

    @torch.no_grad()
    def accumulate(self, normals, viewdirs, gt_srgb, roughness, metallic=None, valid_mask=None):
        if normals.numel() == 0:
            return
        lum = (0.2126 * gt_srgb[:, 0] + 0.7152 * gt_srgb[:, 1] + 0.0722 * gt_srgb[:, 2]).clamp(0, 1)
        w = lum.pow(2.2) * (lum >= self.min_lum).float()
        if valid_mask is not None:
            w = w * valid_mask.float()
        rough = roughness.reshape(-1).clamp(0, 1)
        # Fresnel-ish weight and low-roughness sharpness; saturated pixels not treated as HDR
        sat = (gt_srgb.max(-1).values >= 0.985).float()
        w = w * (1.0 - rough).clamp_min(0.0).pow(1.5) * (0.7 + 0.3 * (1 - sat))
        if metallic is not None:
            w = w * (0.5 + 0.5 * metallic.reshape(-1).clamp(0, 1))
        if float(w.sum()) <= 1e-8:
            return
        N = F.normalize(normals.float(), dim=-1)
        V = F.normalize(viewdirs.float(), dim=-1)
        NdotV = (N * V).sum(-1, keepdim=True).clamp_min(0.0)
        r = F.normalize(2.0 * NdotV * N - V, dim=-1)
        u, v = dirs_to_uv_canonical(r)
        # roughness-aware latlong splat radius (rough surfaces spread evidence)
        x = u * self.W - 0.5; y = v * self.H - 0.5
        x0 = torch.floor(x); y0 = torch.floor(y); tx = x - x0; ty = y - y0
        x0 = x0.long(); y0 = y0.long()
        new = torch.zeros(self.H, self.W, device=self.device)
        # core + roughness diffusion offsets
        offs = [0]
        rough_bin = (rough > 0.35).float()
        # 3x3 small blur for rough pixels approximated by weighted neighbor splats
        for dy, wy in ((0, 1 - ty), (1, ty)):
            for dx, wx in ((0, 1 - tx), (1, tx)):
                yy = (y0 + dy).clamp(0, self.H - 1); xx = (x0 + dx) % self.W
                ww = w * wy * wx
                new.index_put_((yy, xx), ww, accumulate=True)
                # spread a fraction for rough pixels to neighboring bins
                wr = ww * rough_bin * 0.5
                if float(wr.sum()) > 0:
                    for sy in (-1, 0, 1):
                        for sx in (-1, 0, 1):
                            if sx == 0 and sy == 0: continue
                            yy2 = (yy + sy).clamp(0, self.H - 1); xx2 = (xx + sx) % self.W
                            new.index_put_((yy2, xx2), wr / 8.0, accumulate=True)
        new = new / new.sum().clamp_min(1e-8)
        self.hist = new if self.n_updates == 0 else self.ema * self.hist + (1 - self.ema) * new
        self.n_updates += 1

    def loss(self, env_map, target_ratio=2.5):
        if self.n_updates == 0 or float(self.hist.sum()) <= 1e-8:
            return torch.zeros((), device=self.device), 0.0
        dirs = pp.directions(self.H, self.device)
        env = env_map(dirs.reshape(-1, 3), mode="pure_env").reshape(self.H, self.W, 3)
        lum_w = env.new_tensor([0.2126, 0.7152, 0.0722])
        e_lum = (env.clamp_min(0) * lum_w).sum(-1)
        norm_lum = e_lum / e_lum.mean().clamp_min(1e-6)
        w = self.hist.clamp_min(0); w = w / w.sum().clamp_min(1e-8)
        score = (w * norm_lum).sum()
        loss = F.relu(target_ratio - score)
        return loss, float(score.detach().item())


def make_prior_state(npz_path, rotate_deg=0.0, device="cuda", verbose=True, luminance_only=True):
    """Load prior state plus global reliability confidence."""
    d = np.load(npz_path, allow_pickle=False)
    state = _load_prior_state(npz_path, rotate_deg=rotate_deg, device=device, verbose=verbose)
    state["luminance_only"] = bool(luminance_only)
    if "prior_global_conf" in d:
        g = float(np.asarray(d["prior_global_conf"]).reshape(-1)[0])
    else:
        g = float(state.get("conf_dense", torch.ones(1, device=device)).mean().clamp(0.05, 1.0).item())
    g = max(0.05, min(1.0, g))
    state["global_conf"] = g
    state["meta"] = {"global_conf": g}
    if verbose:
        print(f"[prior] prior global_conf={g:.3f} dir_conf_mean={float(state['conf_dense'].mean().item()):.3f}", flush=True)
    return state


class PriorReliability:
    """Online stop-gradient reliability tracker with gradient-conflict/failure protection."""

    def __init__(self, base_conf=0.5, min_conf=0.08, max_conf=1.0, ema=0.05):
        self.base = float(max(0.05, min(1.0, base_conf)))
        self.min_conf = float(min_conf); self.max_conf = float(max_conf); self.ema = float(ema)
        self.factor = 1.0; self.n = 0; self.last = {}

    def current(self):
        return float(max(self.min_conf, min(self.max_conf, self.base * self.factor)))

    @torch.no_grad()
    def update(self, grad_cos=float("nan"), loss_prior=float("nan"), loss_photo=float("nan"), ok=True):
        self.n += 1
        if not ok:
            self.factor *= 0.9
        else:
            target = 1.0
            if math.isfinite(grad_cos) and grad_cos < 0.0:
                target *= max(0.35, 1.0 + 0.65 * grad_cos)   # conflict down-weight
            if math.isfinite(loss_prior) and math.isfinite(loss_photo) and loss_photo > 1e-6:
                r = loss_prior / max(loss_photo, 1e-6)
                if r > 8.0:
                    target *= max(0.4, 8.0 / r)
            self.factor = (1.0 - self.ema) * self.factor + self.ema * target
        self.factor = float(max(0.15, min(1.5, self.factor)))
        self.last = {"base": self.base, "factor": self.factor, "current": self.current(),
                     "grad_cos": grad_cos, "loss_prior": loss_prior, "loss_photo": loss_photo}
        return self.current()

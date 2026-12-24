"""Illumination utilities: confidence-aware multi-scale prior, adaptive weight with gradient conflict, and reflection-guided highlight evidence."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from irhgp.illumination import public_prior as pp
from irhgp.scene.conventions import dirs_to_uv_canonical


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


def prior_loss(env, state, lam_multi=1.0, lam_dir=0.15, lam_grad=0.1, lam_chroma=0.05):
    """Direction-confidence-weighted multi-scale log-radiance shape + chroma prior."""
    target = state["target"]
    conf_dense = state["conf_dense"].detach().clamp(0.0, 1.0)
    Ht = target.shape[0]
    H = env.shape[0]
    if H != Ht:
        env_p = F.interpolate(env.permute(2, 0, 1)[None], size=(Ht, 2 * Ht), mode="area")[0].permute(1, 2, 0).clamp_min(1e-6)
    else:
        env_p = env
    Hc = conf_dense.shape[0]
    conf_f = conf_dense[..., 0]
    comps = {}
    l_multi = 0.0
    # pool both to confidence grid and a coarser grid
    for k, hh in enumerate([Hc, max(8, Hc // 2)]):
        a = F.interpolate(torch.log1p(env_p.permute(2, 0, 1)[None] / pp.energy(env_p).clamp_min(1e-8)),
                          size=(hh, 2 * hh), mode="area")[0].permute(1, 2, 0)
        b = F.interpolate(torch.log1p(target.detach().permute(2, 0, 1)[None] / pp.energy(target).clamp_min(1e-8)),
                          size=(hh, 2 * hh), mode="area")[0].permute(1, 2, 0)
        diff = F.smooth_l1_loss(a, b, reduction="none", beta=0.1).mean(-1)
        c = F.interpolate(conf_f[None, None], size=(hh, 2 * hh), mode="area")[0, 0]
        area = pp._area(diff[..., None])[..., 0]
        w = area * c
        l = (w * diff).sum() / w.sum().clamp_min(1e-8)
        comps[f"multi_{hh}"] = float(l.detach().item())
        l_multi = l_multi + (0.65 if k == 0 else 0.35) * l
    # dominant direction at confidence grid
    dirs = pp.directions(Hc, env_p.device)
    ae = F.interpolate(torch.log1p(env_p.permute(2, 0, 1)[None] / pp.energy(env_p).clamp_min(1e-8)),
                       size=(Hc, 2 * Hc), mode="area")[0].permute(1, 2, 0)
    at = F.interpolate(torch.log1p(target.detach().permute(2, 0, 1)[None] / pp.energy(target).clamp_min(1e-8)),
                       size=(Hc, 2 * Hc), mode="area")[0].permute(1, 2, 0)
    lw = env_p.new_tensor([0.2126, 0.7152, 0.0722])
    area_h = torch.sin((torch.arange(Hc, device=env_p.device, dtype=env_p.dtype) + 0.5) * (math.pi / Hc))[:, None]
    wpt = area_h * conf_f
    mun_e = (dirs * (ae * lw).sum(-1, keepdim=True) * wpt[..., None]).sum((0, 1))
    mun_t = (dirs * (at * lw).sum(-1, keepdim=True) * wpt[..., None]).sum((0, 1))
    l_dir = 1.0 - F.normalize(mun_e, dim=0).dot(F.normalize(mun_t, dim=0))
    # spherical gradient of luminance log radiance
    a = ae.mean(-1); b = at.mean(-1)
    w = wpt
    du = ((a - torch.roll(a, 1, dims=1)) - (b - torch.roll(b, 1, dims=1))).abs()
    dv = ((a[1:] - a[:-1]) - (b[1:] - b[:-1])).abs()
    wu = 0.5 * (w + torch.roll(w, 1, dims=1)); wv = 0.5 * (w[1:] + w[:-1])
    l_grad = ((du * wu).sum() + (dv * wv).sum()) / (w.sum().clamp_min(1e-8) * 2.0)
    # chromaticity preservation (normalised RGB per pixel, confidence weighted)
    ea = env_p / env_p.sum(-1, keepdim=True).clamp_min(1e-6)
    ta = target.detach() / target.detach().sum(-1, keepdim=True).clamp_min(1e-6)
    ce = F.interpolate(ea.permute(2, 0, 1)[None], size=(Hc, 2 * Hc), mode="area")[0].permute(1, 2, 0)
    ct = F.interpolate(ta.permute(2, 0, 1)[None], size=(Hc, 2 * Hc), mode="area")[0].permute(1, 2, 0)
    diffc = F.smooth_l1_loss(ce, ct, reduction="none", beta=0.05).mean(-1)
    l_chroma = (w * diffc).sum() / w.sum().clamp_min(1e-8)
    total = lam_multi * l_multi + lam_dir * l_dir + lam_grad * l_grad + lam_chroma * l_chroma
    comps.update({"dir": float(l_dir.detach().item()), "grad": float(l_grad.detach().item()),
                  "chroma": float(l_chroma.detach().item()), "total": float(total.detach().item())})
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


def make_prior_state(npz_path, rotate_deg=0.0, device="cuda", verbose=True):
    """Load prior state plus global reliability confidence."""
    d = np.load(npz_path, allow_pickle=False)
    state = _load_prior_state(npz_path, rotate_deg=rotate_deg, device=device, verbose=verbose)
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



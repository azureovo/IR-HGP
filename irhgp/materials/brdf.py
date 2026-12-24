"""Metallic-roughness Cook-Torrance PBR with Multiple Importance Sampling.

Direct lighting integral:
    L_o = E_{d ~ p_mix}[ L_i(d) (f_d(d) + f_s(d)) (N.d)_+ / p_mix(d) ]
with mixture sampling from
    * cosine-weighted hemisphere (diffuse),
    * GGX NDF half-vector sampling (specular),
    * environment map importance sampling (EnvLight pdf, refreshed when env changes).

BRDF:
    F0 = (1 - metallic) * 0.04 + metallic * base_color
    F  = F0 + (1 - F0)(1 - V.H)^5
    kd = (1 - metallic) * (1 - F)
    f_d = kd * base_color / pi
    f_s = D_GGX(N,H) * G_Smith(N,V,L) * F / (4 (N.V)(N.L))
Sampling distributions are built from detached roughness (importance sampling pdf is
independent of the optimisation parameters), so gradients of the estimator flow through
BRDF, visibility, environment and geometry without sampling bias.
"""
import math

import torch
import torch.nn.functional as F


def linear_to_srgb(x):
    x = x.clamp_min(0.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * torch.pow(x.clamp_min(1e-12), 1.0 / 2.4) - 0.055)


def srgb_to_linear(c):
    c = c.clamp_min(0.0)
    return torch.where(c <= 0.04045, c / 12.92, torch.pow((c + 0.055) / 1.055, 2.4))


def luminance(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _normalize(v, eps=1e-8):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def tangent_frame(N):
    """Orthonormal tangent frame (T1,T2,N) for normals [B,3]."""
    up = torch.where((N[..., 0].abs() < 0.9)[:, None],
                     torch.tensor([1.0, 0.0, 0.0], device=N.device, dtype=N.dtype).expand_as(N),
                     torch.tensor([0.0, 1.0, 0.0], device=N.device, dtype=N.dtype).expand_as(N))
    T1 = _normalize(torch.cross(N, up, dim=-1))
    T2 = torch.cross(N, T1, dim=-1)
    return T1, T2


def _strat_u(n, shape, device, dtype, stratified=True):
    if n <= 0:
        return torch.empty(*shape, 0, device=device, dtype=dtype)
    if stratified:
        base = (torch.arange(n, device=device, dtype=dtype) + torch.rand(*shape, 1, device=device, dtype=dtype)) / n
        return base
    return torch.rand(*shape, n, device=device, dtype=dtype)


def _qmc_2d(n, shape, device, dtype):
    """Deterministic 2D low-discrepancy grid (rank-1 lattice) for evaluation quadrature."""
    j = torch.arange(n, device=device, dtype=dtype)
    u1 = ((j + 0.5) / max(n, 1)).expand(*shape, n)
    # R2 / golden-ratio lattice in the second dimension
    u2 = (((j * 0.7548776662466927) + 0.5 / max(n, 1)) % 1.0).expand(*shape, n)
    return u1, u2


def sample_cosine(normals, n_s, stratified=True, qmc=False):
    """Cosine-weighted hemisphere directions + pdf cos/pi (B,n_s,3)."""
    B = normals.shape[0]
    dev, dt = normals.device, normals.dtype
    T1, T2 = tangent_frame(normals)
    if n_s <= 0:
        return torch.empty(B, 0, 3, device=dev, dtype=dt), torch.empty(B, 0, device=dev, dtype=dt)
    if qmc:
        u1, u2 = _qmc_2d(n_s, (B,), dev, dt)
    else:
        u1 = _strat_u(n_s, (B,), dev, dt, stratified)
        u2 = torch.rand(B, n_s, device=dev, dtype=dt)
    r = torch.sqrt(u1.clamp(0, 1))
    phi = 2.0 * math.pi * u2
    x = r * torch.cos(phi)
    y = r * torch.sin(phi)
    z = torch.sqrt((1.0 - u1).clamp(0, 1))
    dirs = x[..., None] * T1[:, None, :] + y[..., None] * T2[:, None, :] + z[..., None] * normals[:, None, :]
    pdf = z / math.pi
    return _normalize(dirs), pdf


def ggx_alpha(roughness):
    return (roughness.clamp_min(0.02).clamp_max(1.0) ** 2)


def ggx_D(NdotH, alpha):
    a2 = alpha * alpha
    denom = NdotH * NdotH * (a2 - 1.0) + 1.0
    return a2 / (math.pi * denom.clamp_min(1e-8) ** 2)


def smith_G1(NdotX, alpha):
    a2 = alpha * alpha
    return 2.0 * NdotX / (NdotX + torch.sqrt(a2 + (1.0 - a2) * NdotX * NdotX).clamp_min(1e-8)).clamp_min(1e-8)


def sample_ggx(normals, viewdirs, roughness_det, n_s, stratified=True, alpha_min=0.02, qmc=False):
    """NDF importance sampling of the GGX reflection lobe (B,n_s,3)."""
    B = normals.shape[0]
    dev, dt = normals.device, normals.dtype
    if n_s <= 0:
        return torch.empty(B, 0, 3, device=dev, dtype=dt)
    alpha = (roughness_det.clamp(min=alpha_min, max=1.0) ** 2)
    a2 = (alpha * alpha)
    if qmc:
        u1, u2 = _qmc_2d(n_s, (B,), dev, dt)
        u1 = u1.clamp(1e-6, 1.0 - 1e-6)
    else:
        u1 = _strat_u(n_s, (B,), dev, dt, stratified).clamp(1e-6, 1.0 - 1e-6)
        u2 = torch.rand(B, n_s, device=dev, dtype=dt)
    cos_h = torch.sqrt((1.0 - u1) / (1.0 + (a2[:, None] - 1.0) * u1)).clamp(1e-6, 1.0)
    sin_h = torch.sqrt((1.0 - cos_h * cos_h).clamp_min(0.0))
    phi = 2.0 * math.pi * u2
    hx = sin_h * torch.cos(phi)
    hy = sin_h * torch.sin(phi)
    T1, T2 = tangent_frame(normals)
    H = hx[..., None] * T1[:, None, :] + hy[..., None] * T2[:, None, :] + cos_h[..., None] * normals[:, None, :]
    V = viewdirs[:, None, :].expand_as(H)
    VdotH = (V * H).sum(-1, keepdim=True).clamp_min(1e-4)
    L = _normalize(2.0 * VdotH * H - V)
    return L


def brdf_terms(normals, viewdirs, dirs, base_color, roughness, metallic,
               coat_weight=None, coat_rough=None):
    """Evaluate metallic-roughness GGX BRDF + optional energy-conserving clearcoat.

    With coat_weight absent/zero this reduces to the base metallic-roughness BRDF.
    Clearcoat adds a dielectric secondary GGX lobe F_c=0.04+0.96(1-V.H)^5 whose
    Fresnel attenuation (1 - w_c F_c) is applied to the base diffuse/specular lobes;
    w_c in [0,1] is multiplied by the material-aware gate in the renderer, so a
    Gaussian can degrade to zero coat (w_c -> 0).
    """
    B, S = dirs.shape[0], dirs.shape[1]
    N = _normalize(normals)
    V = _normalize(viewdirs)
    NdotV_raw = (N * V).sum(-1, keepdim=True)
    N = N * torch.where(NdotV_raw >= 0, torch.ones_like(NdotV_raw), -torch.ones_like(NdotV_raw))
    NdotV = (N * V).sum(-1, keepdim=True).clamp_min(1e-5)
    L = _normalize(dirs)
    NdotL = (N[:, None, :] * L).sum(-1, keepdim=True).clamp_min(1e-5)
    H = _normalize(V[:, None, :] + L)
    NdotH = (N[:, None, :] * H).sum(-1, keepdim=True).clamp(1e-5, 1.0)
    VdotH = (V[:, None, :] * H).sum(-1, keepdim=True).clamp(1e-5, 1.0)
    rough = roughness.reshape(B, 1) if roughness.dim() == 1 else roughness.reshape(B, -1)[:, :1]
    metal = metallic.reshape(B, 1) if metallic.dim() == 1 else metallic.reshape(B, -1)[:, :1]
    alpha = ggx_alpha(rough)[:, :, None]  # [B,1,1]
    D = ggx_D(NdotH, alpha)
    G = smith_G1(NdotV[:, :, None], alpha) * smith_G1(NdotL, alpha)
    F0 = 0.04 * (1.0 - metal[:, :, None]) + base_color[:, None, :] * metal[:, :, None]
    F = F0 + (1.0 - F0) * torch.pow(1.0 - VdotH, 5.0)
    spec = D * G * F / (4.0 * NdotV[:, :, None] * NdotL).clamp_min(1e-6)
    kd = (1.0 - metal[:, :, None]) * (1.0 - F)
    diff = kd * base_color[:, None, :] / math.pi
    if coat_weight is not None:
        cw = coat_weight.reshape(B, 1) if coat_weight.dim() == 1 else coat_weight.reshape(B, -1)[:, :1]
        cw = cw.clamp(0.0, 1.0)[:, :, None]
        if coat_rough is None:
            cr = torch.full((B, 1), 0.12, device=rough.device, dtype=rough.dtype)
        else:
            cr = coat_rough.reshape(B, 1) if coat_rough.dim() == 1 else coat_rough.reshape(B, -1)[:, :1]
        cr = cr.clamp(0.04, 0.60)
        alpha_c = ggx_alpha(cr)[:, :, None]
        D_c = ggx_D(NdotH, alpha_c)
        G_c = smith_G1(NdotV[:, :, None], alpha_c) * smith_G1(NdotL, alpha_c)
        Fc = 0.04 + 0.96 * torch.pow(1.0 - VdotH, 5.0)
        att = (1.0 - cw * Fc).clamp(0.0, 1.0)
        coat_spec = D_c * G_c * Fc / (4.0 * NdotV[:, :, None] * NdotL).clamp_min(1e-6)
        diff = diff * att
        spec = spec * att + cw * coat_spec
    return diff, spec, NdotL[..., 0], NdotV[..., 0]


def _sample_env_qmc(envmap, B, n_e):
    """Deterministic stratified quantile sampling of the EnvLight lat-long PDF."""
    pdf = envmap._pdf.reshape(-1).float()
    H, W = envmap._pdf.shape[:2]
    cdf = torch.cumsum(pdf, dim=0)
    cdf = cdf / cdf[-1].clamp_min(1e-12)
    q = (torch.arange(n_e, device=pdf.device, dtype=pdf.dtype) + 0.5) / max(n_e, 1)
    idx = torch.searchsorted(cdf, q).clamp(max=pdf.numel() - 1).long()
    gx = ((idx % W + 0.5) / W) * 2 - 1
    gy = ((idx // W).float() + 0.5) / H
    sintheta, costheta = torch.sin(gy * math.pi), torch.cos(gy * math.pi)
    sinphi, cosphi = torch.sin(gx * math.pi), torch.cos(gx * math.pi)
    direction = torch.stack((sintheta * sinphi, costheta, -sintheta * cosphi), dim=-1)
    if envmap.transform is not None:
        direction = direction @ envmap.transform
    direction = direction[None].expand(B, n_e, 3)
    probability = envmap.light_pdf(direction).reshape(B, n_e)
    return direction, probability


def sample_incident_directions(normals, viewdirs, roughness_det, envmap, n_samples, fractions,
                               training=True, stratified=True):
    """Mixture sampling: cosine + GGX + env. Returns dirs [B,S,3], info dict (pdfs etc.)."""
    B = normals.shape[0]
    dev, dt = normals.device, normals.dtype
    fc, fg, fe = [float(x) for x in fractions]
    tot = max(fc + fg + fe, 1e-6)
    fc, fg, fe = fc / tot, fg / tot, fe / tot
    n_c = int(round(n_samples * fc))
    n_g = int(round(n_samples * fg))
    n_e = max(0, n_samples - n_c - n_g)
    if n_e == 0 and fe > 0:
        n_e = 1; n_c = max(0, n_c - 1)
    parts, pdfs_c, pdfs_g, pdfs_e = [], [], [], []
    qmc = not bool(training)
    if n_c > 0:
        dc, pc = sample_cosine(normals, n_c, stratified, qmc=qmc)
        parts.append(dc); pdfs_c.append(pc)
    if n_g > 0:
        dg = sample_ggx(normals, viewdirs, roughness_det, n_g, stratified, qmc=qmc)
        parts.append(dg)
    if n_e > 0:
        if not hasattr(envmap, "_pdf") or getattr(envmap, "_pdf_dirty", False):
            envmap.update_pdf()
            envmap._pdf_dirty = False
        if qmc:
            de, pe = _sample_env_qmc(envmap, B, n_e)
        else:
            de, pe = envmap.sample_light_directions(B, n_e, training)
        parts.append(de); pdfs_e.append(pe.reshape(B, n_e))
    dirs = torch.cat(parts, dim=1)  # [B,S,3]
    # recompute all pdfs on all directions
    N = _normalize(normals)
    V = _normalize(viewdirs)
    NdotV_raw = (N * V).sum(-1, keepdim=True)
    N = N * torch.where(NdotV_raw >= 0, torch.ones_like(NdotV_raw), -torch.ones_like(NdotV_raw))
    L = _normalize(dirs)
    NdotL = (N[:, None, :] * L).sum(-1, keepdim=True).clamp_min(0.0)
    p_cos = NdotL[..., 0] / math.pi
    # GGX pdf (NDF sampling) for all dirs
    Vd = V[:, None, :]
    H = _normalize(Vd + L)
    NdotH = (N[:, None, :] * H).sum(-1).clamp(1e-6, 1.0)
    VdotH = (Vd * H).sum(-1).clamp_min(1e-5)
    alpha = ggx_alpha(roughness_det).reshape(B, 1, 1) if roughness_det.dim() > 1 else ggx_alpha(roughness_det).reshape(B, 1, 1)
    D = ggx_D(NdotH, alpha[..., 0])
    p_ggx = (D * NdotH / (4.0 * VdotH)).clamp_min(0.0)
    p_ggx = torch.where(NdotL[..., 0] > 0, p_ggx, torch.zeros_like(p_ggx))
    # env pdf for all dirs (wrapper handles transform)
    try:
        p_env = envmap.light_pdf(L).reshape(B, -1).clamp_min(1e-8)
    except Exception:
        p_env = torch.full((B, dirs.shape[1]), 1.0 / (4.0 * math.pi), device=dev, dtype=dt)
    p_mix = (fc * p_cos + fg * p_ggx + fe * p_env).clamp_min(1e-6)
    return dirs, {"p_mix": p_mix, "p_cos": p_cos, "p_ggx": p_ggx, "p_env": p_env,
                  "NdotL": NdotL[..., 0], "counts": (n_c, n_g, n_e)}


def relight_local_indirect(trace_out, envmap, pipe, f0_base=0.04):
    """Approximate one-bounce radiance for relighting with metallic-aware BRDF."""
    alpha_t = trace_out["alpha"][..., None]
    feat = trace_out["feature"] / alpha_t.clamp_min(1e-6)
    normal_t = _normalize(trace_out["normal"])
    base_t, rough_t, metal_t = feat.split([3, 1, 1], dim=-1)
    metal_t = metal_t.clamp(0, 1)
    # caller attaches trace_out["dirs"] = incident directions
    wi = -trace_out["dirs"] if "dirs" in trace_out else None
    if wi is None:
        return torch.zeros_like(base_t)
    NdotV = (normal_t * wi).sum(-1, keepdim=True)
    N_fixed = normal_t * torch.where(NdotV >= 0, torch.ones_like(NdotV), -torch.ones_like(NdotV))
    NdotVc = (N_fixed * wi).sum(-1, keepdim=True).clamp_min(0.0)
    # diffuse via prefiltered cubemap
    diff_cube = envmap(N_fixed, mode="diffuse")
    diff = base_t * (1.0 - metal_t) * diff_cube
    # specular via prefiltered cubemap + split-sum approximation
    reflected = _normalize(2.0 * (N_fixed * wi).sum(-1, keepdim=True).clamp_min(0.0) * N_fixed - wi)
    spec_l = envmap(reflected, roughness=rough_t.clamp(0.04, 1.0), mode="specular")
    f0 = 0.04 * (1.0 - metal_t) + base_t * metal_t
    try:
        import nvdiffrast.torch as dr
        fg_uv = torch.cat([NdotVc, rough_t], -1).clamp(0, 1)
        fg = dr.texture(trace_out["FG_LUT"], fg_uv.reshape(1, -1, 1, 2).contiguous(),
                        filter_mode="linear", boundary_mode="clamp").reshape(*fg_uv.shape)
        spec = spec_l * (f0 * fg[..., 0:1] + fg[..., 1:2] * (1.0 - metal_t))
    except Exception:
        spec = spec_l * f0
    local = (diff + spec) * alpha_t
    if getattr(pipe, "wo_indirect_relight", False):
        local = torch.zeros_like(local)
    return local

"""Stage-1 (Ref-Gaussian) geometry loading and physically-informed material initialisation.

IRGS `restore_from_refgs` resets every Gaussian's base_color,
roughness and metallic to constants and discards the material parameters already learned in
the geometry stage.  This module loads the geometry checkpoint without discarding those
fields and blends them with robust alternatives:

  * base_color: blend of RefGS base_colour map and low-frequency SH DC colour
    (`SH_C0 * f_dc + 0.5`), robustly clamped into the valid activation range, to reduce
    highlight contamination ("baking") in albedo.
  * metallic: blend of RefGS metallic map with the constant prior (keeps optimisation freedom).
  * roughness: blend of RefGS roughness map with the constant prior, clamped away from 0/1.
  * geometry/opacity/rotation/scaling/SH features are loaded verbatim as the shared geometry.
"""
import json

import torch


SH_C0 = 0.28209479177387814


def _inv_sigmoid(x):
    x = x.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(x / (1.0 - x))


def _inv_base_color(y):
    v = ((y - 0.03) / 0.77).clamp(1e-4, 1.0 - 1e-4)
    return _inv_sigmoid(v)


def load_refgs_geometry(gaussians, ckpt_path, init_roughness=0.6, init_metallic=0.2,
                        init_base_color=0.3, mat_init="refgs_blend",
                        blend_base_refgs=0.7, blend_sh=0.3, blend_metal=0.7, blend_rough=0.7,
                        verbose=True):
    """Load Ref-Gaussian geometry + initialise materials; returns (init_stats, anchor_dict)."""
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    model_args = ck[0] if isinstance(ck, tuple) else ck
    n = len(model_args)
    if n == 26:
        (self_sh, xyz, _refl, metallic_raw, rough_raw, base_raw, _diffuse_col,
         features_dc, features_rest, indirect_dc, indirect_rest, _ind_asg,
         visibility_dc, visibility_rest, scaling, rotation, opacity,
         normal1, normal2, max_radii2D, _xyz_grad, _normal_grad, _denom,
         opt_dict, env_dict, spatial) = model_args
        mask_metal = metallic_raw[..., 0] if metallic_raw.dim() > 1 else metallic_raw
        mask_rough = rough_raw[..., 0] if rough_raw.dim() > 1 else rough_raw
        mask_base = base_raw
    elif n == 19:
        (self_sh, xyz, metallic_raw, rough_raw, base_raw, features_dc, features_rest,
         indirect_dc, indirect_rest, scaling, rotation, opacity, max_radii2D,
         xyz_grad, denom, opt_dict, env_1, env_2, spatial) = model_args
        # shapes observed: metallic (N,1), roughness (N,1), base (N,3)
        mask_metal = metallic_raw.reshape(-1)
        mask_rough = rough_raw.reshape(-1)
        mask_base = base_raw
    else:
        raise RuntimeError(f"unsupported Ref-Gaussian checkpoint layout (len={n})")

    def _cuda(t):
        return t.detach().to("cuda", dtype=torch.float32).clone()

    xyz = _cuda(xyz)
    scaling = _cuda(scaling)
    rotation = _cuda(rotation)
    opacity = _cuda(opacity)
    features_dc = _cuda(features_dc)
    features_rest = _cuda(features_rest)
    if max_radii2D is not None:
        gaussians.max_radii2D = _cuda(max_radii2D).reshape(-1)
    gaussians.spatial_lr_scale = float(spatial)
    gaussians.active_sh_degree = int(self_sh)
    gaussians._xyz = torch.nn.Parameter(xyz.requires_grad_(True))
    gaussians._scaling = torch.nn.Parameter(scaling.requires_grad_(True))
    gaussians._rotation = torch.nn.Parameter(rotation.requires_grad_(True))
    gaussians._opacity = torch.nn.Parameter(opacity.requires_grad_(True))
    gaussians._features_dc = torch.nn.Parameter(features_dc.requires_grad_(True))
    gaussians._features_rest = torch.nn.Parameter(features_rest.requires_grad_(True))

    N = xyz.shape[0]
    m_ref = torch.sigmoid(_cuda(mask_metal).reshape(N))
    r_ref = torch.sigmoid(_cuda(mask_rough).reshape(N))
    b_ref = torch.sigmoid(_cuda(mask_base).reshape(N, 3)) * 0.77 + 0.03
    # low-frequency SH colour for robust albedo initialisation
    if features_dc.dim() == 3:
        if features_dc.shape[-1] == 3:
            fdc = features_dc[:, 0, :].reshape(N, 3)   # [N,1,3] coeff-major layout
        elif features_dc.shape[1] == 3:
            fdc = features_dc[:, :, 0].reshape(N, 3)
        else:
            fdc = features_dc.transpose(1, 2)[:, 0, :].reshape(N, 3)
    else:
        fdc = features_dc.reshape(N, 3)
    sh_rgb = (SH_C0 * fdc + 0.5).clamp(0.0, 1.0)
    # robust guard: very bright SH DC is likely a baked highlight; cap its influence
    lum_sh = 0.2126 * sh_rgb[:, 0] + 0.7152 * sh_rgb[:, 1] + 0.0722 * sh_rgb[:, 2]
    sh_rgb = torch.where((lum_sh > 0.85)[:, None], sh_rgb.clamp_max(0.75), sh_rgb)

    neg_base = torch.full((N, 3), init_base_color, device="cuda", dtype=torch.float32)
    neg_metal = torch.full((N,), init_metallic, device="cuda", dtype=torch.float32)
    neg_rough = torch.full((N,), init_roughness, device="cuda", dtype=torch.float32)

    if mat_init == "constant":
        b_new, m_new, r_new = neg_base, neg_metal, neg_rough
    elif mat_init == "refgs_blend":
        base_refgs = blend_base_refgs * b_ref + (1.0 - blend_base_refgs) * neg_base
        b_new = ((1.0 - blend_sh) * base_refgs + blend_sh * sh_rgb).clamp(0.03, 0.8)
        m_new = (blend_metal * m_ref + (1.0 - blend_metal) * neg_metal).clamp(0.0, 1.0)
        r_new = (blend_rough * r_ref + (1.0 - blend_rough) * neg_rough).clamp(0.04, 0.96)
    elif mat_init == "refgs":
        b_new = (0.7 * b_ref + 0.3 * sh_rgb).clamp(0.03, 0.8)
        m_new = m_ref.clamp(0.0, 1.0)
        r_new = r_ref.clamp(0.04, 0.96)
    else:
        raise ValueError(mat_init)

    gaussians._base_color = torch.nn.Parameter(_inv_base_color(b_new))
    gaussians._metallic = torch.nn.Parameter(_inv_sigmoid(m_new).reshape(N, 1))
    gaussians._roughness = torch.nn.Parameter(_inv_sigmoid(r_new).reshape(N, 1))

    stats = {
        "n_points": int(N), "ckpt_layout": n, "mat_init": mat_init,
        "base_color_mean": float(b_new.mean().item()),
        "base_color_p95": float(torch.quantile(b_new, 0.95).item()),
        "metallic_mean": float(m_new.mean().item()),
        "metallic_frac_gt_05": float((m_new > 0.5).float().mean().item()),
        "roughness_mean": float(r_new.mean().item()),
        "roughness_p10": float(torch.quantile(r_new, 0.1).item()),
        "roughness_p90": float(torch.quantile(r_new, 0.9).item()),
        "refgs_metallic_mean": float(m_ref.mean().item()),
        "refgs_roughness_mean": float(r_ref.mean().item()),
        "refgs_base_color_mean": float(b_ref.mean().item()),
        "blend": {"base_refgs": blend_base_refgs, "sh": blend_sh, "metal": blend_metal,
                  "rough": blend_rough},
    }
    anchor = {"xyz": xyz.detach().clone(), "scaling": scaling.detach().clone(),
              "rotation": rotation.detach().clone(), "opacity": opacity.detach().clone()}
    if verbose:
        print("[geom-init]", json.dumps(stats))
    return stats, anchor

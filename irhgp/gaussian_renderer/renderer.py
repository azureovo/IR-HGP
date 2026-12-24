"""IR-HGP renderer: 2DGS G-buffer, metallic-roughness + optional clearcoat PBR, MIS and hybrid visibility."""
import math
import os

import torch
import torch.nn.functional as F

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from irhgp.materials.brdf import (brdf_terms, linear_to_srgb, sample_incident_directions,
                  relight_local_indirect, _normalize)


def rasterize(vp_cam, pc, pipe, bg_color):
    tanfovx = math.tan(vp_cam.FoVx * 0.5)
    tanfovy = math.tan(vp_cam.FoVy * 0.5)
    H, W = int(vp_cam.image_height), int(vp_cam.image_width)
    rs = GaussianRasterizationSettings(
        image_height=H, image_width=W, tanfovx=tanfovx, tanfovy=tanfovy,
        bg=torch.zeros_like(bg_color), scale_modifier=1.0,
        viewmatrix=vp_cam.world_view_transform, projmatrix=vp_cam.full_proj_transform,
        sh_degree=pc.active_sh_degree, campos=vp_cam.camera_center,
        prefiltered=False, debug=pipe.debug,
    )
    rasterizer = GaussianRasterizer(raster_settings=rs)
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass
    base_color = pc.get_base_color
    roughness = pc.get_rough
    metallic = pc.get_metallic
    features = torch.cat([base_color, roughness, metallic], dim=-1)  # [N,5]
    contrib, rendered_image, rendered_features, radii, allmap = rasterizer(
        means3D=pc.get_xyz, means2D=screenspace_points, shs=pc.get_features,
        colors_precomp=None, features=features, opacities=pc.get_opacity,
        scales=pc.get_scaling, rotations=pc.get_rotation, cov3D_precomp=None,
    )
    render_alpha = allmap[1:2]
    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1, 2, 0) @ (vp_cam.world_view_transform[:3, :3].T)).permute(2, 0, 1)
    render_depth_median = torch.nan_to_num(allmap[5:6], 0, 0)
    render_depth_expected = torch.nan_to_num(allmap[0:1] / render_alpha, 0, 0)
    render_dist = allmap[6:7]
    surf_depth = render_depth_expected * (1 - pipe.depth_ratio) + pipe.depth_ratio * render_depth_median
    points = surf_depth.permute(1, 2, 0) * vp_cam.rays_d_hw_unnormalized + vp_cam.camera_center
    surf_normal = torch.zeros_like(points)
    dx = points[2:, 1:-1] - points[:-2, 1:-1]
    dy = points[1:-1, 2:] - points[1:-1, :-2]
    surf_normal[1:-1, 1:-1, :] = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    surf_normal = surf_normal.permute(2, 0, 1) * render_alpha.detach()
    normal_map = render_normal.permute(1, 2, 0) / render_alpha.permute(1, 2, 0).clamp_min(1e-6)
    normal_map = F.normalize(normal_map, dim=-1)
    normal_map_geom = normal_map
    normal_delta_map = None
    N = pc.get_xyz.shape[0]
    dn_param = getattr(pc, "_normal_res", None)
    if dn_param is not None:
        dn_max = float(getattr(pc, "_normal_res_max", 0.035))
        dn_mode = str(getattr(pc, "_normal_res_mode", "tanh"))
        if dn_mode == "tangent":
            from utils.general_utils import build_rotation
            Ngeom = F.normalize(build_rotation(pc._rotation)[:, :, 2], dim=-1)
            up = torch.where((Ngeom[:, 0].abs() < 0.9)[:, None],
                             torch.tensor([1.0, 0.0, 0.0], device=Ngeom.device, dtype=Ngeom.dtype).expand_as(Ngeom),
                             torch.tensor([0.0, 1.0, 0.0], device=Ngeom.device, dtype=Ngeom.dtype).expand_as(Ngeom))
            T1 = F.normalize(torch.cross(Ngeom, up, dim=-1), dim=-1)
            T2 = torch.cross(Ngeom, T1, dim=-1)
            uv = dn_param
            nrm = uv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            ang = dn_max * torch.tanh(nrm)
            vec = uv / nrm * ang
            delta = vec[:, 0:1] * T1 + vec[:, 1:2] * T2
        elif dn_mode == "clamp":
            delta = dn_param.clamp(-dn_max, dn_max)
        else:
            delta = dn_max * torch.tanh(dn_param)
    else:
        delta = torch.zeros(N, 3, device=pc._xyz.device, dtype=pc._xyz.dtype)
    cw_raw = getattr(pc, "_coat_weight", None)
    cr_raw = getattr(pc, "_coat_rough", None)
    gate_pc = spec_gate_from_materials(pc.get_rough.reshape(-1), pc.get_metallic.reshape(-1)).reshape(-1, 1)
    if cw_raw is not None:
        coat_w = torch.sigmoid(cw_raw).reshape(-1, 1) * (0.25 + 0.75 * gate_pc)
    else:
        coat_w = torch.zeros(N, 1, device=pc._xyz.device, dtype=pc._xyz.dtype)
    if cr_raw is not None:
        coat_r = torch.sigmoid(cr_raw).reshape(-1, 1).clamp(0.04, 0.6)
    else:
        coat_r = torch.full((N, 1), 0.12, device=pc._xyz.device, dtype=pc._xyz.dtype)
    feats2 = torch.cat([delta, coat_w, coat_r], dim=-1)
    screens2 = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    _, _, rf2, _, _ = rasterizer(
        means3D=pc.get_xyz, means2D=screens2, shs=pc.get_features,
        colors_precomp=None, features=feats2, opacities=pc.get_opacity,
        scales=pc.get_scaling, rotations=pc.get_rotation, cov3D_precomp=None,
    )
    delta_map = rf2[0:3].permute(1, 2, 0) / render_alpha.permute(1, 2, 0).clamp_min(1e-6)
    normal_map = F.normalize(normal_map + delta_map, dim=-1)
    normal_delta_map = delta_map
    coat_w_map = (rf2[3:4] / render_alpha).clamp(0.0, 1.0)
    coat_r_map = (rf2[4:5] / render_alpha).clamp(0.04, 0.60)
    bc, rg, mt = rendered_features.split([3, 1, 1], dim=0)
    return {
        "contrib": contrib, "rendered_image": rendered_image, "rendered_features": rendered_features,
        "radii": radii, "allmap": allmap, "screenspace_points": screenspace_points,
        "render_alpha": render_alpha, "render_normal": render_normal, "normal_map": normal_map,
        "normal_map_geom": normal_map_geom, "normal_delta_map": normal_delta_map,
        "surf_normal": surf_normal, "surf_depth": surf_depth, "points": points,
        "base_color_map": bc, "roughness_map": rg, "metallic_map": mt,
        "coat_weight_map": coat_w_map, "coat_rough_map": coat_r_map,
        "rend_dist": render_dist, "render_depth_median": render_depth_median,
        "render_depth_expected": render_depth_expected,
    }


def _ensure_env_pdf(envmap):
    if not hasattr(envmap, "_pdf") or getattr(envmap, "_pdf_dirty", False):
        envmap.update_pdf()
        envmap._pdf_dirty = False


def spec_gate_from_materials(roughness, metallic):
    """Continuous material-aware specular confidence C_specular in [0,1] (detached).

    Low roughness and metallic increase specular confidence; rough/dielectric diffuse
    surfaces get low gate so their specular degrees of freedom are reduced.
    """
    rough = roughness.detach().clamp(0.0, 1.0)
    metal = metallic.detach().clamp(0.0, 1.0)
    t = ((rough - 0.12) / 0.43).clamp(0.0, 1.0)
    r_score = 1.0 - t * t * (3.0 - 2.0 * t)
    return (0.65 * r_score + 0.35 * metal).clamp(0.05, 0.95)


def _shade_chunk(base, rough, metal, normals, positions, viewdirs, pc, pipe, cfg, envmap,
                 relight, training, camera_center, track_vis, coat_w=None, coat_r=None):
    _ensure_env_pdf(envmap)
    n_samp = int(cfg.num_samples)
    fracs = getattr(cfg, "active_sampling_fractions", None)
    if fracs is None:
        fracs = cfg.sampling_fractions
    dirs, info = sample_incident_directions(
        normals, viewdirs, rough.detach(), envmap, n_samp,
        fracs, training=training, stratified=getattr(cfg, "stratified", True))
    L_env = envmap(dirs, mode="pure_env")
    f_d, f_s, NdotL, NdotV = brdf_terms(normals, viewdirs, dirs, base, rough, metal,
                                          coat_weight=coat_w, coat_rough=coat_r)
    # NOTE: the OptiX Gaussian tracer indexes its ``features`` input by Gaussian index
    # (it returns transmittance-inside-alpha averaged per-Gaussian features along the ray),
    # so this must be a [N_gaussians, 5] per-Gaussian tensor, NOT the per-pixel G-buffer.
    features = torch.cat([pc.get_base_color, pc.get_rough.reshape(-1, 1),
                          pc.get_metallic.reshape(-1, 1)], dim=-1)  # [N,5]
    tmin = pipe.light_t_min
    if os.environ.get("IRHGP_DEBUG_TRACE"):
        ro = positions.unsqueeze(1) + dirs * tmin
        print("[dbg trace] B,S", base.shape[0], dirs.shape[1],
              "ro_finite", bool(torch.isfinite(ro).all()), "ro_absmax", float(ro.abs().max()),
              "dirs_finite", bool(torch.isfinite(dirs).all()), "dirs_norm_minmax", (float(dirs.norm(dim=-1).min()), float(dirs.norm(dim=-1).max())),
              "feat_finite", bool(torch.isfinite(features).all()),
              "gfeat_finite", bool(torch.isfinite(torch.cat([pc.get_base_color, pc.get_rough, pc.get_metallic], -1)).all()),
              "pos", tuple(positions.shape), "features", tuple(features.shape), flush=True)
    trace_out = pc.trace(positions.unsqueeze(1) + dirs * tmin, dirs, features=features,
                         camera_center=camera_center)
    trace_out["dirs"] = dirs
    trace_alpha = trace_out["alpha"]
    hv = getattr(cfg, "hybrid_vis", None)
    V_gauss = (1.0 - trace_alpha).clamp(0, 1)
    hb = float(getattr(cfg, "hybrid_blend", 1.0))
    if hv is not None and hb > 1e-6:
        V_h = hv(positions, dirs, trace_alpha, tmin=tmin,
                 scene_scale=getattr(cfg, "scene_scale", 1.0), track=track_vis)
        V = (1.0 - hb) * V_gauss + hb * V_h
        ls = getattr(hv, "last_stats", {})
        v_m = ls.get("vm", float("nan"))
        v_g = ls.get("vg", float("nan"))
    else:
        V = V_gauss
        v_m = v_g = float("nan")
    L_sh = trace_out["color"]
    L_phys = None
    if relight or getattr(cfg, "physical_indirect_blend", 0.0) > 0 or getattr(cfg, "return_ind_components", False):
        L_phys = relight_local_indirect(trace_out, envmap, pipe)
    if relight:
        L_ind = L_phys
    else:
        b_ind = float(getattr(cfg, "physical_indirect_blend", 0.0))
        if b_ind > 0 and L_phys is not None:
            L_ind = (1.0 - b_ind) * L_sh + b_ind * L_phys
        else:
            L_ind = L_sh
        if pipe.wo_indirect:
            L_ind = torch.zeros_like(L_ind)
        if pipe.detach_indirect:
            V = V.detach()
            L_ind = L_ind.detach()
    incident = V.unsqueeze(-1) * L_env + L_ind
    w = (NdotL / info["p_mix"]).unsqueeze(-1)
    diffuse = (incident * f_d * w).mean(1)
    specular = (incident * f_s * w).mean(1)
    return {
        "diffuse": diffuse, "specular": specular, "total": diffuse + specular,
        "light_direct": (V.unsqueeze(-1) * L_env).mean(1),
        "light_indirect": L_ind.mean(1),
        "visibility": V.mean(1),
        "vis_gauss_mean": (1 - trace_alpha).clamp(0, 1).mean(1),
        "vis_mesh_mean": torch.full_like(V.mean(1), v_m),
        "n_env": L_env.shape[1],
        "ind_phys": L_phys if L_phys is not None else L_sh,
        "ind_sh": L_sh,
    }


def shade_pixels(base, rough, metal, normals, positions, viewdirs, pc, pipe, cfg, envmap,
                 relight=False, training=False, camera_center=None, track_vis=False,
                 chunk_pixels=None, coat_w=None, coat_r=None):
    B = base.shape[0]
    if chunk_pixels is None:
        chunk_pixels = int(getattr(cfg, "chunk_pixels", 8192))
    outs = []
    stats = {"vhy": [], "vm": [], "vg": []}
    for i in range(0, B, chunk_pixels):
        j = min(B, i + chunk_pixels)
        o = _shade_chunk(base[i:j], rough[i:j], metal[i:j], normals[i:j], positions[i:j], viewdirs[i:j],
                         pc, pipe, cfg, envmap, relight, training, camera_center, track_vis,
                         coat_w=(coat_w[i:j] if coat_w is not None else None),
                         coat_r=(coat_r[i:j] if coat_r is not None else None))
        outs.append(o)
    res = {k: torch.cat([o[k] for o in outs], 0) for k in outs[0] if torch.is_tensor(outs[0][k])}
    return res


def _highlight_sampling_mask(vp_cam, gb, fg_loss, n_pix, rough_map, metal_map, normals, H, W):
    """Highlight/error/edge-aware foreground pixel sampling (training only, no GT test data)."""
    from irhgp.materials.brdf import luminance, linear_to_srgb
    dev = fg_loss.device
    n_total = int(fg_loss.sum().item())
    if n_total <= n_pix:
        return fg_loss
    with torch.no_grad():
        gt = vp_cam.original_image.permute(1, 2, 0).clamp(0, 1)
        lum = luminance(gt)
        fg = fg_loss
        fg_lum = lum[fg]
        hl_thr = max(0.45, float(torch.quantile(fg_lum.detach(), 0.85).item()))
        highlight = fg & (lum >= hl_thr) & ((rough_map < 0.45) | (metal_map > 0.25))
        sh_srgb = linear_to_srgb(gb["rendered_image"].clamp_min(0)).clamp(0, 1).permute(1, 2, 0)
        err = (sh_srgb - gt).abs().mean(-1)
        err_thr = float(torch.quantile(err[fg].detach(), 0.80).item())
        err_mask = fg & (err >= err_thr)
        nrm = F.normalize(normals, dim=-1)
        edge = torch.zeros(H, W, device=dev)
        edge[1:, :] += (nrm[1:, :, :] - nrm[:-1, :, :]).norm(dim=-1)
        edge[:, 1:] += (nrm[:, 1:, :] - nrm[:, :-1, :]).norm(dim=-1)
        edge[1:, :] += (rough_map[1:, :] - rough_map[:-1, :]).abs()
        edge[:, 1:] += (rough_map[:, 1:] - rough_map[:, :-1]).abs()
        edge_thr = float(torch.quantile(edge[fg].detach(), 0.88).item())
        edge_mask = fg & (edge >= edge_thr)
        chosen = torch.zeros(H * W, dtype=torch.bool, device=dev)

        def take(mask_b, k):
            if k <= 0:
                return
            idx = mask_b.reshape(-1).nonzero(as_tuple=False).reshape(-1)
            avail = idx[~chosen[idx]]
            if avail.numel() > k:
                perm = torch.randperm(avail.numel(), device=dev)[:k]
                avail = avail[perm]
            chosen[avail] = True

        n_hl = int(round(0.25 * n_pix))
        n_err = int(round(0.15 * n_pix))
        n_edge = int(round(0.10 * n_pix))
        take(highlight, n_hl)
        take(err_mask & ~highlight, n_err)
        take(edge_mask & ~(highlight | err_mask), n_edge)
        rem = n_pix - int(chosen.sum().item())
        if rem > 0:
            fg_idx = fg.reshape(-1).nonzero(as_tuple=False).reshape(-1)
            avail = fg_idx[~chosen[fg_idx]]
            if avail.numel() > rem:
                perm = torch.randperm(avail.numel(), device=dev)[:rem]
                avail = avail[perm]
            chosen[avail] = True
        if int(chosen.sum().item()) < min(n_pix, n_total):
            return fg
        return chosen.reshape(H, W)


def render_scene(vp_cam, pc, pipe, bg_color, cfg, iteration=-1, training=False, relight=False,
                 env_override=None, patch_rect=None):
    """Render selected pixels (random subset or spatial patch) or full foreground."""
    gb = rasterize(vp_cam, pc, pipe, bg_color)
    H, W = int(vp_cam.image_height), int(vp_cam.image_width)
    alpha = gb["render_alpha"][0]
    envmap = env_override if env_override is not None else pc.get_envmap
    gt_mask = vp_cam.mask[0].bool() if getattr(vp_cam, "mask", None) is not None else None
    fg = alpha > 0
    valid_geo = torch.isfinite(gb["points"]).all(-1) & (gb["normal_map"].norm(dim=-1) > 1e-3)
    if training:
        fg_train = (alpha > float(getattr(cfg, "pixel_alpha_thr", 0.5))) & valid_geo
        fg_loss = fg_train & gt_mask if gt_mask is not None else fg_train
    else:
        fg_loss = fg & gt_mask if gt_mask is not None else fg
    patch_box = None
    if training and patch_rect is not None:
        y0, x0, y1, x1 = patch_rect
        patch_box = (y0, x0, y1, x1)
        region = torch.zeros(H, W, dtype=torch.bool, device=alpha.device)
        region[y0:y1, x0:x1] = True
        mask = region & fg
    elif training:
        base_map0 = gb["base_color_map"].permute(1, 2, 0)
        rough_map0 = gb["roughness_map"][0]
        metal_map0 = gb["metallic_map"][0]
        normals0 = gb["normal_map"]
        n_pix = int(getattr(cfg, "train_pixels", 1024))
        if getattr(cfg, "highlight_sampling", False):
            mask = _highlight_sampling_mask(vp_cam, gb, fg_loss, n_pix, rough_map0, metal_map0, normals0, H, W)
        else:
            idx_all = fg_loss.reshape(-1).nonzero(as_tuple=False).reshape(-1) if fg_loss.any() else fg.reshape(-1).nonzero(as_tuple=False).reshape(-1)
            if idx_all.numel() > n_pix:
                sel = torch.randperm(idx_all.numel(), device=alpha.device)[:n_pix]
                idx = idx_all[sel]
            else:
                idx = idx_all
            mask = torch.zeros(H * W, dtype=torch.bool, device=alpha.device)
            if idx.numel() > 0:
                mask[idx] = True
            mask = mask.reshape(H, W)
    else:
        mask = fg & valid_geo

    base_map = gb["base_color_map"].permute(1, 2, 0)
    rough_map = gb["roughness_map"][0]
    metal_map = gb["metallic_map"][0]
    coat_w_map = gb["coat_weight_map"][0]
    coat_r_map = gb["coat_rough_map"][0]
    gate_map = spec_gate_from_materials(rough_map, metal_map)
    normals = gb["normal_map"]
    points = gb["points"]
    _rd = vp_cam.rays_d_hw_unnormalized
    w_o = -(F.normalize(_rd, dim=-1))
    B = int(mask.sum().item())
    if training and getattr(cfg, "material_gate_sampling", False):
        if B > 0:
            g_mean = float(gate_map[mask].mean().item())
        else:
            g_mean = 0.3
        # diffuse -> more cosine; specular -> more GGX/env; continuous and sums to 1
        cfg.active_sampling_fractions = [0.35 - 0.17 * g_mean, 0.35 + 0.10 * g_mean, 0.30 + 0.07 * g_mean]
    else:
        cfg.active_sampling_fractions = None
    if B > 0:
        nm_sel = normals[mask]
        bad = nm_sel.norm(dim=-1) <= 1e-4
        if bad.any():
            nm_sel = nm_sel.clone()
            nm_sel[bad] = torch.tensor([0.0, 0.0, 1.0], device=nm_sel.device, dtype=nm_sel.dtype)
        res = shade_pixels(base_map[mask], rough_map[mask], metal_map[mask], nm_sel,
                           points[mask], w_o[mask], pc, pipe, cfg, envmap,
                           relight=relight, training=training, camera_center=vp_cam.camera_center,
                           track_vis=bool(getattr(cfg, "track_vis", False)),
                           chunk_pixels=getattr(cfg, "chunk_pixels", 8192),
                           coat_w=coat_w_map[mask], coat_r=coat_r_map[mask])
    else:
        z = torch.zeros(0, 3, device=alpha.device)
        res = {"diffuse": z, "specular": z, "total": z, "light_direct": z, "light_indirect": z,
               "visibility": z[:, 0], "vis_gauss_mean": z[:, 0], "vis_mesh_mean": z[:, 0], "n_env": 0}

    def _fill(vals, C):
        m = torch.zeros((H, W, C), dtype=vals.dtype, device=vals.device)
        if vals.shape[0] > 0:
            m[mask] = vals
        return m.permute(2, 0, 1)

    diff_map = _fill(res["diffuse"], 3)
    spec_map = _fill(res["specular"], 3)
    total_map = diff_map + spec_map
    dir_map = _fill(res["light_direct"], 3)
    ind_map = _fill(res["light_indirect"], 3)
    vis_map = _fill(res["visibility"].reshape(-1, 1), 1)
    srgb_lin = linear_to_srgb(total_map.clamp_min(0)).clamp(0, 1)
    render = srgb_lin * gb["render_alpha"] + bg_color[:, None, None] * (1 - gb["render_alpha"])
    sh_srgb = linear_to_srgb(gb["rendered_image"].clamp_min(0)).clamp(0, 1)
    render_sh = sh_srgb + bg_color[:, None, None] * (1 - gb["render_alpha"])
    out = {
        "render": render, "render_sh": render_sh,
        "render_linear_map": total_map, "diffuse_map": diff_map, "specular_map": spec_map,
        "direct_map": dir_map, "indirect_map": ind_map, "visibility_map": vis_map,
        "base_color_linear_map": gb["base_color_map"] * gb["render_alpha"],
        "base_color_srgb_map": linear_to_srgb(gb["base_color_map"].clamp_min(0)).clamp(0, 1) * gb["render_alpha"],
        "roughness_map": gb["roughness_map"] * gb["render_alpha"],
        "metallic_map": gb["metallic_map"] * gb["render_alpha"],
        "coat_weight_map": gb["coat_weight_map"] * gb["render_alpha"],
        "coat_rough_map": gb["coat_rough_map"] * gb["render_alpha"],
        "rend_normal": gb["render_normal"], "surf_normal": gb["surf_normal"],
        "normal_map": gb["normal_map"], "surf_depth": gb["surf_depth"],
        "rend_alpha": gb["render_alpha"], "rend_dist": gb["rend_dist"],
        "mask": mask, "fg_mask": fg, "patch_box": patch_box,
        "spec_gate_map": _fill(gate_map[mask].reshape(-1, 1), 1) if B > 0 else torch.zeros((1, H, W), device=alpha.device),
        "viewspace_points": gb["screenspace_points"], "visibility_filter": gb["radii"] > 0,
        "radii": gb["radii"],
        # per-selected-pixel arrays for losses
        "ray_linear": res["total"],
        "ray_diffuse": res["diffuse"],
        "ray_specular": res["specular"],
        "ray_alpha": alpha[mask],
        "ray_visibility": res["visibility"],
        "ray_vis_gauss": res["vis_gauss_mean"],
        "ray_vis_mesh": res["vis_mesh_mean"],
        "ray_ind_phys": res["ind_phys"],
        "ray_ind_sh": res["ind_sh"],
        "ray_spec_gate": gate_map[mask] if B > 0 else torch.zeros((0,), device=alpha.device),
    }
    if patch_box is not None:
        y0, x0, y1, x1 = patch_box
        out["patch_srgb_render"] = render[:, y0:y1, x0:x1]
        out["patch_srgb_gt"] = vp_cam.original_image.cuda()[:, y0:y1, x0:x1]
        out["patch_box"] = patch_box
    return out


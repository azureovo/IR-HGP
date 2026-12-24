"""Controlled IRGS rendering path extended with HVD, PARC-ready linear output and
optional SH indirect illumination.  Derived from vendor/IRGS/gaussian_renderer/__init__.py
(Copyright (C) 2023, Inria / GRAPHDECO; non-commercial research licence, see
vendor/IRGS/LICENSE.md).  Attributes not needed by the public re-implementation are
kept so that the baseline path reproduces IRGS behaviour when all switches are off.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from utils.graphics_utils import rgb_to_srgb
from gaussian_renderer import GGX_specular, sample_incident_rays


def _build_incident_rays(normals, pc, pipe, training):
    """Replicates IRGS rendering_equation incident direction sampling (with pdf mixing)."""
    envmap = pc.get_envmap
    B = normals.shape[0]
    if pipe.diffuse_sample_num > 0 and pipe.light_sample_num == 0:
        incident_dirs, incident_areas = sample_incident_rays(normals, training, pipe.diffuse_sample_num)
    elif pipe.diffuse_sample_num > 0 and pipe.light_sample_num > 0:
        if not hasattr(envmap, "_pdf"):
            envmap.update_pdf()
        p_diffuse = pipe.diffuse_sample_num / (pipe.diffuse_sample_num + pipe.light_sample_num)
        p_light = pipe.light_sample_num / (pipe.diffuse_sample_num + pipe.light_sample_num)
        diffuse_directions, diffuse_areas = sample_incident_rays(normals, training, pipe.diffuse_sample_num)
        diffuse_pdfs = 1.0 / diffuse_areas
        light_directions, light_pdfs = envmap.sample_light_directions(B, pipe.light_sample_num, training)
        diffuse_pdfs_light = 1.0 / (2 * np.pi)
        light_pdfs_diffuse = envmap.light_pdf(diffuse_directions)
        diffuse_pdfs = diffuse_pdfs * p_diffuse + light_pdfs_diffuse * p_light
        light_pdfs = diffuse_pdfs_light * p_diffuse + light_pdfs * p_light
        incident_dirs = torch.cat([diffuse_directions, light_directions], dim=1)
        incident_pdfs = torch.cat([diffuse_pdfs, light_pdfs], dim=1)
        incident_areas = 1.0 / incident_pdfs.clamp_min(1e-6)
    else:
        raise NotImplementedError("need diffuse_sample_num > 0")
    return incident_dirs, incident_areas


def shading_equation(base_color, roughness, normals, position, viewdirs, pc, pipe, cfg,
                     training=False, relight=False, camera_center=None, env_override=None):
    """IRGS PBR integration with mesh visibility (HVD), optional SH indirect and relight."""
    envmap = env_override if env_override is not None else pc.get_envmap
    B = base_color.shape[0]
    incident_dirs, incident_areas = _build_incident_rays(normals, pc, pipe, training)
    S = incident_dirs.shape[1]

    global_incident_lights = envmap(incident_dirs, mode="pure_env")

    # --- visibility + indirect ------------------------------------------------
    hvd = getattr(cfg, "hvd_manager", None)
    use_hvd = bool(getattr(cfg, "use_hvd", False)) and hvd is not None and getattr(hvd, "valid", False)
    indirect_mode = getattr(cfg, "indirect_mode", "irgs")
    V = None
    if use_hvd:
        V = hvd.visibility(position, incident_dirs, tmin=pipe.light_t_min).float()[..., None]

    local_incident_lights = None
    incident_visibility = None
    sh_term = None
    if relight:
        if indirect_mode == "irgs":
            features = torch.cat([pc.get_base_color, pc.get_rough], dim=1)
            trace_outputs = pc.trace(position.unsqueeze(1) + incident_dirs * pipe.light_t_min,
                                     incident_dirs, features=features, camera_center=camera_center)
            trace_alpha = trace_outputs["alpha"][..., None]
            trace_feature = trace_outputs["feature"] / trace_alpha.clamp_min(1e-6)
            trace_normal = F.normalize(trace_outputs["normal"], dim=-1)
            trace_base_color, trace_roughness = trace_feature.split([3, 1], dim=-1)
            trace_diffuse = trace_base_color * envmap(trace_normal, mode="diffuse")
            trace_wi = -incident_dirs
            trace_NdotV = (trace_normal * trace_wi).sum(-1, keepdim=True)
            trace_reflected = F.normalize(trace_NdotV * trace_normal * 2 - trace_wi, dim=-1)
            fg_uv = torch.cat([trace_NdotV, trace_roughness], -1).clamp(0, 1)
            import nvdiffrast.torch as dr
            fg = dr.texture(pc.FG_LUT, fg_uv.reshape(1, -1, 1, 2).contiguous(),
                            filter_mode="linear", boundary_mode="clamp").reshape(*fg_uv.shape)
            trace_specular = envmap(trace_reflected, roughness=trace_roughness, mode="specular") * (0.04 * fg[..., 0:1] + fg[..., 1:2])
            local_incident_lights = (trace_diffuse + trace_specular) * trace_alpha
            if pipe.wo_indirect_relight:
                local_incident_lights = torch.zeros_like(local_incident_lights)
            if V is not None:
                incident_visibility = V
            else:
                incident_visibility = 1 - trace_alpha
        else:
            if V is None:
                trace_outputs = pc.trace(position.unsqueeze(1) + incident_dirs * pipe.light_t_min,
                                         incident_dirs, camera_center=camera_center)
                incident_visibility = 1 - trace_outputs["alpha"][..., None]
            else:
                incident_visibility = V
            local_incident_lights = torch.zeros_like(global_incident_lights)
        # SH indirect is explicitly zeroed in relight mode (describes old light only)
    else:
        if indirect_mode == "irgs":
            trace_outputs = pc.trace(position.unsqueeze(1) + incident_dirs * pipe.light_t_min,
                                     incident_dirs, camera_center=camera_center)
            trace_alpha = trace_outputs["alpha"][..., None]
            local_incident_lights = trace_outputs["color"]
            if pipe.wo_indirect:
                local_incident_lights = torch.zeros_like(local_incident_lights)
            if V is not None:
                incident_visibility = V
            else:
                incident_visibility = 1 - trace_alpha
            if pipe.detach_indirect:
                incident_visibility = incident_visibility.detach()
                local_incident_lights = local_incident_lights.detach()
        else:
            if V is not None:
                incident_visibility = V
            else:
                trace_outputs = pc.trace(position.unsqueeze(1) + incident_dirs * pipe.light_t_min,
                                         incident_dirs, camera_center=camera_center)
                incident_visibility = 1 - trace_outputs["alpha"][..., None]
            local_incident_lights = torch.zeros_like(global_incident_lights)
        if indirect_mode == "sh" and getattr(cfg, "sh_indirect", None) is not None:
            sh_term = cfg.sh_indirect(viewdirs)

    incident_lights = incident_visibility * global_incident_lights + local_incident_lights

    n_d_i = (normals[:, None] * incident_dirs).sum(-1, keepdim=True).clamp(min=0)
    f_d = base_color[:, None] / np.pi
    f_s = GGX_specular(normals, viewdirs, incident_dirs, roughness, fresnel=0.04)

    transport = incident_lights * incident_areas * n_d_i
    diffuse = (f_d * transport).mean(dim=-2)
    specular = (f_s * transport).mean(dim=-2)
    total = diffuse + specular
    if sh_term is not None:
        total = total + sh_term

    return {
        "diffuse": diffuse,
        "specular": specular,
        "total": total,
        "light_direct": global_incident_lights.mean(dim=1),
        "visibility": incident_visibility.mean(dim=1),
        "light": incident_lights.mean(dim=1),
        "light_indirect": local_incident_lights.mean(dim=1),
        "sh_indirect": sh_term if sh_term is not None else torch.zeros_like(diffuse),
    }


def _chunk_shading(base_color, roughness, normals, position, viewdirs, pc, pipe, cfg, training,
                   relight=False, camera_center=None, env_override=None, chunk_size=2 ** 20):
    chunk = max(1, chunk_size // max(1, pipe.diffuse_sample_num + pipe.light_sample_num))
    if base_color.shape[0] <= chunk:
        return shading_equation(base_color, roughness, normals, position, viewdirs, pc, pipe, cfg,
                                training, relight, camera_center, env_override)
    results = []
    for i in range(0, base_color.shape[0], chunk):
        results.append(shading_equation(
            base_color[i:i + chunk], roughness[i:i + chunk], normals[i:i + chunk],
            position[i:i + chunk], viewdirs[i:i + chunk], pc, pipe, cfg, training, relight,
            camera_center, env_override))
    return {k: torch.cat([r[k] for r in results], 0) for k in results[0]}


def render_irhgp(viewpoint_camera, pc, pipe, bg_color, cfg, iteration=-1, training=False,
                 relight=False, env_override=None, base_color_scale=None):
    """IRGS rasterization + shading with HVD / SH-indirect hooks and linear radiance output."""
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype,
                                         requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    imH = int(viewpoint_camera.image_height)
    imW = int(viewpoint_camera.image_width)
    raster_settings = GaussianRasterizationSettings(
        image_height=imH, image_width=imW, tanfovx=tanfovx, tanfovy=tanfovy,
        bg=torch.zeros_like(bg_color), scale_modifier=1.0,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree, campos=viewpoint_camera.camera_center,
        prefiltered=False, debug=pipe.debug,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    base_color = pc.get_base_color
    roughness = pc.get_rough
    features = torch.cat([base_color, roughness], dim=-1)
    contrib, rendered_image, rendered_features, radii, allmap = rasterizer(
        means3D=pc.get_xyz, means2D=screenspace_points, shs=pc.get_features,
        colors_precomp=None, features=features, opacities=pc.get_opacity,
        scales=pc.get_scaling, rotations=pc.get_rotation, cov3D_precomp=None,
    )

    render_alpha = allmap[1:2]
    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1, 2, 0) @ (viewpoint_camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)
    render_depth_median = torch.nan_to_num(allmap[5:6], 0, 0)
    render_depth_expected = allmap[0:1] / render_alpha
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
    render_dist = allmap[6:7]
    surf_depth = render_depth_expected * (1 - pipe.depth_ratio) + pipe.depth_ratio * render_depth_median
    points = surf_depth.permute(1, 2, 0) * viewpoint_camera.rays_d_hw_unnormalized + viewpoint_camera.camera_center
    surf_normal = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    surf_normal[1:-1, 1:-1, :] = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    surf_normal = surf_normal.permute(2, 0, 1) * render_alpha.detach()

    normal_map = render_normal.permute(1, 2, 0)
    normal_map = normal_map / render_alpha.permute(1, 2, 0).clamp_min(1e-6)
    normal_map = F.normalize(normal_map, dim=-1)
    rendered_base_color, rendered_roughness = rendered_features.split([3, 1], dim=0)
    if base_color_scale is not None:
        rendered_base_color = rendered_base_color * base_color_scale[:, None, None]

    # --- pixel selection ------------------------------------------------
    mask_alpha = render_alpha[0] > 0
    if training and getattr(cfg, "train_ray", False):
        mask_sum = mask_alpha.sum()
        num_pixels = int(getattr(cfg, "trace_num_rays", 2 ** 18)) // max(1, pipe.diffuse_sample_num + pipe.light_sample_num)
        if num_pixels > mask_sum:
            ray_ids = torch.arange(mask_sum, device="cuda")
        else:
            ray_ids = torch.multinomial(torch.ones(mask_sum, device=mask_sum.device), num_pixels, replacement=False)
        mask_ = mask_alpha[mask_alpha]
        mask_[ray_ids] = False
        mask = torch.zeros_like(mask_alpha)
        mask[mask_alpha] = ~mask_
    else:
        mask = mask_alpha

    rays_d = viewpoint_camera.rays_d_hw
    w_o = -rays_d
    shading_kwargs = dict(pc=pc, pipe=pipe, cfg=cfg, training=training, relight=relight,
                          camera_center=viewpoint_camera.camera_center, env_override=env_override)
    if training:
        render_results = shading_equation(
            rendered_base_color.permute(1, 2, 0)[mask], rendered_roughness.permute(1, 2, 0)[mask],
            normal_map[mask], points[mask], w_o[mask], **shading_kwargs)
    else:
        render_results = _chunk_shading(
            rendered_base_color.permute(1, 2, 0)[mask], rendered_roughness.permute(1, 2, 0)[mask],
            normal_map[mask], points[mask], w_o[mask], **shading_kwargs)

    diffuse = render_results["diffuse"]
    specular = render_results["specular"]
    total = render_results["total"]

    def _fill(vals, C):
        m = torch.zeros((imH, imW, C), dtype=vals.dtype, device=vals.device)
        m[mask] = vals
        return m.permute(2, 0, 1)

    rendered_diffuse = _fill(diffuse, 3)
    rendered_specular = _fill(specular, 3)
    rendered_total_linear = _fill(total, 3)          # unclipped linear radiance map
    rendered_full = rgb_to_srgb(rendered_diffuse + rendered_specular)  # IRGS-compatible sRGB (clipped)
    final_image = rendered_full * render_alpha + bg_color[:, None, None] * (1 - render_alpha)
    final_image_sh = rgb_to_srgb(rendered_image) + bg_color[:, None, None] * (1 - render_alpha)

    direct_lights = rgb_to_srgb(pc.get_envmap(rays_d, mode="pure_env").permute(2, 0, 1))
    results = {
        "render": final_image,
        "env_only": direct_lights,
        "render_sh": final_image_sh,
        "diffuse": rgb_to_srgb(rendered_diffuse),
        "specular": rgb_to_srgb(rendered_specular),
        "mask": mask,
        "roughness": rendered_roughness * render_alpha,
        "base_color": rgb_to_srgb(rendered_base_color) * render_alpha,
        "base_color_linear": rendered_base_color * render_alpha,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "rend_alpha": render_alpha,
        "rend_normal": render_normal,
        "rend_dist": render_dist,
        "surf_depth": surf_depth,
        "surf_normal": surf_normal,
        "ray_light_direct": render_results["light_direct"],
        "render_linear_map": rendered_total_linear,
        "render_diffuse_linear_map": rendered_diffuse,
        "render_specular_linear_map": rendered_specular,
        "ray_linear": total,
        "ray_alpha": render_alpha.permute(1, 2, 0)[mask],
        "sh_indirect": render_results["sh_indirect"],
    }
    if training and getattr(cfg, "train_ray", False):
        alpha = render_alpha.permute(1, 2, 0)[mask]
        full = rgb_to_srgb(diffuse + specular)
        results["ray_rgb"] = full * alpha + bg_color[None, :] * (1 - alpha)
    if not training:
        results.update({
            "visibility": _fill(render_results["visibility"], 1) * render_alpha,
            "light": rgb_to_srgb(_fill(render_results["light"], 3)) * render_alpha,
            "light_indirect": rgb_to_srgb(_fill(render_results["light_indirect"], 3)) * render_alpha,
            "light_direct": rgb_to_srgb(_fill(render_results["light_direct"], 3)) * render_alpha,
        })
    return results

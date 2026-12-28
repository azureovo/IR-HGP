#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
from kornia.filters import spatial_gradient
from .image_utils import psnr
import numpy as np
import trimesh
import math
from utils.graphics_utils import rgb_to_srgb, srgb_to_rgb

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def smooth_loss(disp, img):
    grad_disp_x = torch.abs(disp[:,1:-1, :-2] + disp[:,1:-1,2:] - 2 * disp[:,1:-1,1:-1])
    grad_disp_y = torch.abs(disp[:,:-2, 1:-1] + disp[:,2:,1:-1] - 2 * disp[:,1:-1,1:-1])
    grad_img_x = torch.mean(torch.abs(img[:, 1:-1, :-2] - img[:, 1:-1, 2:]), 0, keepdim=True) * 0.5
    grad_img_y = torch.mean(torch.abs(img[:, :-2, 1:-1] - img[:, 2:, 1:-1]), 0, keepdim=True) * 0.5
    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def first_order_edge_aware_loss(data, img):
    return (spatial_gradient(data[None], order=1)[0].abs() * torch.exp(-spatial_gradient(img[None], order=1)[0].abs())).sum(1).mean()

def tv_loss(depth):
    # return spatial_gradient(data[None], order=2)[0, :, [0, 2]].abs().sum(1).mean()
    h_tv = torch.square(depth[..., 1:, :] - depth[..., :-1, :]).mean()
    w_tv = torch.square(depth[..., :, 1:] - depth[..., :, :-1]).mean()
    return h_tv + w_tv

def calculate_loss(viewpoint_camera, pc, render_pkg, opt, iteration):
    tb_dict = {
        "num_points": pc.get_xyz.shape[0],
    }

    rendered_image = render_pkg["render"]
    rendered_opacity = render_pkg["rend_alpha"]
    rendered_depth = render_pkg["surf_depth"]
    rendered_normal = render_pkg["rend_normal"]
    visibility_filter = render_pkg["visibility_filter"]
    rend_dist = render_pkg["rend_dist"]
    gt_image = viewpoint_camera.original_image.cuda()

    Ll1 = l1_loss(rendered_image, gt_image)
    ssim_val = ssim(rendered_image, gt_image)
    loss0 = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_val)
    loss = torch.zeros_like(loss0)
    tb_dict["loss_l1"] = Ll1.item()
    tb_dict["psnr"] = psnr(rendered_image, gt_image).mean().item()
    tb_dict["ssim"] = ssim_val.item()
    tb_dict["loss0"] = loss0.item()
    loss += loss0

    if opt.lambda_normal_render_depth > 0 and iteration > opt.normal_loss_start:
        surf_normal = render_pkg['surf_normal']
        loss_normal_render_depth = (1 - (rendered_normal * surf_normal).sum(dim=0))[None]
        loss_normal_render_depth = loss_normal_render_depth.mean()
        tb_dict["loss_normal_render_depth"] = loss_normal_render_depth
        loss = loss + opt.lambda_normal_render_depth * loss_normal_render_depth
    else:
        tb_dict["loss_normal_render_depth"] = torch.zeros_like(loss)

    if opt.lambda_dist > 0 and iteration > opt.dist_loss_start:
        dist_loss = opt.lambda_dist * rend_dist.mean()
        tb_dict["loss_dist"] = dist_loss
        loss += dist_loss
    else:
        tb_dict["loss_dist"] = torch.zeros_like(loss)

    if opt.lambda_normal_smooth > 0 and iteration > opt.normal_smooth_from_iter and iteration < opt.normal_smooth_until_iter:
        loss_normal_smooth = first_order_edge_aware_loss(rendered_normal, gt_image)
        tb_dict["loss_normal_smooth"] = loss_normal_smooth.item()
        lambda_normal_smooth = opt.lambda_normal_smooth
        loss = loss + lambda_normal_smooth * loss_normal_smooth
    else:
        tb_dict["loss_normal_smooth"] = torch.zeros_like(loss)

    if opt.lambda_depth_smooth > 0 and iteration > 3000:
        loss_depth_smooth = first_order_edge_aware_loss(rendered_depth, gt_image)
        tb_dict["loss_depth_smooth"] = loss_depth_smooth.item()
        lambda_depth_smooth = opt.lambda_depth_smooth
        loss = loss + lambda_depth_smooth * loss_depth_smooth
    else:
        tb_dict["loss_depth_smooth"] = torch.zeros_like(loss)

    if viewpoint_camera.mask is not None and opt.lambda_mask_entropy > 0:
        rendered_opacity = render_pkg["rend_alpha"]
        image_mask = viewpoint_camera.mask.float()
        o = rendered_opacity.clamp(1e-6, 1 - 1e-6)
        loss_mask_entropy = -(image_mask * torch.log(o) + (1-image_mask) * torch.log(1 - o)).mean()
        tb_dict["loss_mask_entropy"] = loss_mask_entropy.item()
        loss = loss + opt.lambda_mask_entropy * loss_mask_entropy
    else:
        tb_dict["loss_mask_entropy"] = torch.zeros_like(loss)

    tb_dict["loss"] = loss.item()

    return loss, tb_dict


def _conflict_project(main_grad, aux_grad, eps=1e-12):
    """Remove auxiliary-gradient component opposing native main gradient; never edits main."""
    if aux_grad is None:
        return None
    if main_grad is None:
        return aux_grad
    gm = main_grad.detach()
    ga = aux_grad
    if gm.shape != ga.shape:
        return ga
    if ga.ndim >= 2 and ga.shape[-1] > 1:
        dot = (gm * ga).sum(dim=-1, keepdim=True)
        g2 = (gm * gm).sum(dim=-1, keepdim=True)
        coef = torch.where((dot < 0) & (g2 > eps), dot / g2.clamp_min(eps), torch.zeros_like(dot))
        return ga - coef * gm
    dot = gm * ga
    g2 = gm * gm
    coef = torch.where((dot < 0) & (g2 > eps), dot / g2.clamp_min(eps), torch.zeros_like(dot))
    return ga - coef * gm


def limit_aux_material_grads(main_grad, aux_grad, scale=1.0, conflict_project=True,
                             evidence_gate=False, evidence_tau_frac=0.05, max_ratio=None):
    """Attenuate/project/cap auxiliary material gradients while preserving native gradient.

    Order: global scale -> soft native-evidence gate (roughness) -> per-vertex conflict
    projection against native gradient -> group-norm cap relative to native gradient.
    """
    if aux_grad is None:
        return None
    ga = aux_grad * float(scale)
    if evidence_gate:
        if main_grad is None:
            return torch.zeros_like(ga)
        mag = main_grad.detach().abs()
        tau = max(float(mag.mean().item()) * float(evidence_tau_frac), 1e-12)
        gate = mag / (mag + tau)
        ga = ga * gate
    if conflict_project:
        ga = _conflict_project(main_grad, ga)
    if max_ratio is not None:
        if main_grad is None:
            return torch.zeros_like(ga)
        mn = float(main_grad.detach().double().norm().item())
        an = float(ga.detach().double().norm().item())
        cap = float(max_ratio) * mn
        if an > cap and an > 1e-30:
            ga = ga * (cap / an)
    return ga

def calculate_loss2(viewpoint_camera, pc, render_pkg, opt, iteration, patch_pkg=None, fg_pkg=None):
    """Return (native_base_loss, optional_aux_loss, tb_dict).

    Native IRGS photometric + regularisation terms are always computed unchanged.
    Incremental IR-HGP modules contribute only additive auxiliary terms in aux_loss;
    this allows the trainer to backpropagate native gradients first and bound/project
    auxiliary material gradients without touching the official IRGS gradient path.
    """
    tb_dict = {
        "num_points": pc.get_xyz.shape[0],
    }
    rendered_normal = render_pkg["rend_normal"]
    gt_image = viewpoint_camera.original_image.cuda()

    if opt.train_ray:
        mask = render_pkg["mask"]
        ray_rgb_gt = gt_image.permute(1, 2, 0)[mask]
        ray_rgb = render_pkg["ray_rgb"]
        Ll1 = F.l1_loss(ray_rgb, ray_rgb_gt)
    else:
        rendered_image = render_pkg["render"]
        Ll1 = F.l1_loss(rendered_image, gt_image) + opt.lambda_dssim * (1.0 - ssim(rendered_image, gt_image))
    tb_dict["loss_l1"] = Ll1.item()
    loss = Ll1

    rendered_image_sh = render_pkg["render_sh"]
    loss_sh = (1.0 - opt.lambda_dssim) * l1_loss(rendered_image_sh, gt_image) + opt.lambda_dssim * (1.0 - ssim(rendered_image_sh, gt_image))
    loss += loss_sh
    loss_base_photo = loss

    # ---- Incremental IR-HGP Native additive auxiliary losses (no-op unless enabled) ----
    module_ramp = float(getattr(opt, "_module_alpha", 1.0))
    aux_terms = []
    if getattr(opt, "use_parc", False) and opt.train_ray and ("ray_linear" in render_pkg) and module_ramp > 0.0:
        from native_ext.parc import parc_loss_fixed_beta
        gt_srgb_m = gt_image.permute(1, 2, 0)[mask].clamp(0, 1)
        ray_alpha = render_pkg.get("ray_alpha", None)
        valid = torch.ones(gt_srgb_m.shape[0], dtype=torch.bool, device=gt_srgb_m.device)
        if ray_alpha is not None:
            valid = valid & (ray_alpha > 0.5)
        if viewpoint_camera.mask is not None:
            valid = valid & viewpoint_camera.mask[0].bool().cuda()[mask]
        loss_parc = parc_loss_fixed_beta(render_pkg["ray_linear"], gt_srgb_m, valid)
        aux_terms.append(opt.lambda_parc * module_ramp * loss_parc)
        tb_dict["loss_parc"] = float(loss_parc.detach().item())

    if getattr(opt, "use_patch", False) and module_ramp > 0.0 and patch_pkg is not None and ("patch_render" in patch_pkg):
        from native_ext.parc import charbonnier, luminance
        pr = patch_pkg["patch_render"].clamp(0, 1)
        gp = patch_pkg["patch_gt"].clamp(0, 1)
        loss_patch_chb = charbonnier(pr - gp, 0.01).mean()
        loss_patch_dssim = 1.0 - ssim(pr[None], gp[None])
        lp = luminance(pr.permute(1, 2, 0))
        lg = luminance(gp.permute(1, 2, 0))
        gx = (lp[:, 1:] - lp[:, :-1]) - (lg[:, 1:] - lg[:, :-1])
        gy = (lp[1:, :] - lp[:-1, :]) - (lg[1:, :] - lg[:-1, :])
        loss_patch_grad = 0.5 * (gx.abs().mean() + gy.abs().mean())
        loss_patch = (opt.w_patch_chb * loss_patch_chb + opt.w_patch_dssim * loss_patch_dssim +
                      opt.w_patch_grad * loss_patch_grad)
        aux_terms.append(module_ramp * loss_patch)
        tb_dict["loss_patch"] = float(loss_patch.detach().item())

    if getattr(opt, "use_fg_sampling", False) and module_ramp > 0.0 and fg_pkg is not None and ("ray_rgb" in fg_pkg):
        fmask = fg_pkg["mask"]
        if bool(fmask.any()):
            fg_gt = gt_image.permute(1, 2, 0)[fmask]
            loss_fg_extra = F.l1_loss(fg_pkg["ray_rgb"], fg_gt)
            aux_terms.append(module_ramp * opt.w_fg_extra * loss_fg_extra)
            tb_dict["loss_fg_extra"] = float(loss_fg_extra.detach().item())

    if getattr(opt, "use_highlight_dark", False) and opt.train_ray and ("ray_linear" in render_pkg) and module_ramp > 0.0:
        from native_ext.parc import charbonnier, luminance, linear_to_srgb
        gt_srgb_m = gt_image.permute(1, 2, 0)[mask].clamp(0, 1)
        pred_srgb_m = linear_to_srgb(render_pkg["ray_linear"].clamp_min(0.0)).clamp(0, 1)
        ray_alpha = render_pkg.get("ray_alpha", None)
        valid = torch.ones(gt_srgb_m.shape[0], dtype=torch.bool, device=gt_srgb_m.device)
        if ray_alpha is not None:
            valid = valid & (ray_alpha > 0.5)
        if viewpoint_camera.mask is not None:
            valid = valid & viewpoint_camera.mask[0].bool().cuda()[mask]
        sat = gt_srgb_m.max(dim=-1).values >= 0.985
        lum_t = luminance(gt_srgb_m)
        n_valid = int(valid.sum().item())
        if n_valid > 0:
            denom = valid.sum().float()
            thr = max(0.45, float(torch.quantile(lum_t[valid].detach(), 0.9).item()))
            hl = valid & (lum_t >= thr) & (~sat)
            hl_ns = charbonnier(pred_srgb_m[hl] - gt_srgb_m[hl], 1e-3).sum() / denom if hl.any() else pred_srgb_m.sum() * 0.0
            hl_sat = valid & sat
            hl_s = F.relu(gt_srgb_m[hl_sat] - pred_srgb_m[hl_sat]).sum() / denom if hl_sat.any() else pred_srgb_m.sum() * 0.0
            loss_highlight = hl_ns + hl_s
            dark = valid & (lum_t < 0.35) & (~sat)
            loss_dark = (pred_srgb_m[dark] - gt_srgb_m[dark]).abs().sum() / denom if dark.any() else pred_srgb_m.sum() * 0.0
            loss_hd = opt.w_highlight * loss_highlight + opt.w_dark * loss_dark
            aux_terms.append(module_ramp * loss_hd)
            tb_dict["loss_highlight"] = float(loss_highlight.detach().item())
            tb_dict["loss_dark"] = float(loss_dark.detach().item())

    if opt.lambda_normal_render_depth > 0 and iteration > opt.normal_loss_start:
        surf_normal = render_pkg['surf_normal']
        loss_normal_render_depth = (1 - (rendered_normal * surf_normal).sum(dim=0))[None]
        loss_normal_render_depth = loss_normal_render_depth.mean()
        tb_dict["loss_normal_render_depth"] = loss_normal_render_depth
        loss = loss + opt.lambda_normal_render_depth * loss_normal_render_depth
    else:
        tb_dict["loss_normal_render_depth"] = torch.zeros_like(loss)

    if opt.lambda_dist > 0 and iteration > opt.dist_loss_start:
        rend_dist = render_pkg["rend_dist"]
        dist_loss = opt.lambda_dist * rend_dist.mean()
        tb_dict["loss_dist"] = dist_loss
        loss += dist_loss
    else:
        tb_dict["loss_dist"] = torch.zeros_like(loss)

    if opt.lambda_depth_smooth > 0 and iteration > 3000:
        rendered_depth = render_pkg["surf_depth"]
        loss_depth_smooth = first_order_edge_aware_loss(rendered_depth, gt_image)
        tb_dict["loss_depth_smooth"] = loss_depth_smooth.item()
        lambda_depth_smooth = opt.lambda_depth_smooth
        loss = loss + lambda_depth_smooth * loss_depth_smooth
    else:
        tb_dict["loss_depth_smooth"] = torch.zeros_like(loss)

    if viewpoint_camera.mask is not None and opt.lambda_mask_entropy > 0:
        rendered_opacity = render_pkg["rend_alpha"]
        image_mask = viewpoint_camera.mask.float()
        o = rendered_opacity.clamp(1e-6, 1 - 1e-6)
        loss_mask_entropy = -(image_mask * torch.log(o) + (1-image_mask) * torch.log(1 - o)).mean()
        tb_dict["loss_mask_entropy"] = loss_mask_entropy.item()
        loss = loss + opt.lambda_mask_entropy * loss_mask_entropy
    else:
        tb_dict["loss_mask_entropy"] = torch.zeros_like(loss)

    if opt.lambda_base_color_smooth > 0:
        rendered_base_color = render_pkg["base_color_linear"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_base_color_smooth = first_order_edge_aware_loss(rendered_base_color * image_mask, gt_image)
        else:
            loss_base_color_smooth = first_order_edge_aware_loss(rendered_base_color, gt_image)
        tb_dict["loss_base_color_smooth"] = loss_base_color_smooth.item()
        loss = loss + opt.lambda_base_color_smooth * loss_base_color_smooth

    if opt.lambda_metallic_smooth > 0:
        rendered_metallic = render_pkg["metallic"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_metallic_smooth = first_order_edge_aware_loss(rendered_metallic * image_mask, gt_image)
        else:
            loss_metallic_smooth = first_order_edge_aware_loss(rendered_metallic, gt_image)
        tb_dict["loss_metallic_smooth"] = loss_metallic_smooth.item()
        loss = loss + opt.lambda_metallic_smooth * loss_metallic_smooth

    if opt.lambda_roughness_smooth > 0:
        rendered_roughness = render_pkg["roughness"]
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_roughness_smooth = first_order_edge_aware_loss(rendered_roughness * image_mask, gt_image)
        else:
            loss_roughness_smooth = first_order_edge_aware_loss(rendered_roughness, gt_image)
        tb_dict["loss_roughness_smooth"] = loss_roughness_smooth.item()
        loss = loss + opt.lambda_roughness_smooth * loss_roughness_smooth

    if opt.lambda_normal_smooth > 0:
        if viewpoint_camera.mask is not None:
            image_mask = viewpoint_camera.mask.float().cuda()
            loss_normal_smooth = first_order_edge_aware_loss(rendered_normal * image_mask, gt_image)
        else:
            loss_normal_smooth = first_order_edge_aware_loss(rendered_normal, gt_image)
        tb_dict["loss_normal_smooth"] = loss_normal_smooth.item()
        lambda_normal_smooth = opt.lambda_normal_smooth
        loss = loss + lambda_normal_smooth * loss_normal_smooth
    else:
        tb_dict["loss_normal_smooth"] = torch.zeros_like(loss)

    if opt.lambda_light > 0:
        light_direct = render_pkg["ray_light_direct"]
        mean_light = light_direct.mean(-1, keepdim=True).expand_as(light_direct)
        loss_light = F.l1_loss(light_direct, mean_light)
        tb_dict["loss_light"] = loss_light.item()
        loss = loss + opt.lambda_light * loss_light

    if opt.lambda_light_smooth > 0:
        env = render_pkg["env_only"]
        loss_light_smooth = tv_loss(env)
        loss = loss + opt.lambda_light_smooth * loss_light_smooth

    loss_aux = sum(aux_terms) if aux_terms else None
    tb_dict["loss_base"] = float(loss.detach().item())
    if loss_aux is not None:
        tb_dict["loss_aux"] = float(loss_aux.detach().item())
    tb_dict["loss"] = float(loss.detach().item() + (loss_aux.detach().item() if loss_aux is not None else 0.0))

    return loss, loss_aux, tb_dict

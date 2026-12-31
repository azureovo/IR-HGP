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

import os
import copy
import csv
import json
import time
import torch
from random import randint
from utils.loss_utils import calculate_loss2
from gaussian_renderer import render_ir
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import numpy as np
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from torchvision.utils import save_image, make_grid
import torch.nn.functional as F
from utils.image_utils import visualize_depth
from utils.graphics_utils import rgb_to_srgb
from native_ext.conventions import IRGS_ENV_ROTATION
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, checkpoint_refgs, model_path, debug_from=None):
    first_iter = 0
    tb_writer = prepare_output_and_logger()

    lr_scale = opt.lr_scale
    opt.position_lr_init *= lr_scale
    opt.opacity_lr *= lr_scale
    opt.scaling_lr *= lr_scale
    opt.rotation_lr *= lr_scale

    gaussians = GaussianModel(dataset.sh_degree)
    set_gaussian_para(gaussians, opt)

    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint, weights_only=False)
        gaussians.restore(model_params, opt)
    elif checkpoint_refgs:
        (model_params, _) = torch.load(checkpoint_refgs, weights_only=False)
        gaussians.restore_from_refgs(model_params, opt)

    for _g in gaussians.optimizer.param_groups:
        if _g.get("name") == "env":
            _g["lr"] = float(opt.envmap_cubemap_lr)

    gaussians.build_bvh()

    if scene.light_rotate:
        transform = torch.tensor(IRGS_ENV_ROTATION, dtype=torch.float32, device="cuda")
        gaussians.env_map.set_transform(transform)

    # ---- Incremental IR-HGP Native modules (all OFF by default -> native IRGS) ----
    from native_ext.runtime import load_native_prior, prior_regularization, attach_hvd
    refinement_start_iter = int(getattr(opt, "refinement_start_step", 15000))
    if refinement_start_iter < 0:
        refinement_start_iter = int(first_iter)
    config_label = str(getattr(opt, "config_label", "")) or (
        "TEST_TUNED / PER_SCENE_ORACLE" if bool(getattr(opt, "test_tuned", False)) else "DEFAULT_FAIR_CONFIG")
    modules_meta = {
        "use_hvd": bool(opt.use_hvd), "use_prior": bool(opt.use_prior),
        "use_parc": bool(opt.use_parc), "use_fg_sampling": bool(opt.use_fg_sampling),
        "use_patch": bool(opt.use_patch), "module_ramp_steps": int(opt.module_ramp_steps),
        "prior_npz": opt.prior_npz if opt.use_prior else None,
        "prior_weight": float(opt.prior_weight), "lambda_parc": float(opt.lambda_parc),
        "prior_height": int(opt.prior_height),
        "prior_lam_multi": float(getattr(opt, "prior_lam_multi", 1.0)),
        "prior_lam_dir": float(getattr(opt, "prior_lam_dir", 0.15)),
        "prior_lam_grad": float(getattr(opt, "prior_lam_grad", 0.10)),
        "prior_lam_local": float(getattr(opt, "prior_lam_local", 0.25)),
        "prior_early_stop_step": int(getattr(opt, "prior_early_stop_step", 0)),
        "envmap_cubemap_lr": float(opt.envmap_cubemap_lr),
        "patch_every": int(opt.patch_every), "patch_size": int(opt.patch_size),
        "patch_samples": int(opt.patch_samples),
        "w_patch_chb": float(opt.w_patch_chb), "w_patch_dssim": float(opt.w_patch_dssim),
        "fg_extra_rays": int(opt.fg_extra_rays), "w_fg_extra": float(opt.w_fg_extra),
        "aux_roughness_scale": float(opt.aux_roughness_scale),
        "aux_base_color_scale": float(opt.aux_base_color_scale),
        "aux_material_conflict_projection": bool(opt.aux_material_conflict_projection),
        "aux_roughness_max_ratio": float(opt.aux_roughness_max_ratio),
        "aux_base_color_max_ratio": float(opt.aux_base_color_max_ratio),
        "prior_luminance_only": True,
        "test_tuned": bool(getattr(opt, "test_tuned", False)),
        "config_label": config_label,
        "config_source": config_label,
        "oracle_label": config_label,
        "config_fingerprint": str(getattr(opt, "config_fingerprint", "")),
        "refinement_start_step": int(refinement_start_iter),
        "env_rotation": IRGS_ENV_ROTATION,
        "light_rotate": bool(scene.light_rotate),
        "warmup_final_step": bool(getattr(opt, "warmup_final_step", False)),
        "target_iterations": int(opt.iterations),
        "resume_checkpoint": checkpoint, "resume_iteration": int(first_iter),
    }
    if opt.use_hvd:
        hv_info = attach_hvd(gaussians, scene.getTrainCameras(), pipe, model_path, opt)
        modules_meta["hvd_attached"] = hv_info is not None and bool(hv_info.has_mesh)
        if not modules_meta["hvd_attached"]:
            raise RuntimeError("HVD was requested but the TSDF mesh could not be built or loaded from %s/hvd" % model_path)
    else:
        gaussians._hvd_vis = None
        gaussians._hvd_alpha = 0.0
    prior_state = None
    if opt.use_prior:
        prior_state = load_native_prior(opt.prior_npz, chroma_neutral=True, verbose=True)
        if prior_state is None:
            raise RuntimeError("public illumination prior requested but could not be loaded; pass --no_prior explicitly to disable")
        modules_meta["prior_active"] = True
        modules_meta["prior_global_conf"] = float(prior_state.get("global_conf", 0.0))
    with open(os.path.join(model_path, "native_modules.json"), "w") as _mf:
        json.dump(modules_meta, _mf, indent=1)
    print("[native-modules]", json.dumps(modules_meta), flush=True)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0
    ema_psnr_for_log = 0.0
    psnr_test = 0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    iteration = first_iter
    base_diffuse_samples = int(pipe.diffuse_sample_num)
    log_path = os.path.join(model_path, "native_train_log.csv")
    log_f = open(log_path, "a", newline="")
    log_w = csv.writer(log_f)
    if log_f.tell() == 0:
        log_w.writerow(["iteration", "module_ramp", "hvd_alpha", "loss_total", "loss", "loss_base", "loss_aux",
                        "loss_l1", "loss_parc", "loss_patch", "loss_prior", "loss_highlight", "loss_dark",
                        "loss_fg_extra", "psnr_train", "num_rays", "is_patch", "is_fg_extra"])

    while iteration < opt.iterations + 1:
        iter_start.record()

        # gaussians.update_learning_rate(iteration)

        module_ramp = min(1.0, max(0.0, float(iteration - refinement_start_iter) / max(1.0, float(opt.module_ramp_steps))))
        opt._module_alpha = module_ramp
        gaussians._hvd_alpha = module_ramp if opt.use_hvd else 0.0
        is_patch_iter = bool(opt.use_patch and int(opt.patch_every) > 0 and
                             iteration % int(opt.patch_every) == 0 and iteration % 500 != 0)
        is_fg_iter = bool(opt.use_fg_sampling and module_ramp > 0.0)

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # Main native branch: official IRGS sampling budget/pool/photometric loss fully preserved.
        opt._patch_iter = False
        opt._aux_patch_call = False
        opt._aux_fg_call = False
        pipe.diffuse_sample_num = base_diffuse_samples
        render_pkg = render_ir(viewpoint_cam, gaussians, pipe, background, opt=opt, iteration=iteration, training=True)

        # Extra auxiliary branches: independent small patch and supplementary foreground rays.
        patch_pkg = None
        if is_patch_iter:
            opt_patch = copy.copy(opt)
            opt_patch._aux_patch_call = True
            opt_patch._aux_fg_call = False
            opt_patch._patch_iter = False
            pipe_patch = copy.copy(pipe)
            pipe_patch.diffuse_sample_num = int(opt.patch_samples)
            patch_pkg = render_ir(viewpoint_cam, gaussians, pipe_patch, background, opt=opt_patch,
                                  iteration=iteration, training=True)
        fg_pkg = None
        if is_fg_iter:
            opt_fg = copy.copy(opt)
            opt_fg._aux_patch_call = False
            opt_fg._aux_fg_call = True
            opt_fg._patch_iter = False
            fg_pkg = render_ir(viewpoint_cam, gaussians, pipe, background, opt=opt_fg,
                               iteration=iteration, training=True)

        gt_image = viewpoint_cam.original_image.cuda()

        base_loss, aux_loss, tb_dict = calculate_loss2(viewpoint_cam, gaussians, render_pkg, opt, iteration,
                                                       patch_pkg=patch_pkg, fg_pkg=fg_pkg)
        loss_prior_val = float("nan")
        prior_early = int(getattr(opt, "prior_early_stop_step", 0))
        prior_active = (prior_state is not None and opt.use_prior and module_ramp > 0.0 and
                        (prior_early <= 0 or (iteration - refinement_start_iter) <= prior_early))
        if prior_active:
            loss_prior, prior_comps = prior_regularization(
                gaussians.get_envmap, prior_state, height=int(opt.prior_height),
                lam_multi=float(getattr(opt, "prior_lam_multi", 1.0)),
                lam_dir=float(getattr(opt, "prior_lam_dir", 0.15)),
                lam_grad=float(getattr(opt, "prior_lam_grad", 0.10)),
                lam_local=float(getattr(opt, "prior_lam_local", 0.25)))
            prior_term = float(opt.prior_weight) * module_ramp * loss_prior
            aux_loss = prior_term if aux_loss is None else aux_loss + prior_term
            tb_dict["loss_prior"] = float(loss_prior.detach().item())
            loss_prior_val = tb_dict["loss_prior"]
        if aux_loss is not None:
            tb_dict["loss_aux"] = float(aux_loss.detach().item())
        total_loss = base_loss if aux_loss is None else base_loss + aux_loss
        tb_dict["loss"] = float(total_loss.detach().item())
        dist_loss, normal_loss, loss = tb_dict["loss_dist"], tb_dict["loss_normal_render_depth"], tb_dict["loss"]

        if aux_loss is not None and aux_loss.requires_grad:
            # 1) native IRGS gradient first (never altered)
            base_loss.backward(retain_graph=True)
            mat_params = [
                ("roughness", gaussians._roughness, float(opt.aux_roughness_scale), True,
                 float(getattr(opt, "aux_roughness_max_ratio", 0.08))),
                ("base_color", gaussians._base_color, float(opt.aux_base_color_scale), False,
                 float(getattr(opt, "aux_base_color_max_ratio", 0.20))),
            ]
            main_grads = {}
            for nm, pp_, _, _, _ in mat_params:
                main_grads[nm] = pp_.grad.detach().clone() if pp_.grad is not None else None
                pp_.grad = None
            # 2) auxiliary gradient (attenuated/projected only for material params below)
            aux_loss.backward()
            from utils.loss_utils import limit_aux_material_grads
            for nm, pp_, scale, ev_gate, max_ratio in mat_params:
                gm = main_grads[nm]
                gaux_eff = limit_aux_material_grads(
                    gm, pp_.grad, scale=scale,
                    conflict_project=bool(getattr(opt, "aux_material_conflict_projection", True)),
                    evidence_gate=ev_gate,
                    evidence_tau_frac=float(getattr(opt, "aux_roughness_evidence_tau_frac", 0.05)),
                    max_ratio=max_ratio)
                if gm is None and gaux_eff is None:
                    pp_.grad = None
                elif gm is None:
                    pp_.grad = gaux_eff
                elif gaux_eff is None:
                    pp_.grad = gm
                else:
                    pp_.grad = gm + gaux_eff
        else:
            base_loss.backward()

        iter_end.record()

        with torch.no_grad():

            # Densification
            is_densify = False
            # if iteration < opt.densify_until_iter:
            #     gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
            #                                                          radii[visibility_filter])
            #     gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

            #     if iteration % opt.densification_interval == 0:
            #         is_densify = True
            #         size_threshold = 20 if iteration > opt.opacity_reset_interval else None
            #         gaussians.densify_and_prune(opt.densify_grad_threshold, opt.prune_opacity_threshold, scene.cameras_extent,
            #                                     size_threshold)

            step_this_iter = (iteration < opt.iterations) or (
                bool(getattr(opt, "warmup_final_step", False)) and iteration == opt.iterations)
            if step_this_iter:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if lr_scale > 0:
                if is_densify:
                    gaussians.build_bvh()
                else:
                    gaussians.update_bvh()

            if iteration % 500 == 0 or iteration == first_iter + 1:
                save_training_vis(viewpoint_cam, gaussians, background, render_ir, pipe, opt, iteration)

            ema_loss_for_log = 0.4 * loss + 0.6 * ema_loss_for_log
            ema_dist_for_log = 0.4 * dist_loss + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss + 0.6 * ema_normal_for_log
            if opt.train_ray:
                mask = render_pkg["mask"]
                ray_rgb_gt = viewpoint_cam.original_image.cuda().permute(1, 2, 0)[mask]
                ray_rgb = render_pkg["ray_rgb"]
                ema_psnr_for_log = 0.4 * psnr(ray_rgb, ray_rgb_gt).mean().double().item() + 0.6 * ema_psnr_for_log
            else:
                image = render_pkg["render"]
                ema_psnr_for_log = 0.4 * psnr(image, gt_image).mean().double().item() + 0.6 * ema_psnr_for_log

            log_w.writerow([
                iteration, round(module_ramp, 6), round(float(getattr(gaussians, "_hvd_alpha", 0.0)), 6),
                round(float(tb_dict["loss"]), 6), round(float(loss), 6),
                round(float(tb_dict.get("loss_base", float("nan"))), 6),
                round(float(tb_dict.get("loss_aux", float("nan"))), 6),
                round(float(tb_dict.get("loss_l1", float("nan"))), 6),
                round(float(tb_dict.get("loss_parc", float("nan"))), 6),
                round(float(tb_dict.get("loss_patch", float("nan"))), 6),
                round(float(loss_prior_val), 6),
                round(float(tb_dict.get("loss_highlight", float("nan"))), 6),
                round(float(tb_dict.get("loss_dark", float("nan"))), 6),
                round(float(tb_dict.get("loss_fg_extra", float("nan"))), 6),
                round(float(ema_psnr_for_log), 4), int(render_pkg["mask"].sum().item()),
                int(is_patch_iter), int(is_fg_iter)])
            log_f.flush()
            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "Distort": f"{ema_dist_for_log:.{5}f}",
                    "Normal": f"{ema_normal_for_log:.{5}f}",
                    "Points": f"{gaussians.get_xyz.shape[0]}",
                    "PSNR-train": f"{ema_psnr_for_log:.{4}f}",
                    "PSNR-test": f"{psnr_test:.{4}f}"
                }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                save_path = model_path + f"/chkpnt{iteration}.pth"
                torch.save((gaussians.capture(), iteration), save_path)

            if iteration in testing_iterations:
                psnr_test = evaluate_psnr(scene, render_ir, {"pipe": pipe, "bg_color": background, "opt": opt}, iteration)
        iteration += 1
    log_f.close()
    print("[native-modules] training finished iteration=%d" % (iteration - 1), flush=True)

def set_gaussian_para(gaussians, opt):
    gaussians.init_base_color_value = opt.init_base_color_value
    gaussians.init_metallic_value = opt.init_metallic_value
    gaussians.init_roughness_value = opt.init_roughness_value

def save_training_vis(viewpoint_cam, gaussians, background, render_fn, pipe, opt, iteration):
    with torch.no_grad():
        render_pkg = render_fn(viewpoint_cam, gaussians, pipe, background, opt=opt)

        error_map = torch.abs(viewpoint_cam.original_image.cuda() - render_pkg["render"])

        visualization_list = [
            viewpoint_cam.original_image.cuda(),
            render_pkg["render"],
            render_pkg["diffuse"],
            render_pkg["specular"],
            render_pkg["render_sh"],
            render_pkg["base_color_linear"],
            render_pkg["base_color"],
            render_pkg["roughness"].repeat(3, 1, 1),
            render_pkg["visibility"].repeat(3, 1, 1),
            render_pkg["light_indirect"],
            render_pkg["light_direct"],
            render_pkg["light"],
            render_pkg["rend_alpha"].repeat(3, 1, 1),
            visualize_depth(render_pkg["surf_depth"]),
            render_pkg["rend_normal"] * 0.5 + 0.5,
            render_pkg["surf_normal"] * 0.5 + 0.5,
            error_map,
            render_pkg["render_env"],
        ]

        grid = torch.stack(visualization_list, dim=0)
        grid = make_grid(grid, nrow=4)
        scale = grid.shape[-2] / 1600
        grid = F.interpolate(grid[None], (int(grid.shape[-2] / scale), int(grid.shape[-1] / scale)))[0]
        save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}.png"))

        env_dict = gaussians.render_env_map()

        grid = [
            rgb_to_srgb(env_dict["env1"].permute(2, 0, 1)),
            rgb_to_srgb(env_dict["env2"].permute(2, 0, 1)),
        ]
        grid = make_grid(grid, nrow=1, padding=10)
        save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}_env.png"))


NORM_CONDITION_OUTSIDE = False
def prepare_output_and_logger():
    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

@torch.no_grad()
def evaluate_psnr(scene, renderFunc, renderkwargs, iteration):
    eval_path = os.path.join(scene.model_path, "eval", "ours_{}".format(iteration))
    os.makedirs(eval_path, exist_ok=True)
    psnr_test = 0.0
    if len(scene.getTestCameras()):
        for idx, viewpoint in enumerate(tqdm(scene.getTestCameras())):
            render_pkg = renderFunc(viewpoint, scene.gaussians, **renderkwargs)
            image = torch.clamp(render_pkg["render"], 0.0, 1.0)
            gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
            psnr_test += psnr(image, gt_image).mean().double()
            # save_image(image, os.path.join(eval_path, '{0:05d}'.format(idx) + ".png"))
            # save_image(torch.clamp(render_pkg["diffuse"], 0.0, 1.0), os.path.join(eval_path, '{0:05d}_diffuse'.format(idx) + ".png"))
            # save_image(torch.clamp(render_pkg["specular"], 0.0, 1.0), os.path.join(eval_path, '{0:05d}_specular'.format(idx) + ".png"))
        psnr_test /= len(scene.getTestCameras())
        print("\n[ITER {}] Evaluating test set: PSNR {}".format(iteration, psnr_test))
        with open(os.path.join(eval_path, "psnr.txt"), 'w') as psnr_f:
            psnr_f.write(str(psnr_test))
    torch.cuda.empty_cache()
    return psnr_test

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7000,60000,70000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("-c", "--start_checkpoint", type=str, default = None)
    parser.add_argument("--start_checkpoint_refgs", type=str, default = None)
    parser.add_argument('--gui', action='store_true', default=False, help="use gui")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)
    args.checkpoint_iterations.append(args.iterations)
    args.save_iterations = args.save_iterations + [i for i in range(5000, args.iterations+1, 5000)]
    args.checkpoint_iterations = args.checkpoint_iterations + [i for i in range(5000, args.iterations+1, 5000)]
    if getattr(args, "skip_train_eval", False):
        args.test_iterations = []

    # Set up output folder
    os.makedirs(args.model_path, exist_ok = True)
    full_cmd = f"python {' '.join(sys.argv)}"
    print("Command: " + full_cmd)

    with open(os.path.join(args.model_path, "cmd.txt"), 'w') as cmd_f:
        cmd_f.write(full_cmd)

    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    print("Output folder: {}".format(args.model_path))
    args.visualize_path = os.path.join(args.model_path, "visualize")
    os.makedirs(args.visualize_path, exist_ok=True)
    print("Visualization folder: {}".format(args.visualize_path))


    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.start_checkpoint_refgs, args.model_path)

    # All done
    print("\nTraining complete.")
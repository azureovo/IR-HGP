#!/usr/bin/env python3
"""IR-HGP final trainer: material-aware gating, progressive physical schedule, reliable public prior,
clearcoat + metallic-roughness PBR, appearance/patch/gestalt losses, complete checkpoints. confidence-aware prior, multi-resolution HDR env,
reflection-guided evidence, alternating light/material/normal optimisation,
physical indirect consistency, tangent-space bounded normal residual, PARC, clearcoat,
robustness checks and complete checkpointing."""
import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from irhgp.training.resume_utils import iter_at_step


def _setup_irgs():
    root = os.environ.get("IRGS_ROOT")
    if root is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cand = os.path.join(here, "vendor", "IRGS")
        root = cand if os.path.isdir(cand) else None
    if root is None or not os.path.isdir(root):
        raise RuntimeError("IRGS_ROOT not found")
    if root not in sys.path:
        sys.path.insert(0, root)
    os.environ["IRGS_ROOT"] = root
    return root


IRGS_ROOT = _setup_irgs()
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args(argv=None):
    ap = argparse.ArgumentParser("IR-HGP trainer")
    ap.add_argument("--source_path", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--init_mode", choices=["finetune", "full"], default="finetune")
    ap.add_argument("--init_ply", default=None)
    ap.add_argument("--start_model", default=None)
    ap.add_argument("--anchor_checkpoint", default=None)
    ap.add_argument("--start_iteration", type=int, default=12000)
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--save_iterations", nargs="+", type=int, default=[500, 1000, 2000, 3000])
    ap.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[500, 1000, 2000, 3000])
    ap.add_argument("--resume_checkpoint", default=None)
    ap.add_argument("--prior_npz", default=None)
    ap.add_argument("--refgs_ckpt", default=None)
    ap.add_argument("--blend_base_refgs", type=float, default=0.7)
    ap.add_argument("--blend_sh", type=float, default=0.3)
    ap.add_argument("--blend_metal", type=float, default=0.7)
    ap.add_argument("--blend_rough", type=float, default=0.7)
    ap.add_argument("--envmap_resolution", type=int, default=512)
    ap.add_argument("--envmap_max_res", type=int, default=256)
    ap.add_argument("--env_low_height", type=int, default=64)
    ap.add_argument("--env_init_mean_lum", type=float, default=1.5)
    ap.add_argument("--env_lr", type=float, default=0.0015)
    ap.add_argument("--env_low_mult", type=float, default=1.0)
    ap.add_argument("--env_high_mult", type=float, default=1.0)
    ap.add_argument("--base_lr", type=float, default=0.0008)
    ap.add_argument("--rough_lr", type=float, default=0.0008)
    ap.add_argument("--metal_lr", type=float, default=0.0003)
    ap.add_argument("--normal_res_lr", type=float, default=0.0005)
    ap.add_argument("--sh_lr", type=float, default=0.0002)
    ap.add_argument("--exposure_lr", type=float, default=1e-5)
    ap.add_argument("--normal_res_max_deg", type=float, default=2.5)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--cosine_min_ratio", type=float, default=0.1)
    ap.add_argument("--num_samples", type=int, default=128)
    ap.add_argument("--train_pixels", type=int, default=192)
    ap.add_argument("--chunk_pixels", type=int, default=1024)
    ap.add_argument("--patch_every", type=int, default=5)
    ap.add_argument("--patch_size", type=int, default=64)
    ap.add_argument("--patch_samples", type=int, default=48)
    ap.add_argument("--w_l1", type=float, default=0.35)
    ap.add_argument("--w_mse", type=float, default=0.30)
    ap.add_argument("--w_dssim", type=float, default=0.15)
    ap.add_argument("--w_parc", type=float, default=0.12)
    ap.add_argument("--w_highlight", type=float, default=0.08)
    ap.add_argument("--late_mse_boost", type=float, default=0.10)
    ap.add_argument("--lambda_sh", type=float, default=0.08)
    ap.add_argument("--base_smooth", type=float, default=0.6)
    ap.add_argument("--rough_smooth", type=float, default=0.6)
    ap.add_argument("--metal_smooth", type=float, default=0.03)
    ap.add_argument("--normal_consistency", type=float, default=0.05)
    ap.add_argument("--normal_smooth", type=float, default=0.015)
    ap.add_argument("--normal_res_reg", type=float, default=0.08)
    ap.add_argument("--mask_entropy", type=float, default=0.003)
    ap.add_argument("--env_lowfreq_weight", type=float, default=0.5)
    ap.add_argument("--env_low_res_reg", type=float, default=0.01)
    ap.add_argument("--env_high_reg", type=float, default=2e-5)
    ap.add_argument("--mat_anchor_start", type=float, default=0.2)
    ap.add_argument("--mat_anchor_end", type=float, default=0.02)
    ap.add_argument("--prior_weight", type=float, default=0.03)
    ap.add_argument("--prior_height", type=int, default=128)
    ap.add_argument("--prior_every", type=int, default=5)
    ap.add_argument("--prior_ratio_start", type=float, default=0.2)
    ap.add_argument("--prior_weight_max", type=float, default=5.0)
    ap.add_argument("--clue_weight", type=float, default=0.03)
    ap.add_argument("--clue_height", type=int, default=32)
    ap.add_argument("--clue_update_interval", type=int, default=200)
    ap.add_argument("--clue_target_ratio", type=float, default=2.5)
    ap.add_argument("--ind_start_frac", type=float, default=0.0)
    ap.add_argument("--ind_ramp_steps", type=int, default=300)
    ap.add_argument("--lam_ind_consistency", type=float, default=0.08)
    ap.add_argument("--mip_interval", type=int, default=50)
    ap.add_argument("--pdf_interval", type=int, default=5)
    ap.add_argument("--alt_cycles", action="store_true", default=True)
    ap.add_argument("--no_alt_cycles", dest="alt_cycles", action="store_false")
    ap.add_argument("--alt_until_frac", type=float, default=0.40)
    ap.add_argument("--alt_cycle", type=int, default=100)
    ap.add_argument("--alt_light_frac", type=float, default=0.25)
    ap.add_argument("--alt_mat_frac", type=float, default=0.40)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_interval", type=int, default=25)
    ap.add_argument("--eval_val", action="store_true", default=False)
    ap.add_argument("--val_views", type=int, default=4)
    ap.add_argument("--val_transforms_file", default=None)
    ap.add_argument("--relight_env_path", default=None)
    ap.add_argument("--relight_source_path", default=None)
    ap.add_argument("--relight_env_transform", default="[[0,-1,0],[0,0,1],[-1,0,0]]")
    ap.add_argument("--relight_val_transforms_file", default=None)
    ap.add_argument("--gt_env_path", default=None)
    ap.add_argument("--gt_env_transform", default="[[0,-1,0],[0,0,1],[-1,0,0]]")
    ap.add_argument("--prior_dropout", type=float, default=0.15)
    ap.add_argument("--early_frac", type=float, default=0.15)
    ap.add_argument("--hvd_start_frac", type=float, default=0.08)
    ap.add_argument("--hvd_full_frac", type=float, default=0.45)
    ap.add_argument("--normal_start_frac", type=float, default=0.12)
    ap.add_argument("--normal_full_frac", type=float, default=0.45)
    ap.add_argument("--env_high_start_frac", type=float, default=0.05)
    ap.add_argument("--env_high_full_frac", type=float, default=0.45)
    ap.add_argument("--clue_start_frac", type=float, default=0.18)
    ap.add_argument("--prior_start_frac", type=float, default=0.05)
    ap.add_argument("--prior_end_frac", type=float, default=0.75)
    ap.add_argument("--anchor_release_start", type=float, default=0.55)
    ap.add_argument("--anchor_release_end", type=float, default=1.0)
    ap.add_argument("--use_material_gate", action="store_true", default=True)
    ap.add_argument("--no_material_gate", dest="use_material_gate", action="store_false")
    ap.add_argument("--material_gate_sampling", action="store_true", default=True)
    ap.add_argument("--spec_gate_ema", type=float, default=0.95)
    ap.add_argument("--w_lpips", type=float, default=0.02)
    ap.add_argument("--w_patch_grad", type=float, default=0.15)
    ap.add_argument("--w_patch_charbonnier", type=float, default=0.25)
    ap.add_argument("--lam_diffuse_obs", type=float, default=0.04)
    ap.add_argument("--exposure_anchor", type=float, default=0.002)
    ap.add_argument("--use_clearcoat", action="store_true", default=True)
    ap.add_argument("--no_clearcoat", dest="use_clearcoat", action="store_false")
    ap.add_argument("--coat_weight_init", type=float, default=0.03)
    ap.add_argument("--coat_rough_init", type=float, default=0.12)
    ap.add_argument("--coat_lr_weight", type=float, default=0.0015)
    ap.add_argument("--coat_lr_rough", type=float, default=0.001)
    ap.add_argument("--coat_l2", type=float, default=0.002)
    ap.add_argument("--w_lin_l1", type=float, default=0.20)
    ap.add_argument("--w_lin_mse", type=float, default=0.15)
    ap.add_argument("--w_dark", type=float, default=0.15)
    ap.add_argument("--highlight_sampling", action="store_true", default=False)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


class BoundedExposure(nn.Module):
    def __init__(self, limit=0.35, init_beta=1.0):
        super().__init__()
        self.limit = float(limit)
        self.b = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self):
        return 1.0 + self.limit * torch.tanh(self.b)


def lr_factor(step, total, warmup, min_ratio):
    if warmup > 0 and step <= warmup:
        return float(step) / float(max(warmup, 1))
    t = (step - warmup) / max(1.0, float(total - warmup))
    t = min(max(t, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def sstep(a, b, x):
    if b <= a:
        return 1.0 if x >= b else 0.0
    t = min(max((float(x) - float(a)) / (float(b) - float(a)), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def tangent_basis(Ngeom):
    up = torch.where((Ngeom[:, 0].abs() < 0.9)[:, None],
                     torch.tensor([1.0, 0.0, 0.0], device=Ngeom.device, dtype=Ngeom.dtype).expand_as(Ngeom),
                     torch.tensor([0.0, 1.0, 0.0], device=Ngeom.device, dtype=Ngeom.dtype).expand_as(Ngeom))
    T1 = F.normalize(torch.cross(Ngeom, up, dim=-1), dim=-1)
    T2 = torch.cross(Ngeom, T1, dim=-1)
    return T1, T2


def tangent_delta_world(gaussians):
    from utils.general_utils import build_rotation
    Ngeom = F.normalize(build_rotation(gaussians._rotation)[:, :, 2], dim=-1)
    T1, T2 = tangent_basis(Ngeom)
    uv = gaussians._normal_res
    nrm = uv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    dn_max = float(getattr(gaussians, "_normal_res_max", 0.0436))
    ang = dn_max * torch.tanh(nrm)
    vec = uv / nrm * ang
    return vec[:, 0:1] * T1 + vec[:, 1:2] * T2


def main(argv=None):
    args = parse_args(argv)
    for attr in ("source_path", "model_path", "init_ply", "start_model", "anchor_checkpoint", "resume_checkpoint",
                 "prior_npz", "refgs_ckpt", "val_transforms_file", "relight_env_path", "relight_source_path", "gt_env_path"):
        v = getattr(args, attr, None)
        if isinstance(v, str) and v and not os.path.isabs(v):
            setattr(args, attr, os.path.abspath(v))
    os.chdir(IRGS_ROOT)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    from utils.general_utils import safe_state, build_rotation
    from utils.loss_utils import ssim, l1_loss, first_order_edge_aware_loss
    from utils.system_utils import mkdir_p
    from scene.gaussian_model import GaussianModel
    from scene.light import EnvLight
    from irhgp.scene.camera import load_cameras_from_transforms
    from irhgp.visibility.bvh import build_bvh_safe, update_bvh_safe
    from irhgp.visibility.hvd import HVDMeshManager
    from irhgp.visibility.hybrid import HybridVisibility
    from irhgp.gaussian_renderer.renderer import render_scene
    from irhgp.losses.photometric import parc_curve, charbonnier
    from irhgp.materials.brdf import linear_to_srgb, srgb_to_linear, luminance
    from irhgp.illumination.env import MultiScaleEnvironment
    from irhgp.illumination.prior import (make_prior_state, prior_loss, adaptive_weight_update,
                                       ReflectionEvidence, PriorReliability)
    from irhgp.scene.conventions import irgs_native_directions, spherical_mean_luminance
    from irhgp.illumination import public_prior as pp

    safe_state(True)
    os.makedirs(args.model_path, exist_ok=True)
    ds = type("NS", (), {})(); ds.resolution = -1; ds.white_background = False; ds.sh_degree = 3
    cams = load_cameras_from_transforms(args.source_path, "transforms_train.json", ds)
    print(f"[irhgp] mode={args.init_mode} train cams={len(cams)}", flush=True)
    prior_state = make_prior_state(args.prior_npz, verbose=not args.quiet) if args.prior_npz else None
    prior_rel = PriorReliability(base_conf=(prior_state.get("global_conf", 0.5) if prior_state is not None else 0.5), min_conf=0.08)
    if prior_state is None:
        print("[irhgp] NO-PRIOR mode: generative prior unavailable/disabled; physical optimization + reflection evidence only", flush=True)

    # ---------------- initialise model ----------------
    resumed = False
    first_iter = 1
    stage_val = 0
    step0 = 0
    gaussians = GaussianModel(3)
    mat_anchor = None
    extra = {}
    old_env = None
    nr_init_uv = None
    if args.init_mode == "finetune":
        start_model = args.start_model or os.path.abspath(os.path.join(args.model_path, "..", "D_matanchor_10k"))
        init_ply = args.init_ply or os.path.join(start_model, f"point_cloud/iteration_{args.start_iteration}/point_cloud.ply")
        if not os.path.exists(init_ply):
            raise FileNotFoundError(init_ply)
        gaussians.load_ply(init_ply)
        old_env = gaussians.env_map
        if old_env is None:
            raise RuntimeError("init ply missing env_map")
        nr_path = os.path.join(os.path.dirname(init_ply), "normal_res.pt")
        if os.path.exists(nr_path):
            nr = torch.load(nr_path, map_location="cuda", weights_only=False)
            raw = torch.as_tensor(nr["normal_res"], device="cuda", dtype=torch.float32)
            old_max = float(nr.get("normal_res_max", 0.0436))
            old_mode = str(nr.get("normal_res_mode", "tanh"))
            if old_mode == "tangent" and raw.shape[-1] == 2:
                nr_init_uv = raw.clone()
            else:
                if old_mode == "tanh":
                    d_world = old_max * torch.tanh(raw)
                elif old_mode == "clamp":
                    d_world = raw.clamp(-old_max, old_max)
                else:
                    d_world = raw
                if d_world.shape[-1] == 3:
                    Ngeom = F.normalize(build_rotation(gaussians._rotation)[:, :, 2], dim=-1)
                    T1, T2 = tangent_basis(Ngeom)
                    u = (d_world * T1).sum(-1, keepdim=True)
                    v = (d_world * T2).sum(-1, keepdim=True)
                    ang = torch.sqrt(u * u + v * v).clamp_max(float(args.normal_res_max_deg) * math.pi / 180.0 * 0.95)
                    new_max = float(args.normal_res_max_deg) * math.pi / 180.0
                    mag = torch.atanh((ang / new_max).clamp_max(0.95))
                    uv = torch.cat([u, v], -1)
                    nrm = uv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    nr_init_uv = uv / nrm * mag
        anchor_ck = args.anchor_checkpoint or os.path.join(start_model, f"chkpnt{args.start_iteration}.pth")
        if os.path.exists(anchor_ck):
            ck = torch.load(anchor_ck, map_location="cuda", weights_only=False)
            extra = ck.get("extra", {}) if isinstance(ck, dict) else {}
        first_iter = args.start_iteration + 1
        step0 = args.start_iteration
        if extra.get("mat_anchor") is not None:
            mat_anchor = {k: torch.as_tensor(v, device="cuda", dtype=torch.float32) for k, v in extra["mat_anchor"].items()}
        print(f"[irhgp] finetune init_ply={init_ply} start_it={args.start_iteration}", flush=True)
    else:
        # full training from shared Ref-Gaussian geometry
        if not args.refgs_ckpt:
            raise RuntimeError("full mode needs --refgs_ckpt")
        from irhgp.scene.geometry import load_refgs_geometry
        mat_stats, _anchor = load_refgs_geometry(
            gaussians, args.refgs_ckpt, init_roughness=0.6, init_metallic=0.2, init_base_color=0.3,
            mat_init="refgs_blend", blend_base_refgs=args.blend_base_refgs, blend_sh=args.blend_sh,
            blend_metal=args.blend_metal, blend_rough=args.blend_rough, verbose=not args.quiet)
        first_iter = 1; step0 = 0
        mat_anchor = {"base": gaussians.get_base_color.detach().clone(),
                      "metal": gaussians.get_metallic.detach().reshape(-1).clone(),
                      "rough": gaussians.get_rough.detach().reshape(-1).clone()}
        print(f"[irhgp] full init from RefGS {args.refgs_ckpt} mat_stats={mat_stats}", flush=True)

    H = args.envmap_resolution // 2; W = args.envmap_resolution
    if args.init_mode == "full":
        Hb, Wb = H, W
        local_dirs = irgs_native_directions(Hb, Wb, device="cuda")
        if prior_state is not None:
            # weak low-frequency prior initialisation (full peaks learned from data)
            pano_init = prior_state["low"].detach() if prior_state.get("low") is not None else prior_state["target"].detach()
            vals = pp.sample(pano_init, local_dirs.reshape(-1, 3)).reshape(Hb, Wb, 3).clamp_min(1e-4)
            ml = float(spherical_mean_luminance(vals, local_dirs).clamp_min(1e-8))
            vals = vals * (float(args.env_init_mean_lum) / ml)
            log_base = torch.log(vals.clamp_min(1e-4)).contiguous()
        else:
            log_base = torch.full((Hb, Wb, 3), math.log(max(args.env_init_mean_lum, 1e-3)), device="cuda", dtype=torch.float32)
    else:
        if old_env.base.shape[0] == H and old_env.base.shape[1] == W and old_env.activation_name == "exp":
            log_base = old_env.base.detach().clone()
        else:
            old_pano, _ = pp.query_env_world(old_env, H=H)
            local_dirs = irgs_native_directions(H, W, device="cuda")
            vals = pp.sample(old_pano.detach(), local_dirs.reshape(-1, 3)).reshape(H, W, 3).clamp_min(1e-4)
            log_base = torch.log(vals).contiguous()
    env_map = MultiScaleEnvironment(log_base, max_res=args.envmap_max_res, low_height=args.env_low_height, activation="exp")
    env_map.refresh_cubemaps(); env_map.update_pdf(); env_map._pdf_dirty = False
    gaussians.env_map = env_map
    env_log0 = log_base.detach().clone()
    print(f"[irhgp] multi-res env base={tuple(env_map.base.shape)} low={tuple(env_map.delta_low.shape)} high={tuple(env_map.delta_high.shape)} "
          f"mean_lum={float(spherical_mean_luminance(env_map.effective_env().detach(), pp.directions(H, 'cuda'))):.4f}", flush=True)

    # normal residual tangent-space
    N = gaussians.get_xyz.shape[0]
    if nr_init_uv is not None:
        uv_init = nr_init_uv
    else:
        uv_init = torch.zeros(N, 2, device="cuda", dtype=torch.float32)
    gaussians._normal_res = nn.Parameter(uv_init)
    gaussians._normal_res_mode = "tangent"
    gaussians._normal_res_max = float(args.normal_res_max_deg) * math.pi / 180.0
    if args.use_clearcoat:
        def _inv_sig(x):
            x = min(max(float(x), 1e-4), 1.0 - 1e-4)
            return math.log(x / (1.0 - x))
        gaussians._coat_weight = nn.Parameter(torch.full((N, 1), _inv_sig(args.coat_weight_init), device="cuda", dtype=torch.float32))
        gaussians._coat_rough = nn.Parameter(torch.full((N, 1), _inv_sig(args.coat_rough_init), device="cuda", dtype=torch.float32))
    else:
        gaussians._coat_weight = None
        gaussians._coat_rough = None
    with torch.no_grad():
        rough0 = gaussians.get_rough.reshape(-1).detach().clamp(0.0, 1.0)
        metal0 = gaussians.get_metallic.reshape(-1).detach().clamp(0.0, 1.0)
        tt = ((rough0 - 0.12) / 0.43).clamp(0.0, 1.0)
        gate0 = (0.65 * (1.0 - tt * tt * (3.0 - 2.0 * tt)) + 0.35 * metal0).clamp(0.05, 0.95)
        if not args.use_material_gate:
            gate0 = torch.full_like(gate0, 0.5)
        gaussians._spec_conf = gate0.clone()
        gaussians._spec_conf_sum = float(gate0.mean().item())
        gaussians._spec_conf_n = 1
    for p in (gaussians._xyz, gaussians._scaling, gaussians._rotation, gaussians._opacity):
        p.requires_grad_(False)
    for p in (gaussians._base_color, gaussians._roughness, gaussians._metallic,
              gaussians._features_dc, gaussians._features_rest, gaussians.env_map.delta_low,
              gaussians.env_map.delta_high, gaussians._normal_res):
        p.requires_grad_(True)
    if args.use_clearcoat:
        gaussians._coat_weight.requires_grad_(True)
        gaussians._coat_rough.requires_grad_(True)

    exposure = BoundedExposure().cuda()
    if args.init_mode == "finetune" and extra.get("beta_b") is not None:
        pass  # reset bounded exposure to beta=1.0
    evidence = ReflectionEvidence(height=args.clue_height, min_lum=0.45)
    if extra.get("clue_hist") is not None:
        evidence.hist = torch.as_tensor(extra["clue_hist"], device="cuda", dtype=torch.float32)
        evidence.n_updates = int(extra.get("clue_n_updates", 1))

    # HVD
    hm = None; hv = None
    if args.init_mode == "finetune":
        hvd_src = os.path.join(start_model, "hvd")
        hvd_dst = os.path.join(args.model_path, "hvd")
        if os.path.isdir(hvd_src) and not os.path.exists(os.path.join(hvd_dst, "hvd_latest.json")):
            os.makedirs(hvd_dst, exist_ok=True)
            for f in os.listdir(hvd_src):
                if f.endswith(".json") or f.endswith(".ply"):
                    shutil.copy2(os.path.join(hvd_src, f), os.path.join(hvd_dst, f))
        hm = HVDMeshManager(out_dir=hvd_dst)
        if hm.load_latest():
            hv = HybridVisibility(manager=hm, enabled=True, mode="hybrid")
    else:
        from utils.system_utils import mkdir_p as _mk
        hm = HVDMeshManager(out_dir=os.path.join(args.model_path, "hvd"))
        pipe_tmp = type("PIPE", (), {})(); pipe_tmp.depth_ratio = 0.0; pipe_tmp.debug = False; pipe_tmp.light_t_min = 0.05
        info = hm.build_from_gaussians(gaussians, cams, pipe_tmp, iteration=0, voxel_res=160, max_views=16,
                                       alpha_thr=0.5, tag="initial")
        print("[irhgp] HVD build:", info, flush=True)
        if hm.load_latest():
            hv = HybridVisibility(manager=hm, enabled=True, mode="hybrid")
    build_bvh_safe(gaussians)
    xyz = gaussians.get_xyz.detach()
    scene_scale = float((torch.quantile(xyz, 0.99, dim=0) - torch.quantile(xyz, 0.01, dim=0)).norm().item())
    print(f"[irhgp] HVD effective={hv is not None and hv.has_mesh} scene_scale={scene_scale:.3f}", flush=True)

    opt_groups = [
        {"params": [gaussians.env_map.delta_low], "lr": args.env_lr * args.env_low_mult, "name": "env_low"},
        {"params": [gaussians.env_map.delta_high], "lr": args.env_lr * args.env_high_mult, "name": "env_high"},
        {"params": [gaussians._base_color], "lr": args.base_lr, "name": "base_color"},
        {"params": [gaussians._roughness], "lr": args.rough_lr, "name": "roughness"},
        {"params": [gaussians._metallic], "lr": args.metal_lr, "name": "metallic"},
        {"params": [gaussians._features_dc], "lr": args.sh_lr, "name": "f_dc"},
        {"params": [gaussians._features_rest], "lr": args.sh_lr / 20.0, "name": "f_rest"},
        {"params": [gaussians._normal_res], "lr": args.normal_res_lr, "name": "normal_res"},
        {"params": [exposure.b], "lr": args.exposure_lr, "name": "parc_beta"},
    ]
    if args.use_clearcoat:
        opt_groups.append({"params": [gaussians._coat_weight], "lr": args.coat_lr_weight, "name": "coat_weight"})
        opt_groups.append({"params": [gaussians._coat_rough], "lr": args.coat_lr_rough, "name": "coat_rough"})
    base_lrs = {g["name"]: g["lr"] for g in opt_groups}
    opt = torch.optim.Adam(opt_groups, lr=0.0, eps=1e-15)

    # resume from training state checkpoint
    if args.resume_checkpoint:
        ck = torch.load(args.resume_checkpoint, map_location="cuda", weights_only=False)
        if not isinstance(ck, dict) or ck.get("iteration") is None:
            raise ValueError(f"Resume checkpoint {args.resume_checkpoint} has no 'iteration' metadata; "
                             "cannot verify the resume position.")
        try:
            ck_iter = int(ck["iteration"])
            ck_step = int(ck.get("step", ck_iter))
        except (TypeError, ValueError) as e:
            raise ValueError(f"Resume checkpoint {args.resume_checkpoint} has invalid iteration/step metadata: {e}")
        total_steps = int(args.iterations)
        end_iteration = total_steps + (int(args.start_iteration) if args.init_mode == "finetune" else 0)
        if ck_iter < 0 or ck_iter >= end_iteration:
            raise ValueError(f"Resume checkpoint {args.resume_checkpoint} stores iteration {ck_iter}, which is not "
                             f"below the configured end iteration {end_iteration}. Use a checkpoint before the target "
                             "iteration or increase --iterations.")
        if ck_step < 0 or ck_step >= total_steps:
            raise ValueError(f"Resume checkpoint {args.resume_checkpoint} stores step {ck_step}, outside the "
                             f"configured step budget 1..{total_steps}.")
        with torch.no_grad():
            env_map.base.data.copy_(torch.as_tensor(ck["env_log0"], device="cuda", dtype=torch.float32))
            env_map.delta_low.data.copy_(torch.as_tensor(ck["delta_low"], device="cuda", dtype=torch.float32))
            env_map.delta_high.data.copy_(torch.as_tensor(ck["delta_high"], device="cuda", dtype=torch.float32))
            gaussians._normal_res.data.copy_(torch.as_tensor(ck["normal_res"], device="cuda", dtype=torch.float32))
            exposure.b.data.fill_(float(ck.get("beta_b", 0.0)))
        env_map.env_log0 = env_map.base.detach().clone()
        env_map.refresh_cubemaps(); env_map.update_pdf()
        if ck.get("reflection_hist") is not None:
            evidence.hist = torch.as_tensor(ck["reflection_hist"], device="cuda", dtype=torch.float32)
            evidence.n_updates = int(ck.get("reflection_n_updates", 1))
        try:
            opt.load_state_dict(ck["optimizer"])
        except Exception as e:
            print("[irhgp] optimizer restore warning:", repr(e), flush=True)
        first_iter = ck_iter + 1
        step0 = first_iter - 1
        step_offset = ck_step
        if ck.get("rng_torch") is not None:
            torch.set_rng_state(torch.as_tensor(ck["rng_torch"], dtype=torch.uint8).cpu())
            torch.cuda.set_rng_state_all([torch.as_tensor(s, dtype=torch.uint8).cpu() for s in ck["rng_cuda"]])
            np.random.set_state(ck["rng_numpy"]); random.setstate(tuple(ck["rng_python"]))
        resumed = True
        print(f"[irhgp] resumed from {args.resume_checkpoint} at iteration {first_iter}", flush=True)
    else:
        step_offset = 0
    del extra

    pipe = type("PIPE", (), {})()
    pipe.depth_ratio = 0.0; pipe.debug = False; pipe.diffuse_sample_num = 0; pipe.light_sample_num = 0
    pipe.specular_sample_num = 0; pipe.light_t_min = 0.05; pipe.wo_indirect = False
    pipe.wo_indirect_relight = False; pipe.detach_indirect = False
    cfg = type("CFG", (), {})
    cfg.num_samples = args.num_samples; cfg.sampling_fractions = [0.3, 0.4, 0.3]
    cfg.train_pixels = args.train_pixels; cfg.chunk_pixels = args.chunk_pixels
    cfg.patch_samples = args.patch_samples; cfg.patch_size = args.patch_size
    cfg.stratified = True; cfg.hybrid_vis = hv; cfg.scene_scale = scene_scale
    cfg.track_vis = False; cfg.indirect_mode = "irgs"; cfg.sh_indirect = None
    cfg.highlight_sampling = bool(args.highlight_sampling); cfg.physical_indirect_blend = 0.0
    cfg.return_ind_components = True
    cfg.hybrid_blend = 0.0
    cfg.material_gate_sampling = bool(args.material_gate_sampling)
    cfg.active_sampling_fractions = None
    bg_color = torch.zeros(3, device="cuda")
    lpips_fn = None
    if args.w_lpips > 0 and args.patch_every > 0:
        from lpipsPyTorch.modules.lpips import LPIPS
        lpips_fn = LPIPS("vgg", "0.1").cuda().eval()
        for _p in lpips_fn.parameters():
            _p.requires_grad_(False)

    log_path = os.path.join(args.model_path, "train_log.csv")
    fields = ["step", "iteration", "phase", "step_time_s", "loss_total", "loss_photo", "l_l1", "l_mse", "l_dssim",
              "l_parc", "l_highlight", "loss_sh", "loss_reg", "loss_ind_cons", "loss_mat_anchor",
              "loss_prior", "loss_clue", "loss_env_anchor", "normal_res_deg", "env_delta_rms",
              "env_low_rms", "env_hist", "beta", "ind_blend", "pred_lum", "tgt_lum", "train_psnr",
              "lr_scale", "grad_ratio", "grad_cos", "prior_w", "numeric_ok",
              "spec_gate_mean", "hvd_blend", "prior_conf", "l_diff_obs", "l_patch_lpips", "l_patch_grad"]
    open_log = (not os.path.exists(log_path)) or resumed and False
    log_f = open(log_path, "a", newline="")
    writer = csv.DictWriter(log_f, fieldnames=fields)
    if open_log:
        writer.writeheader()
    with open(os.path.join(args.model_path, "cmd.txt"), "w") as f:
        f.write("python train.py " + " ".join(sys.argv[1:] if argv is None else argv) + "\n")

    # prior adaptive state
    prior_w = float(args.prior_weight)
    env_param_list = [gaussians.env_map.delta_low, gaussians.env_map.delta_high]
    last_stable_step = step0
    numeric_events = []

    def save_checkpoint(it, step):
        pcdir = os.path.join(args.model_path, "point_cloud", f"iteration_{it}")
        mkdir_p(pcdir)
        ply_path = os.path.join(pcdir, "point_cloud.ply")
        gaussians.save_ply(ply_path)
        # overwrite map with standard EnvLight state containing collapsed effective env log grid
        from scene.light import EnvLight as _EL
        std_env = _EL(path=None, device="cuda", resolution=[H, W], max_res=args.envmap_max_res,
                      activation="exp", init_value=1.0)
        with torch.no_grad():
            std_env.base.data.copy_(gaussians.env_map.effective_log().detach())
        torch.save(std_env.capture(), ply_path.replace(".ply", "1.map"))
        torch.save({"normal_res": gaussians._normal_res.detach().cpu(),
                    "normal_res_max": float(gaussians._normal_res_max),
                    "normal_res_mode": "tangent"}, os.path.join(pcdir, "normal_res.pt"))
        if args.use_clearcoat and getattr(gaussians, "_coat_weight", None) is not None:
            torch.save({"coat_weight": gaussians._coat_weight.detach().cpu(),
                        "coat_rough": gaussians._coat_rough.detach().cpu(),
                        "coat_weight_init": float(args.coat_weight_init),
                        "coat_rough_init": float(args.coat_rough_init),
                        "use_clearcoat": True}, os.path.join(pcdir, "materials_extra.pt"))
        state_extra = {
            "iteration": it, "step": step, "first_iter": first_iter, "init_mode": args.init_mode,
            "env_log0": env_map.env_log0.cpu(), "delta_low": env_map.delta_low.detach().cpu(),
            "delta_high": env_map.delta_high.detach().cpu(),
            "normal_res": gaussians._normal_res.detach().cpu(), "normal_res_max": float(gaussians._normal_res_max),
            "normal_res_mode": "tangent", "beta_b": float(exposure.b.detach().item()),
            "coat_weight": (gaussians._coat_weight.detach().cpu() if getattr(gaussians, "_coat_weight", None) is not None else None),
            "coat_rough": (gaussians._coat_rough.detach().cpu() if getattr(gaussians, "_coat_rough", None) is not None else None),
            "use_clearcoat": bool(args.use_clearcoat),
            "optimizer": opt.state_dict(), "lr_state": {"step": step, "iterations": args.iterations},
            "rng_torch": torch.get_rng_state().cpu().numpy(), "rng_cuda": [s.cpu().numpy() for s in torch.cuda.get_rng_state_all()],
            "rng_numpy": np.random.get_state(), "rng_python": random.getstate(),
            "reflection_hist": evidence.hist.detach().cpu(), "reflection_n_updates": evidence.n_updates,
            "mat_anchor": {k: v.detach().cpu() for k, v in mat_anchor.items()} if mat_anchor else None,
            "prior": {"npz": args.prior_npz, "weight": prior_w, "mode": "weak" if prior_state is not None else "none"},
            "stage": stage_val, "hvd_stats": hm.stats() if hm is not None else None,
            "spec_conf_mean": float(gaussians._spec_conf.mean().item()),
            "prior_global_conf": float(prior_state.get("global_conf", 0.5)) if prior_state is not None else None,
            "prior_conf_online": float(prior_rel.current()),
            "args": vars(args), "numeric_events": numeric_events[-20:],
        }
        torch.save(state_extra, os.path.join(args.model_path, f"chkpnt{it}.pth"))
        torch.save(state_extra, os.path.join(pcdir, "training_state.pt"))
        print(f"[irhgp] saved iteration_{it} (step {step})", flush=True)

    def val_eval(it):
        if not args.eval_val:
            return
        tf = args.val_transforms_file or os.path.join(args.source_path, "transforms_val.json")
        outv = os.path.join(args.model_path, f"val_eval_{it}")
        cmd = [sys.executable, os.path.join(REPO_ROOT, "evaluate.py"), "--source_path", args.source_path,
               "--model_path", args.model_path, "--iteration", str(it), "--output_dir", outv,
               "--split", "val", "--transforms_file", tf, "--max_views", str(args.val_views),
               "--save_images", "0", "--num_samples", "64", "--chunk_pixels", "2048", "--use_hvd"]
        if args.relight_env_path and args.relight_source_path:
            cmd += ["--relight_env_path", args.relight_env_path, "--relight_source_path", args.relight_source_path,
                    "--relight_env_transform", args.relight_env_transform, "--relight_split", "val"]
            if args.relight_val_transforms_file:
                cmd += ["--relight_transforms_file", args.relight_val_transforms_file]
        if args.gt_env_path:
            cmd += ["--gt_env_path", args.gt_env_path, "--gt_env_transform", args.gt_env_transform]
        try:
            r = subprocess.run(cmd, cwd=REPO_ROOT, timeout=300)
            if r.returncode == 0:
                s = json.load(open(os.path.join(outv, "eval_summary.json")))
                with open(os.path.join(args.model_path, "val_metrics.csv"), "a", newline="") as vf:
                    w = csv.writer(vf)
                    if vf.tell() == 0:
                        w.writerow(["iteration", "nvs_psnr", "nvs_ssim", "nvs_lpips", "relight_psnr",
                                    "relight_ssim", "relight_lpips", "composite_psnr", "env_corr", "env_ratio"])
                    c = s.get("composite", {}); e = s.get("env", {})
                    w.writerow([it, c.get("nvs_psnr"), c.get("nvs_ssim"), c.get("nvs_lpips"),
                                c.get("relight_psnr"), c.get("relight_ssim"), c.get("relight_lpips"),
                                c.get("composite_psnr"), e.get("env_log_lum_corr"), e.get("env_energy_ratio")])
                print(f"[irhgp] val@{it}: comp={c.get('composite_psnr', float('nan')):.3f} "
                      f"NVS={c.get('nvs_psnr', float('nan')):.3f} RL={c.get('relight_psnr', float('nan')):.3f}", flush=True)
        except Exception as e:
            print(f"[irhgp] val eval failed at {it}: {repr(e)}", flush=True)

    viewpoint_stack = []
    t0 = time.time(); rows = []
    total_steps = args.iterations
    ind_start_step = int(round(args.ind_start_frac * total_steps))
    alt_until_step = int(round(args.alt_until_frac * total_steps)) if args.alt_cycles else 0

    for step_local in range(step_offset + 1, total_steps + 1):
        ts = time.time()
        it = iter_at_step(step_local, step0, step_offset)
        frac = float(step_local - 1) / max(1.0, float(total_steps - 1))
        # progressive physical schedule (continuous, uniform across scenes)
        hvd_blend = sstep(args.hvd_start_frac, args.hvd_full_frac, frac) if hv is not None else 0.0
        normal_scale = sstep(args.normal_start_frac, args.normal_full_frac, frac)
        env_high_scale = sstep(args.env_high_start_frac, args.env_high_full_frac, frac)
        prior_sched = sstep(args.prior_start_frac, 0.30, frac) * (1.0 - sstep(args.prior_end_frac - 0.12, args.prior_end_frac, frac))
        clue_sched = sstep(args.clue_start_frac, args.clue_start_frac + 0.15, frac) * (1.0 - 0.35 * sstep(0.80, 1.0, frac))
        anchor_prog = sstep(args.anchor_release_start, args.anchor_release_end, frac)
        if args.use_material_gate:
            with torch.no_grad():
                _r = gaussians.get_rough.reshape(-1).detach().clamp(0.0, 1.0)
                _m = gaussians.get_metallic.reshape(-1).detach().clamp(0.0, 1.0)
                _t = ((_r - 0.12) / 0.43).clamp(0.0, 1.0)
                gate_obs = (0.65 * (1.0 - _t * _t * (3.0 - 2.0 * _t)) + 0.35 * _m).clamp(0.05, 0.95)
                gaussians._spec_conf.mul_(args.spec_gate_ema).add_(gate_obs, alpha=1.0 - args.spec_gate_ema).clamp_(0.05, 0.95)
        # phase / stage label
        phase = "joint"
        env_train = True; mat_train = True; nres_train = frac >= args.normal_start_frac
        if args.alt_cycles and step_local <= alt_until_step and frac >= args.early_frac:
            loc = (step_local - 1) % max(1, args.alt_cycle)
            cyc = float(loc) / max(1, args.alt_cycle)
            if cyc < args.alt_light_frac:
                phase = "light"; mat_train = False; nres_train = False
            elif cyc < args.alt_light_frac + args.alt_mat_frac:
                phase = "material"; env_train = False
            else:
                phase = "joint"
        stage_val = 1 if frac < args.early_frac else (2 if frac < 0.30 else (3 if frac < args.prior_end_frac else 4))
        if not viewpoint_stack:
            viewpoint_stack = cams.copy()
        cam = viewpoint_stack.pop(random.randint(0, len(viewpoint_stack) - 1))
        gt_image = cam.original_image.cuda().clamp(0, 1)
        gt_mask = cam.mask[0].bool() if getattr(cam, "mask", None) is not None else None
        do_patch = args.patch_every > 0 and step_local % args.patch_every == 0
        patch_rect = None
        if do_patch:
            Hh, Ww = gt_image.shape[1], gt_image.shape[2]
            ps = min(args.patch_size, Hh, Ww)
            if gt_mask is not None and gt_mask.any():
                ys, xs = gt_mask.nonzero(as_tuple=True)
                k = random.randint(0, ys.numel() - 1)
                cy0, cx0 = int(ys[k]), int(xs[k])
            else:
                cy0, cx0 = random.randint(ps // 2, Hh - ps // 2), random.randint(ps // 2, Ww - ps // 2)
            y0 = max(0, min(Hh - ps, cy0 - ps // 2)); x0 = max(0, min(Ww - ps, cx0 - ps // 2))
            patch_rect = (y0, x0, y0 + ps, x0 + ps)
            cfg.num_samples = args.patch_samples
        else:
            cfg.num_samples = args.num_samples

        # physical indirect blend schedule
        if step_local < ind_start_step:
            ind_blend = 0.0
        elif args.ind_ramp_steps > 0:
            ind_blend = min(1.0, max(0.0, (step_local - ind_start_step) / float(args.ind_ramp_steps)))
        else:
            ind_blend = 1.0
        cfg.physical_indirect_blend = ind_blend
        cfg.hybrid_blend = float(hvd_blend)
        cfg.material_gate_sampling = bool(args.material_gate_sampling) and frac >= 0.05
        try:
            render_pkg = render_scene(cam, gaussians, pipe, bg_color, cfg, iteration=step_local, training=True, patch_rect=patch_rect)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                cfg.train_pixels = max(32, cfg.train_pixels // 2)
                cfg.chunk_pixels = max(128, cfg.chunk_pixels // 2)
                numeric_events.append({"iteration": it, "event": "OOM_reduce_batch", "train_pixels": cfg.train_pixels})
                print(f"[irhgp] OOM at {it}; reduced train_pixels={cfg.train_pixels} chunk={cfg.chunk_pixels}", flush=True)
                continue
            raise
        mask = render_pkg["mask"]
        pred_lin = render_pkg["ray_linear"]
        pred_alpha = render_pkg["ray_alpha"]
        gt_srgb_m = gt_image.permute(1, 2, 0)[mask]
        valid = pred_alpha > 0.5
        if gt_mask is not None:
            valid = valid & gt_mask[mask]
        if valid.sum() < 1:
            continue
        pred_srgb = linear_to_srgb(pred_lin.clamp_min(0)).clamp(0, 1)
        tgt = gt_srgb_m.clamp(0, 1)
        beta = exposure()
        l_l1 = F.l1_loss(pred_srgb[valid], tgt[valid])
        l_mse = torch.sqrt(F.mse_loss(pred_srgb[valid], tgt[valid]) + 1e-8)
        # pred tone-curved with bounded exposure; target fixed curve(decoded sRGB, beta=1)
        tgt_lin = srgb_to_linear(tgt).clamp_min(0)
        tc = parc_curve(tgt_lin, 1.0)
        pc = parc_curve(pred_lin.clamp_min(0), beta)
        sat = (tgt.max(dim=-1).values >= 0.985)
        ns = valid & (~sat); ss = valid & sat
        l_parc_ns = charbonnier(pc[ns] - tc[ns], 0.01).mean() if ns.any() else torch.zeros((), device="cuda")
        hinge = F.relu(tc[ss] - pc[ss]).mean() if ss.any() else torch.zeros((), device="cuda")
        l_parc = l_parc_ns + hinge
        lum_t = luminance(tgt)
        ray_gate = render_pkg.get("ray_spec_gate", torch.full_like(pred_alpha, 0.5))
        gate_mean = float(ray_gate[valid].mean().detach().item()) if bool(valid.any()) else 0.3
        thr = max(0.45, float(torch.quantile(lum_t[valid].detach(), 0.9).item()))
        hl = valid & (lum_t >= thr) & (~sat)
        if hl.any():
            e_ns = charbonnier(pred_srgb[hl] - tgt[hl], 1e-3).mean(-1)
            w_ns = 0.25 + 0.75 * ray_gate[hl]
            l_hl_ns = (e_ns * w_ns).sum() / w_ns.sum().clamp_min(1.0)
        else:
            l_hl_ns = torch.zeros((), device="cuda")
        hl_sat = valid & sat
        if hl_sat.any():
            e_sat = F.relu(tgt[hl_sat] - pred_srgb[hl_sat]).mean(-1)
            w_sat = 0.25 + 0.75 * ray_gate[hl_sat]
            l_hl_sat = (e_sat * w_sat).sum() / w_sat.sum().clamp_min(1.0)
        else:
            l_hl_sat = torch.zeros((), device="cuda")
        l_highlight = l_hl_ns + l_hl_sat
        # robust positive diffuse observation separation (no GT for new lights)
        loss_diff_obs = torch.zeros((), device="cuda")
        if args.lam_diffuse_obs > 0 and frac >= 0.05:
            with torch.no_grad():
                obs_diff = (srgb_to_linear(tgt).clamp_min(0) - render_pkg["ray_specular"].detach().clamp_min(0)).clamp_min(0)
            dm = valid & (~sat) & (ray_gate < 0.60)
            if dm.any():
                pd = linear_to_srgb(render_pkg["ray_diffuse"].clamp_min(0)).clamp(0, 1)
                od = linear_to_srgb(obs_diff).clamp(0, 1)
                loss_diff_obs = charbonnier(pd[dm] - od[dm], 0.01).mean()
        dssim = None
        patch_chb = torch.zeros((), device="cuda")
        patch_grad = torch.zeros((), device="cuda")
        patch_lpips = torch.zeros((), device="cuda")
        if do_patch:
            pr = render_pkg["patch_srgb_render"].clamp(0, 1)
            gp = render_pkg["patch_srgb_gt"].clamp(0, 1)
            ssim_val = ssim(pr[None], gp[None])
            dssim = 1.0 - ssim_val
            patch_chb = charbonnier(pr - gp, 0.01).mean()
            lp = luminance(pr.permute(1, 2, 0))
            lg = luminance(gp.permute(1, 2, 0))
            gx = (lp[:, 1:] - lp[:, :-1]) - (lg[:, 1:] - lg[:, :-1])
            gy = (lp[1:, :] - lp[:-1, :]) - (lg[1:, :] - lg[:-1, :])
            patch_grad = 0.5 * (gx.abs().mean() + gy.abs().mean())
            if lpips_fn is not None:
                patch_lpips = lpips_fn((pr[None] * 2.0 - 1.0).clamp(-1, 1), (gp[None] * 2.0 - 1.0).clamp(-1, 1)).mean()
        w_l1 = args.w_l1; w_mse = args.w_mse + (args.late_mse_boost if frac > 0.6 else 0.0)
        w_dssim = args.w_dssim; w_parc = args.w_parc * (1.0 - 0.5 * frac); w_hl = args.w_highlight
        if dssim is not None:
            loss_photo = (w_l1 * l_l1 + w_mse * l_mse + w_dssim * dssim + w_parc * l_parc + w_hl * l_highlight
                          + args.w_patch_charbonnier * patch_chb + args.w_patch_grad * patch_grad
                          + args.w_lpips * patch_lpips)
        else:
            wsum = w_l1 + w_mse + w_parc + w_hl
            loss_photo = (w_l1 * l_l1 + w_mse * l_mse + w_parc * l_parc + w_hl * l_highlight) / max(wsum, 1e-6)
        loss_photo = loss_photo + args.exposure_anchor * (beta - 1.0) ** 2
        loss_photo = loss_photo + args.lam_diffuse_obs * (1.0 - 0.5 * frac) * loss_diff_obs
        # appearance reconstruction: IRGS-style linear RGB + mid/dark emphasis
        lin_pred = pred_lin.clamp_min(0)
        l_lin_l1 = charbonnier(lin_pred[valid] - tgt_lin[valid], 0.02).mean()
        l_lin_mse = torch.sqrt(F.mse_loss(lin_pred[valid], tgt_lin[valid]) + 1e-8)
        dark = valid & (lum_t < 0.35) & (~sat)
        l_dark = F.l1_loss(pred_srgb[dark], tgt[dark]) if dark.any() else torch.zeros((), device="cuda")
        loss_photo = loss_photo + args.w_lin_l1 * l_lin_l1 + args.w_lin_mse * l_lin_mse + args.w_dark * l_dark

        loss_sh = torch.zeros((), device="cuda")
        if args.lambda_sh > 0:
            rs = render_pkg["render_sh"]
            loss_sh = 0.8 * l1_loss(rs, gt_image) + 0.2 * (1.0 - ssim(rs, gt_image))

        # physical-vs-learned indirect consistency
        loss_ind_cons = torch.zeros((), device="cuda")
        if args.lam_ind_consistency > 0 and frac < 0.7:
            ip = render_pkg["ray_ind_phys"]; ish = render_pkg["ray_ind_sh"]
            wic = args.lam_ind_consistency * max(0.0, 1.0 - frac / 0.7)
            loss_ind_cons = wic * charbonnier(ip[valid] - ish[valid], 0.02).mean()

        mask_img = gt_mask.float()[None].cuda() if gt_mask is not None else None
        def edge_term(attr, gt, msk=None):
            return first_order_edge_aware_loss(attr * msk if msk is not None else attr, gt)
        loss_reg = torch.zeros((), device="cuda")
        if args.base_smooth > 0:
            loss_reg = loss_reg + args.base_smooth * edge_term(render_pkg["base_color_linear_map"], gt_image, mask_img)
        if args.rough_smooth > 0:
            loss_reg = loss_reg + args.rough_smooth * edge_term(render_pkg["roughness_map"], gt_image, mask_img)
        if args.metal_smooth > 0:
            loss_reg = loss_reg + args.metal_smooth * edge_term(render_pkg["metallic_map"], gt_image, mask_img)
        if args.normal_smooth > 0:
            loss_reg = loss_reg + args.normal_smooth * edge_term(render_pkg["normal_map"].permute(2, 0, 1).contiguous(), gt_image, mask_img)
        if args.mask_entropy > 0 and gt_mask is not None:
            o = render_pkg["rend_alpha"].clamp(1e-6, 1 - 1e-6)
            im = gt_mask.float()[None]
            loss_reg = loss_reg + args.mask_entropy * (-(im * torch.log(o) + (1 - im) * torch.log(1 - o))).mean()
        if args.normal_consistency > 0:
            n_ref = F.normalize(render_pkg["normal_map"], dim=-1)
            surf = F.normalize(render_pkg["surf_normal"].permute(1, 2, 0), dim=-1)
            am = render_pkg["rend_alpha"][0] > 0.05
            if am.any():
                loss_reg = loss_reg + args.normal_consistency * (1.0 - (n_ref * surf).sum(-1))[am].mean()
        delta_w = tangent_delta_world(gaussians)
        if args.normal_res_reg > 0:
            loss_reg = loss_reg + args.normal_res_reg * delta_w.pow(2).sum(-1).mean()
        # env low-frequency anchor + residual regs
        eff_log = env_map.effective_log()
        with torch.no_grad():
            lf_new = F.avg_pool2d(eff_log.permute(2, 0, 1)[None], kernel_size=16, stride=16)
            lf_old = F.avg_pool2d(env_log0.permute(2, 0, 1)[None], kernel_size=16, stride=16)
        if args.init_mode == "full":
            if prior_state is not None:
                lf_new_c = lf_new - lf_new.mean(dim=(1, 2), keepdim=True)
                lf_old_c = lf_old - lf_old.mean(dim=(1, 2), keepdim=True)
                loss_env_anchor = F.mse_loss(lf_new_c, lf_old_c)
            else:
                loss_env_anchor = torch.zeros((), device="cuda")
        else:
            loss_env_anchor = F.mse_loss(lf_new, lf_old)
        loss_reg = loss_reg + args.env_lowfreq_weight * (1.0 - 0.40 * anchor_prog) * loss_env_anchor
        loss_reg = loss_reg + args.env_low_res_reg * env_map.delta_low.pow(2).mean()
        loss_reg = loss_reg + args.env_high_reg * env_map.delta_high.pow(2).mean()
        if args.use_clearcoat and args.coat_l2 > 0:
            with torch.no_grad():
                gc = gaussians._spec_conf.detach()
            cw_eff = torch.sigmoid(gaussians._coat_weight).reshape(-1) * (0.25 + 0.75 * gc)
            loss_reg = loss_reg + args.coat_l2 * cw_eff.pow(2).mean()

        loss_mat_anchor = torch.zeros((), device="cuda")
        ma_w = args.mat_anchor_start + (args.mat_anchor_end - args.mat_anchor_start) * anchor_prog
        if mat_anchor is not None and ma_w > 0:
            with torch.no_grad():
                gate_a = gaussians._spec_conf.detach() if args.use_material_gate else torch.full((gaussians.get_xyz.shape[0],), 0.5, device="cuda")
                wa = (1.0 - 0.5 * gate_a)
            wa = wa / wa.sum().clamp_min(1.0)
            lb = ((gaussians.get_base_color - mat_anchor["base"]) ** 2).mean(-1)
            lm = (gaussians.get_metallic.reshape(-1) - mat_anchor["metal"]) ** 2
            lr = (gaussians.get_rough.reshape(-1) - mat_anchor["rough"]) ** 2
            loss_mat_anchor = (lb * wa).sum() + 0.5 * (lm * wa).sum() + 0.3 * (lr * wa).sum()

        # prior loss (confidence-weighted) and adaptive weight
        loss_prior = torch.zeros((), device="cuda"); prior_ratio_target = 0.0; grad_ratio = float("nan"); grad_cos = float("nan")
        prior_mult = max(prior_sched * prior_rel.current(), 1e-3)
        prior_dropped = (random.random() < args.prior_dropout)
        do_prior = (prior_state is not None and step_local % max(1, args.prior_every) == 0 and env_train
                    and prior_sched > 1e-4 and not prior_dropped)
        if do_prior:
            env_grid, _ = pp.query_env_world(env_map, H=args.prior_height)
            loss_prior, _pc = prior_loss(env_grid, prior_state)
            prior_ratio_target = args.prior_ratio_start + (0.02 - args.prior_ratio_start) * min(1.0, frac / max(args.prior_end_frac, 1e-3))
            p_grads = torch.autograd.grad(loss_prior, env_param_list, retain_graph=True, allow_unused=True)
            photo_grads = torch.autograd.grad(loss_photo + loss_reg, env_param_list, retain_graph=True, allow_unused=True)
            g1 = torch.cat([(g.detach().reshape(-1) if g is not None else torch.zeros(1, device="cuda")) for g in p_grads])
            g2 = torch.cat([(g.detach().reshape(-1) if g is not None else torch.zeros(1, device="cuda")) for g in photo_grads])
            gn1 = float(g1.norm().item()); gn2 = float(g2.norm().item())
            eff_w = prior_w * prior_mult
            gn1_w = eff_w * gn1  # actual weighted prior gradient magnitude
            grad_ratio = gn1_w / max(gn2, 1e-12)
            if gn1 > 1e-12 and gn2 > 1e-12:
                grad_cos = float((g1 * g2).sum().item() / (gn1 * gn2))
            prior_rel.update(grad_cos, float(loss_prior.detach().item()), float(loss_photo.detach().item()), ok=True)
            new_w, okw = adaptive_weight_update(prior_w, prior_ratio_target, gn2, gn1_w, args.prior_weight_max, grad_cos)
            if okw:
                prior_w = 0.5 * prior_w + 0.5 * new_w if step_local > 1 else new_w
            loss_photo_total = (loss_photo + args.lambda_sh * loss_sh + loss_reg + loss_ind_cons +
                                ma_w * loss_mat_anchor + eff_w * loss_prior)
            loss_prior_term = eff_w * loss_prior
        else:
            if prior_state is not None and env_train and step_local % max(1, args.prior_every) == 0:
                prior_rel.update(float("nan"), float("nan"), float(loss_photo.detach().item()), ok=True)
            loss_photo_total = loss_photo + args.lambda_sh * loss_sh + loss_reg + loss_ind_cons + ma_w * loss_mat_anchor
            loss_prior_term = torch.zeros((), device="cuda")

        # reflection evidence / clue
        loss_clue = torch.zeros((), device="cuda"); clue_score = float("nan")
        if args.clue_weight > 0:
            if step_local % max(1, args.clue_update_interval) == 0 or evidence.n_updates == 0:
                nm = render_pkg["normal_map"]
                if mask.sum() > 0 and valid.any():
                    evidence.accumulate(nm[mask][valid].detach(), (-cam.rays_d_hw)[mask][valid].detach(),
                                        gt_srgb_m[valid].detach(),
                                        render_pkg["roughness_map"].permute(1, 2, 0)[mask][valid].detach(),
                                        render_pkg["metallic_map"].permute(1, 2, 0)[mask][valid].detach())
            if env_train and clue_sched > 1e-4 and step_local % max(1, args.prior_every) == 0:
                lc, clue_score = evidence.loss(env_map, target_ratio=args.clue_target_ratio)
                loss_clue = args.clue_weight * clue_sched * (0.25 + 0.75 * gate_mean) * lc
                loss_photo_total = loss_photo_total + loss_clue

        total_loss = loss_photo_total
        numeric_ok = bool(torch.isfinite(total_loss).all().item())
        if numeric_ok:
            try:
                total_loss.backward()
            except Exception as e:
                numeric_ok = False
                numeric_events.append({"iteration": it, "event": "backward_error", "msg": repr(e)})
                print(f"[irhgp] backward error at {it}: {repr(e)}", flush=True)

        # LR schedule and alternating group masks
        f = lr_factor(step_local, total_steps, args.warmup_steps, args.cosine_min_ratio)
        for g in opt.param_groups:
            nm = g["name"]
            lr = base_lrs[nm] * f
            if nm == "env_high":
                lr *= (0.05 + 0.95 * env_high_scale) * (0.35 + 0.65 * gate_mean)
            elif nm == "env_low":
                lr *= (0.55 + 0.45 * min(1.0, frac / max(args.env_high_full_frac, 1e-3)))
            elif nm == "normal_res":
                lr *= normal_scale
            elif nm in ("coat_weight", "coat_rough"):
                lr *= (0.35 + 0.65 * gate_mean)
            if not env_train and nm in ("env_low", "env_high"):
                lr = 0.0
            if not mat_train and nm in ("base_color", "roughness", "metallic", "f_dc", "f_rest"):
                lr = 0.0
            if not nres_train and nm == "normal_res":
                lr = 0.0
            g["lr"] = lr

        if numeric_ok:
            # inspect grads finite
            bad_grad = False
            for g in opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        bad_grad = True; p.grad = None
            if bad_grad:
                numeric_ok = False
                numeric_events.append({"iteration": it, "event": "nonfinite_grad"})
            else:
                try:
                    if args.use_material_gate:
                        with torch.no_grad():
                            gate_t = gaussians._spec_conf.detach()
                            if gaussians._normal_res.grad is not None:
                                gaussians._normal_res.grad.mul_(((0.25 + 0.75 * gate_t) * normal_scale)[:, None])
                            if gaussians._metallic.grad is not None:
                                gaussians._metallic.grad.mul_((0.15 + 0.85 * gate_t)[:, None])
                            if gaussians._roughness.grad is not None:
                                gaussians._roughness.grad.mul_((0.45 + 0.55 * gate_t)[:, None])
                            if env_map.delta_high.grad is not None:
                                env_map.delta_high.grad.mul_(0.35 + 0.65 * gate_mean)
                            if getattr(gaussians, "_coat_weight", None) is not None and gaussians._coat_weight.grad is not None:
                                gaussians._coat_weight.grad.mul_((0.25 + 0.75 * gate_t)[:, None])
                            if getattr(gaussians, "_coat_rough", None) is not None and gaussians._coat_rough.grad is not None:
                                gaussians._coat_rough.grad.mul_((0.25 + 0.75 * gate_t)[:, None])
                    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], 2.0)
                    opt.step(); opt.zero_grad(set_to_none=True)
                except Exception as e:
                    numeric_ok = False
                    numeric_events.append({"iteration": it, "event": "optim_error", "msg": repr(e)})
                    opt.zero_grad(set_to_none=True)
        else:
            opt.zero_grad(set_to_none=True)
            numeric_events.append({"iteration": it, "event": "nonfinite_loss", "loss": float(total_loss.detach().item()) if torch.isfinite(total_loss).all() else None})

        # parameter sanity/clamping
        with torch.no_grad():
            # env log residual bounds around base
            total_res = (env_map.delta_low.unsqueeze(0) if False else None)
            eff = env_map.effective_log()
            over = (eff - env_map.base) > 6.0
            if over.any():
                # clamp effective by scaling delta terms
                excess = (eff - env_map.base).clamp_max(6.0) - (eff - env_map.base)
                # apply to high residual directly as simple correction
                env_map.delta_high.data.add_(excess)
            under = (eff - env_map.base) < -6.0
            if under.any():
                excess = (eff - env_map.base).clamp_min(-6.0) - (eff - env_map.base)
                env_map.delta_high.data.add_(excess)
            gaussians._base_color.data.clamp_(-7.0, 7.0)
            gaussians._roughness.data.clamp_(-4.5, 4.5)
            gaussians._metallic.data.clamp_(-7.0, 7.0)
            exposure.b.data.clamp_(-2.0, 2.0)
            if getattr(gaussians, "_coat_weight", None) is not None:
                gaussians._coat_weight.data.clamp_(-12.0, 12.0)
                gaussians._coat_rough.data.clamp_(-8.0, 8.0)
            # normal tangent uv bounded norm (keeps tanh angle within max; uv can be large but tanh saturates; clamp for stability)
            nrm = gaussians._normal_res.norm(dim=-1, keepdim=True)
            gaussians._normal_res.data.mul_(torch.clamp(5.0 / nrm.clamp_min(1e-6), max=1.0))
        if step_local % max(1, args.mip_interval) == 0:
            env_map.refresh_cubemaps()
        if step_local % max(1, args.pdf_interval) == 0:
            env_map.update_pdf(); env_map._pdf_dirty = False
        if numeric_ok:
            last_stable_step = step_local

        dt = time.time() - ts
        with torch.no_grad():
            ps = linear_to_srgb(pred_lin.clamp_min(0)).clamp(0, 1)
            train_psnr = float(-10.0 * torch.log10(((ps[valid] - tgt[valid]) ** 2).mean().clamp_min(1e-12)).item())
            dn_deg = float(tangent_delta_world(gaussians).norm(dim=-1).mean().item() * 180.0 / math.pi)
            eff2 = env_map.effective_log()
            row = {
                "step": step_local, "iteration": it, "phase": phase, "step_time_s": dt,
                "loss_total": float(total_loss.detach().item()) if torch.isfinite(total_loss).all() else float("nan"),
                "loss_photo": float(loss_photo.item()), "l_l1": float(l_l1.item()), "l_mse": float(l_mse.item()),
                "l_dssim": float(dssim.item()) if dssim is not None else float("nan"),
                "l_parc": float(l_parc.item()), "l_highlight": float(l_highlight.item()),
                "loss_sh": float((args.lambda_sh * loss_sh).item()), "loss_reg": float(loss_reg.item()),
                "loss_ind_cons": float(loss_ind_cons.item()),
                "loss_mat_anchor": float(loss_mat_anchor.item()), "loss_prior": float(loss_prior_term.item()),
                "loss_clue": float(loss_clue.item()), "loss_env_anchor": float(loss_env_anchor.item()),
                "normal_res_deg": dn_deg,
                "env_delta_rms": float((eff2 - env_map.base).pow(2).mean().sqrt().item()),
                "env_low_rms": float(env_map.delta_low.pow(2).mean().sqrt().item()),
                "env_hist": float(evidence.hist.sum().item()) if evidence.n_updates else 0.0,
                "beta": float(beta.detach().item()), "ind_blend": ind_blend,
                "pred_lum": float(pred_srgb[valid].mean().item()), "tgt_lum": float(tgt[valid].mean().item()),
                "train_psnr": train_psnr, "lr_scale": f, "grad_ratio": grad_ratio,
                "grad_cos": grad_cos, "prior_w": prior_w, "numeric_ok": int(numeric_ok),
                "spec_gate_mean": gate_mean, "hvd_blend": float(hvd_blend),
                "prior_conf": float(prior_rel.current()), "l_diff_obs": float(loss_diff_obs.item()),
                "l_patch_lpips": float(patch_lpips.item()), "l_patch_grad": float(patch_grad.item()),
            }
            writer.writerow(row); log_f.flush(); rows.append(row)
        if step_local % args.log_interval == 0 or step_local == 1:
            print(f"[irhgp {step_local}/{total_steps} it{it} {phase} s{stage_val}] {dt:.2f}s loss={row['loss_total']:.4f} "
                  f"photo={row['loss_photo']:.4f} l1={row['l_l1']:.4f} rmse={row['l_mse']:.4f} "
                  f"reg={row['loss_reg']:.3f} ic={row['loss_ind_cons']:.4f} pr={row['loss_prior']:.4f}(w={prior_w:.3g}) "
                  f"|dn|={dn_deg:.2f}deg dE={row['env_delta_rms']:.3f} indB={ind_blend:.2f} beta={row['beta']:.3f} psnr={train_psnr:.2f}", flush=True)
        if step_local in set(args.save_iterations) or step_local in set(args.checkpoint_iterations):
            save_checkpoint(it, step_local)
            val_eval(it)

    log_f.close()
    summary = {"args": vars(args), "init_mode": args.init_mode, "end_iteration": step0 + (total_steps - step_offset),
               "steps_done": total_steps - step_offset, "wall_time_s": time.time() - t0,
               "last_stable_step": last_stable_step, "numeric_events": numeric_events[-50:],
               "prior_w_final": prior_w, "prior_conf_final": float(prior_rel.current()),
               "prior_global_conf": float(prior_state.get("global_conf", 0.5)) if prior_state is not None else None,
               "reflection_updates": evidence.n_updates,
               "peak_alloc_gb": float(torch.cuda.max_memory_allocated() / 1e9),
               "peak_reserved_gb": float(torch.cuda.max_memory_reserved() / 1e9),
               "last_rows": rows[-5:]}
    json.dump(summary, open(os.path.join(args.model_path, "train_summary.json"), "w"), indent=1, default=str)
    print(f"[irhgp] done {total_steps - step_offset} steps in {summary['wall_time_s']:.1f}s peak_alloc={summary['peak_alloc_gb']:.2f}GB -> {args.model_path}", flush=True)


if __name__ == "__main__":
    main()

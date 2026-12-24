# IR-HGP implementation details

This document describes the public implementation of the three IR-HGP modules and the optimization
details used by this codebase. The public implementation replaces the paper's closed generative
illumination prior with an offline public prior based on LuxDiT; implementation and optimization
details therefore differ from those of the paper.

## Pipeline

Multi-view images -> Ref-Gaussian geometry initialization -> offline public HDR illumination prior
-> confidence-aware prior fusion -> HVD hybrid visibility -> physically based Gaussian inverse
rendering (metallic-roughness + optional learnable clearcoat, MIS) -> PARC and appearance losses
-> progressive joint material/illumination/normal optimization -> novel views, material maps,
environment recovery, and relighting.

## Core modules

- `irhgp/scene/geometry.py`: loads Ref-Gaussian geometry (positions, rotations, scales, opacity, SH)
  and initializes material parameters from Ref-Gaussian albedo, SH DC, and robust defaults.
- `irhgp/illumination/public_prior.py` and `irhgp/illumination/prior.py`: backend-agnostic public
  illumination-prior interface. The reference backend is LuxDiT, run offline on training-only views
  to produce EXR panoramas and a manifest. Fusion uses per-view consistency, brightness/chromaticity
  stability, and clipping reliability in an IRLS/Huber solid-angle weighted log-HDR fusion,
  producing `env`, directional `conf_dense`, `env_low`, `env_high_ratio`, `view_weights`, and
  `prior_global_conf`. The trainer scales the prior loss by
  `prior_global_conf * directional_conf * online_reliability * schedule`, with conflict/failure
  protection, 15% dropout, and low-frequency weak initialization. Training without any prior is
  supported and never falls back to a ground-truth environment map.
- `irhgp/illumination/env.py`: `MultiScaleEnvironment` combines a frozen base log-radiance map with a
  low-resolution smooth residual and a full-resolution HDR residual. Cubemap mips and PDFs are
  refreshed over the effective environment for direct and indirect queries, with collapsed
  serialization to a standard `EnvLight` state.
- `irhgp/visibility/`: HVD proxy mesh + BVH and hybrid visibility
  `V_hybrid = (c_m V_m + c_g V_g) / (c_m + c_g)` applied only to global direct light; local indirect
  light remains separate to avoid double occlusion. `bvh.py` keeps BVH buffers alive across the
  asynchronous OptiX build.
- `irhgp/materials/brdf.py`: metallic-roughness Cook-Torrance GGX
  (`F0 = (1-m) 0.04 + m * base`, `kd = (1-m)(1-F)`, Smith G1, GGX D) with cosine/GGX/environment
  multiple importance sampling and exact mixture PDF. An optional per-Gaussian clearcoat adds a
  dielectric secondary GGX lobe with Fresnel `Fc = 0.04 + 0.96 (1 - V.H)^5`; the base
  diffuse/specular lobe is attenuated by `(1 - w_c Fc)` and the coat lobe is added. Setting
  `w_c = 0` reduces exactly to the base BRDF. The clearcoat weight is initialized small (`0.03`),
  modulated by the material gate, and regularized toward zero (L2 sparsity) so that it can degrade
  to the base BRDF. No scene-name rules are used.
- Material-aware gating (in `gaussian_renderer/renderer.py`): continuous
  `C_specular = 0.65 (1 - smoothstep(0.12, 0.55, rough)) + 0.35 metallic` EMA with stop-gradient.
  It modulates training MIS mixture fractions, per-Gaussian gradient scaling for normal
  residual/metallic/roughness/high-frequency environment/clearcoat, per-pixel highlight loss,
  reflection evidence, and material anchors. Evaluation uses fixed `[0.3, 0.4, 0.3]` MIS fractions
  for identical baseline protocols.
- `irhgp/gaussian_renderer/renderer.py`: G-buffer rasterization (base color, roughness, metallic,
  normal) plus a second dynamic-feature pass for the bounded tangent-space normal residual
  (`normal_res.pt`) and clearcoat weight/roughness (`materials_extra.pt`); physically based shading
  with HVD visibility, direct + indirect light, and material/lighting map outputs.
- `irhgp/losses/photometric.py` and trainer: PARC radiance-correction tone curve, sRGB L1/RMSE,
  linear RGB Charbonnier/RMSE, mid/dark foreground emphasis, highlight loss, robust positive
  diffuse observation `max(linear(GT) - detach(specular_pred), 0)`, bounded exposure anchor (0.002),
  edge-aware material smoothness, normal consistency/smoothness, and 48x48 patch supervision every
  5 steps with DSSIM + Charbonnier + multi-scale luminance gradient consistency + frozen VGG LPIPS
  (0.02). The main pixel loss uses uniform foreground sampling by default; highlight stress is
  handled by gate-aware per-pixel weights and patch supervision.
- `irhgp/training/trainer.py`: progressive physical schedule. Defaults: HVD blend ramp 8-45%,
  normal residual 12-45%, high-frequency environment LR ramp 5-45%, physical indirect blend 20-30%,
  prior active 5-75% (reliability weighted), reflection evidence from 18%, alternating
  light/material/joint phases only 15-35%, anchors released 55-100%. All objects share this single
  configuration. Checkpoints contain the model, collapsed environment map, `normal_res.pt`,
  `materials_extra.pt`, and `training_state.pt` (optimizer/RNG/stage/evidence/prior metadata/HVD
  stats), enabling resume with `--resume_checkpoint`. Numerical guards include finite checks,
  gradient clipping, bounded exposure, parameter clamps, and OOM batch halving.
- `irhgp/training/evaluator.py`: unified reporting for novel views, paired relighting, foreground
  PSNR/MAE, top-5% highlight MAE, environment log-luminance correlation/MSE/energy ratio, SSIM, VGG
  LPIPS, and visualization grids. It loads the normal/clearcoat sidecars and refreshes cubemaps/PDFs
  when a new relighting HDR map is supplied so no stale training illumination cache is reused.

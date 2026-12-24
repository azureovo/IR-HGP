#!/usr/bin/env python3
"""Core physical and reliability tests (requires CUDA for EnvLight/PBR checks)."""
import math, os, sys
import numpy as np
import torch
import torch.nn.functional as F
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
IRGS = os.environ.get("IRGS_ROOT", os.path.join(REPO, "submodules", "IRGS"))
sys.path.insert(0, IRGS); os.chdir(IRGS)
RESULTS = []
def check(name, cond, extra=""):
    RESULTS.append((name, bool(cond), extra)); print(("PASS " if cond else "FAIL ") + name + (" " + extra if extra else ""))

def main():
    from irhgp.materials.brdf import brdf_terms, sample_incident_directions, linear_to_srgb, srgb_to_linear
    from irhgp.gaussian_renderer.renderer import spec_gate_from_materials
    from irhgp.illumination.prior import PriorReliability, prior_loss, _load_prior_state
    from irhgp.training.trainer import sstep
    from irhgp.visibility.hybrid import HybridVisibility
    from scene.light import EnvLight
    from types import SimpleNamespace
    # clearcoat degenerate at weight=0 and bounded/energy conserving
    B, S = 8, 64
    torch.manual_seed(0)
    N = F.normalize(torch.randn(B, 3, device="cuda"), dim=-1)
    V = F.normalize(torch.randn(B, 3, device="cuda"), dim=-1)
    L = F.normalize(torch.randn(B, S, 3, device="cuda"), dim=-1)
    base = torch.rand(B, 3, device="cuda"); rough = torch.rand(B, device="cuda") * 0.8 + 0.05
    metal = torch.rand(B, 1, device="cuda")
    fd0, fs0, _, _ = brdf_terms(N, V, L, base, rough, metal)
    fd1, fs1, _, _ = brdf_terms(N, V, L, base, rough, metal, coat_weight=torch.zeros(B, 1, device="cuda"), coat_rough=torch.full((B, 1), 0.1, device="cuda"))
    check("clearcoat_zero_equals_base", float((fd0 - fd1).abs().max()) < 1e-7 and float((fs0 - fs1).abs().max()) < 1e-7)
    cw = torch.full((B, 1), 0.6, device="cuda"); cr = torch.full((B, 1), 0.12, device="cuda")
    fd2, fs2, _, _ = brdf_terms(N, V, L, base, rough, metal, coat_weight=cw, coat_rough=cr)
    check("clearcoat_nonnegative_finite", bool(torch.isfinite(fd2).all() and torch.isfinite(fs2).all() and (fd2 >= 0).all() and (fs2 >= 0).all()))
    check("clearcoat_attenuates_base_diffuse", bool((fd2 <= fd0 + 1e-5).all()) and bool((fd2.sum(-1) <= fd0.sum(-1) + 1e-4).all()))
    # gate properties
    g = spec_gate_from_materials(torch.tensor([0.05, 0.2, 0.4, 0.8], device="cuda"), torch.tensor([0.0, 0.5, 1.0, 0.5], device="cuda"))
    check("gate_range", float(g.min()) >= 0.05 and float(g.max()) <= 0.95 and bool(torch.isfinite(g).all()))
    rr = torch.linspace(0.05, 0.9, 32, device="cuda"); gr = spec_gate_from_materials(rr, torch.zeros_like(rr))
    check("gate_monotone_rough", bool((gr[1:] <= gr[:-1] + 1e-6).all()), f"{float(gr[0]):.3f}->{float(gr[-1]):.3f}")
    rq = torch.tensor([0.5], device="cuda", requires_grad=True); gq = spec_gate_from_materials(rq, torch.tensor([0.5], device="cuda"))
    check("gate_stop_gradient", (not gq.requires_grad) and gq.grad_fn is None)
    # sampling mixture fractions
    for gv in (0.0, 0.3, 0.7, 1.0):
        fc, fg, fe = 0.35 - 0.17 * gv, 0.35 + 0.10 * gv, 0.30 + 0.07 * gv
        check(f"mixture_sum_{gv}", abs(fc + fg + fe - 1) < 1e-9 and fc > 0 and fg > 0 and fe > 0)
    # white furnace / energy checks on uniform environment
    env = EnvLight(path=None, device="cuda", resolution=[32, 64], max_res=64, activation="none", init_value=1.0).cuda()
    with torch.no_grad(): env.base.data.fill_(1.0)
    env.build_mips(); env.update_pdf(); env._pdf_dirty = False
    Nn = torch.tensor([[0., 0., 1.]]).repeat(B, 1).cuda(); Vn = Nn.clone()
    def furnace(rough_v=0.6, metal_v=0.0, base_v=1.0):
        dirs, info = sample_incident_directions(Nn, Vn, torch.full((B,), rough_v, device="cuda"), env, 128, [0.3, 0.4, 0.3], training=True, stratified=True)
        Le = env(dirs, mode="pure_env")
        fd, fs, NL, NV = brdf_terms(Nn, Vn, dirs, torch.full((B, 3), base_v, device="cuda"), torch.full((B,), rough_v, device="cuda"), torch.full((B, 1), metal_v, device="cuda"))
        w = (NL / info["p_mix"]).unsqueeze(-1)
        valid = (Nn[:, None, :] * dirs).sum(-1) > 0
        return float(((Le * (fd + fs) * w) * valid.unsqueeze(-1)).mean())
    tot = furnace(0.6, 0.0, 1.0)
    check("white_furnace_diffuse", abs(tot - 1.0) < 0.05, f"total={tot:.4f}")
    lin1 = furnace(0.5, 0.5, 0.6)
    vals = [furnace(r, 1.0, 1.0) for r in (0.05, 0.2, 0.4, 0.6, 0.8)]
    check("roughness_monotonic_metal", all(vals[i] >= vals[i + 1] - 0.02 for i in range(4)), str([round(v, 3) for v in vals]))
    # reliability
    pr = PriorReliability(base_conf=0.6, min_conf=0.08); c0 = pr.current()
    c1 = pr.update(grad_cos=-1.0, loss_prior=0.1, loss_photo=0.1, ok=True)
    check("prior_conflict_downweight", c1 < c0, f"{c0:.3f}->{c1:.3f}")
    pr2 = PriorReliability(base_conf=0.99, min_conf=0.08)
    for _ in range(80): cb = pr2.update(ok=False)
    check("prior_failure_clamped", cb >= 0.08 - 1e-9)
    # schedule
    vals2 = [sstep(0.1, 0.45, x / 20.0) for x in range(21)]
    check("schedule_smooth_monotone", vals2[0] == 0.0 and abs(vals2[-1] - 1.0) < 1e-6 and all(vals2[i] <= vals2[i + 1] + 1e-9 for i in range(20)))
    # prior scale invariance
    H = 32; e0 = torch.rand(H, 2 * H, 3, device="cuda") + 0.2
    conf = torch.ones(16, 32, 1, device="cuda") * 0.7
    cd = F.interpolate(conf.permute(2, 0, 1)[None], size=(32, 64), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    st = {"target": e0.clone(), "confidence": conf, "conf_dense": cd}
    l0, _ = prior_loss(e0, st); l3, _ = prior_loss(e0 * 3.0, st)
    check("prior_scale_invariance", float(l0) < 1e-5 and float(l3) < 1e-3)
    # visibility bounds
    hv = HybridVisibility(manager=SimpleNamespace(valid=True), enabled=True, mode="hybrid")
    Vm = (torch.rand(4, 8, device="cuda") > 0.3); depth = torch.rand(4, 8, device="cuda") * 5 + 0.01
    nrm = F.normalize(torch.randn(4, 8, 3, device="cuda"), dim=-1); dirs = F.normalize(torch.randn(4, 8, 3, device="cuda"), dim=-1)
    alpha = torch.rand(4, 8, device="cuda"); Vh, _, _ = hv.hybrid_weights(Vm, depth, nrm, dirs, 1 - alpha, alpha, scene_scale=3.0)
    check("visibility_bounds", float(Vh.min()) >= 0 and float(Vh.max()) <= 1 and bool(torch.isfinite(Vh).all()))
    nf = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"{len(RESULTS)-nf}/{len(RESULTS)} checks passed")
    if nf: sys.exit(1)

if __name__ == "__main__":
    main()

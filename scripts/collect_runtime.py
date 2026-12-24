#!/usr/bin/env python3
"""Collect measured runtime and GPU memory for released models into 08_Runtime_and_Memory.csv."""
import argparse, csv, glob, json, os, re
import numpy as np


def parse_geometry_time(logp):
    if not os.path.exists(logp):
        return float("nan")
    txt = open(logp, "rb").read().decode("utf-8", "ignore")
    best = 0.0
    for m in re.finditer(r"(\d+):(\d+)<\d+:\d+", txt):
        sec = int(m.group(1)) * 60 + int(m.group(2))
        if sec > best: best = sec
    return best if best > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", required=True)
    ap.add_argument("--a_root_template", default="{repo}/outputs/{obj}/A_irgs_irgs10k")
    ap.add_argument("--b_root_template", default="{repo}/outputs/{obj}/irhgp_10k")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--eval_runtime", default=None)
    ap.add_argument("--prior_diag_dir", default=None)
    a = ap.parse_args()
    ROOT = os.path.abspath(a.repo_root)
    eval_rt = json.load(open(a.eval_runtime)) if a.eval_runtime and os.path.exists(a.eval_runtime) else {}
    rows = []
    for obj in ["ficus", "musclecar", "toaster", "helmet"]:
        geo_logs = [os.path.join(ROOT, "outputs", "geometry_logs", f"{obj}.log")]
        gtime = max([parse_geometry_time(p) for p in geo_logs if os.path.exists(p)] or [float("nan")]) if any(os.path.exists(p) for p in geo_logs) else float("nan")
        pd = os.path.join(ROOT, "prior_cache", f"prior_{obj}_diagnostics.json")
        if not os.path.exists(pd): pd = os.path.join(ROOT, "prior_cache", f"prior_{obj}_report.json")
        prt = {}; fus = {}; pconf = float("nan")
        if os.path.exists(pd):
            d = json.load(open(pd)); prt = d.get("prediction_runtime", {}); fus = d.get("fusion", {})
            pconf = float(fus.get("prior_global_conf", float("nan")))
        # A
        ra_p = os.path.join(a.a_root_template.format(repo=ROOT, obj=obj), "runtime_A.json")
        ra = json.load(open(ra_p)) if os.path.exists(ra_p) else {}
        rows.append({"object": obj, "method": "IRGS_10k", "iterations": 10000,
                     "geometry_time_s": round(gtime, 1) if np.isfinite(gtime) else "",
                     "prior_inference_s": round(float(prt.get("wall_time_s", float("nan"))), 1) if prt else "",
                     "prior_inference_peak_gpu_mem_mib": prt.get("peak_gpu_mem_mib", ""),
                     "prior_fusion_s": round(float(fus.get("runtime_s", float("nan"))), 2) if fus else "",
                     "prior_fusion_peak_gpu_mem_mib": fus.get("peak_gpu_mem_mib_fusion", ""),
                     "prior_global_conf": round(pconf, 4) if np.isfinite(pconf) else "",
                     "stage2_train_wall_s": ra.get("wall_time_s", ""), "stage2_train_loop_s": "",
                     "stage2_peak_gpu_mem_mib_sampled": ra.get("peak_gpu_mem_mib_sampled", ""),
                     "stage2_peak_alloc_gb": "", "stage2_peak_reserved_gb": "",
                     "eval_128_wall_s": (eval_rt.get(f"{obj}_128", {}) or {}).get("wall_time_s", ""),
                     "eval_128_fps_pair": (eval_rt.get(f"{obj}_128", {}) or {}).get("fps_pair", ""),
                     "eval_128_peak_alloc_gb": (eval_rt.get(f"{obj}_128", {}) or {}).get("peak_alloc_gb", ""),
                     "eval_256_wall_s": (eval_rt.get(f"{obj}_256", {}) or {}).get("wall_time_s", ""),
                     "eval_256_fps_pair": (eval_rt.get(f"{obj}_256", {}) or {}).get("fps_pair", ""),
                     "eval_256_peak_alloc_gb": (eval_rt.get(f"{obj}_256", {}) or {}).get("peak_alloc_gb", "")})
        rb_p = os.path.join(a.b_root_template.format(repo=ROOT, obj=obj), "runtime_final_wrapper.json")
        rb = json.load(open(rb_p)) if os.path.exists(rb_p) else {}
        sb_p = os.path.join(a.b_root_template.format(repo=ROOT, obj=obj), "train_summary.json")
        sb = json.load(open(sb_p)) if os.path.exists(sb_p) else {}
        rows.append({"object": obj, "method": "IR-HGP_10k", "iterations": 10000,
                     "geometry_time_s": round(gtime, 1) if np.isfinite(gtime) else "",
                     "prior_inference_s": round(float(prt.get("wall_time_s", float("nan"))), 1) if prt else "",
                     "prior_inference_peak_gpu_mem_mib": prt.get("peak_gpu_mem_mib", ""),
                     "prior_fusion_s": round(float(fus.get("runtime_s", float("nan"))), 2) if fus else "",
                     "prior_fusion_peak_gpu_mem_mib": fus.get("peak_gpu_mem_mib_fusion", ""),
                     "prior_global_conf": round(pconf, 4) if np.isfinite(pconf) else "",
                     "stage2_train_wall_s": rb.get("wall_time_s", ""), "stage2_train_loop_s": round(float(sb.get("wall_time_s", float("nan"))), 1) if sb else "",
                     "stage2_peak_gpu_mem_mib_sampled": rb.get("peak_gpu_mem_mib_sampled", ""),
                     "stage2_peak_alloc_gb": round(float(sb.get("peak_alloc_gb", float("nan"))), 2) if sb else "",
                     "stage2_peak_reserved_gb": round(float(sb.get("peak_reserved_gb", float("nan"))), 2) if sb else "",
                     "eval_128_wall_s": (eval_rt.get(f"{obj}_128", {}) or {}).get("wall_time_s", ""),
                     "eval_128_fps_pair": (eval_rt.get(f"{obj}_128", {}) or {}).get("fps_pair", ""),
                     "eval_128_peak_alloc_gb": (eval_rt.get(f"{obj}_128", {}) or {}).get("peak_alloc_gb", ""),
                     "eval_256_wall_s": (eval_rt.get(f"{obj}_256", {}) or {}).get("wall_time_s", ""),
                     "eval_256_fps_pair": (eval_rt.get(f"{obj}_256", {}) or {}).get("fps_pair", ""),
                     "eval_256_peak_alloc_gb": (eval_rt.get(f"{obj}_256", {}) or {}).get("peak_alloc_gb", "")})
    fields = list(rows[0].keys())
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print("wrote", a.out_csv, len(rows))


if __name__ == "__main__":
    main()

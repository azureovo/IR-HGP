#!/usr/bin/env python3
"""Resilient sharded runner for the official Synthetic4Relight evaluator.

Each child evaluates one view subset in an isolated subprocess (OptiX asserts can terminate
CUDA processes); failed shards are retried and recursively split.  The parent stores shards
under a cache directory keyed by the full evaluation fingerprint supplied by the evaluator.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys


def parse_indices(s):
    return [int(x) for x in s.split(",") if x.strip() != ""]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _validate_rows(rows, indices, task):
    expected = len(indices) * (2 if task == "relighting" else 1)
    if len(rows) != expected:
        return False
    if task == "relighting":
        for env in ("envmap6", "envmap12"):
            got = sorted(int(r["view_id"]) for r in rows if r.get("environment") == env)
            if got != sorted(indices):
                return False
        return True
    got = sorted(int(r["view_id"]) for r in rows)
    return got == sorted(indices)


def child_main(a):
    indices = parse_indices(a.indices)
    out_dir = os.path.join(a.shard_dir, a.task)
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env["IRGS_ROOT"] = a.repo
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    cmd = [sys.executable, os.path.join(a.repo, "irgs_unified_eval.py"),
           "-m", a.model_path, "-s", a.source_path,
           "--iteration", str(int(a.iteration)), "--albedo_rescale", str(int(a.albedo_rescale)),
           "--tasks", a.task, "--view_indices", ",".join(str(x) for x in indices),
           "--output_dir", out_dir, "--max_views", "0",
           "--diffuse_sample_num", str(int(a.diffuse_sample_num)),
           "--light_sample_num", str(int(a.light_sample_num)),
           "--chunk_pixels", str(int(a.chunk_pixels))]
    if a.scale_json:
        cmd += ["--scale_json", a.scale_json]
    if a.env_root:
        cmd += ["--env_root", a.env_root]
    if a.no_lpips:
        cmd += ["--no_lpips"]
    if a.save_views:
        cmd += ["--save_views", a.save_views]
    print("[irhgp-eval-shard] child", a.task, indices[:1], "..", indices[-1:], flush=True)
    rc = subprocess.run(cmd, cwd=a.repo, env=env).returncode
    if rc != 0:
        raise RuntimeError("official evaluator child rc=%d" % rc)
    mc = os.path.join(out_dir, a.task, "metrics.csv")
    if not os.path.exists(mc):
        raise RuntimeError("missing child metrics.csv: " + mc)
    rows = read_csv(mc)
    if not _validate_rows(rows, indices, a.task):
        raise RuntimeError("incomplete/invalid child rows for %s views=%s" % (a.task, indices))
    json.dump(rows, open(os.path.join(a.shard_dir, "rows.json"), "w"), indent=1)


def _shard_name(indices):
    h = hashlib.md5(",".join(str(x) for x in indices).encode("utf-8")).hexdigest()[:8]
    return "views_%04d_%04d_%s" % (min(indices), max(indices), h)


def run_sharded_task(spec, indices, chunk_views=10):
    """Run one task (`nvs` or `relighting`) over explicit indices and return merged rows."""
    task = spec["task"]
    eval_dir = spec["eval_dir"]
    key_hash = spec["cache_key_hash"]
    shard_root = os.path.join(eval_dir, "cache", "shards", task, key_hash)
    os.makedirs(shard_root, exist_ok=True)
    indices = sorted(int(x) for x in indices)
    chunk = max(1, int(chunk_views))
    groups = [indices[i:i + chunk] for i in range(0, len(indices), chunk)]

    def collect(group):
        sd = os.path.join(shard_root, _shard_name(group))
        rp = os.path.join(sd, "rows.json")
        if os.path.exists(rp):
            try:
                rows = json.load(open(rp))
                if _validate_rows(rows, group, task):
                    return rows
            except Exception:
                pass
        attempts = 2 if len(group) > 1 else 5
        for att in range(1, attempts + 1):
            os.makedirs(sd, exist_ok=True)
            log_dir = os.path.join(shard_root, "logs")
            os.makedirs(log_dir, exist_ok=True)
            lp = os.path.join(log_dir, "%s_%s_a%d.log" % (_shard_name(group), task, att))
            cmd = [sys.executable, os.path.abspath(__file__), "--child",
                   "--repo", spec["runtime_root"], "--model_path", spec["model_path"],
                   "--source_path", spec["source_path"], "--task", task,
                   "--iteration", str(int(spec["iteration"])),
                   "--albedo_rescale", str(int(spec["albedo_rescale"])),
                   "--diffuse_sample_num", str(int(spec["diffuse_sample_num"])),
                   "--light_sample_num", str(int(spec["light_sample_num"])),
                   "--chunk_pixels", str(int(spec["chunk_pixels"])),
                   "--scale_json", spec.get("scale_json") or "",
                   "--env_root", spec.get("env_root") or "",
                   "--indices", ",".join(str(x) for x in group), "--shard_dir", sd]
            if spec.get("no_lpips"):
                cmd += ["--no_lpips"]
            if spec.get("save_views"):
                cmd += ["--save_views", spec["save_views"]]
            print("[irhgp-eval-shard] %s %s attempt %d" % (task, _shard_name(group), att), flush=True)
            with open(lp, "w") as lf:
                rc = subprocess.run(cmd, env=spec["env_child"], cwd=spec["runtime_root"],
                                    stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc == 0 and os.path.exists(rp):
                try:
                    rows = json.load(open(rp))
                    if _validate_rows(rows, group, task):
                        return rows
                except Exception:
                    pass
            print("[irhgp-eval-shard] %s %s attempt %d failed rc=%d" %
                  (task, _shard_name(group), att, rc), flush=True)
            if os.path.exists(rp):
                os.remove(rp)
        if len(group) > 1:
            mid = len(group) // 2
            print("[irhgp-eval-shard] splitting shard", _shard_name(group), flush=True)
            return collect(group[:mid]) + collect(group[mid:])
        raise RuntimeError("permanent evaluation shard failure: task=%s view=%s" % (task, group))

    rows = []
    for g in groups:
        rows.extend(collect(g))
    if not _validate_rows(rows, indices, task):
        raise RuntimeError("merged rows failed coverage validation for %s indices=%d" % (task, len(indices)))
    if task == "relighting":
        order = {"envmap6": 0, "envmap12": 1}
        rows.sort(key=lambda r: (order.get(r.get("environment"), 9), int(r["view_id"])))
    else:
        rows.sort(key=lambda r: int(r["view_id"]))
    return rows, shard_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--source_path", required=True)
    ap.add_argument("--task", required=True, choices=["nvs", "relighting"])
    ap.add_argument("--iteration", type=int, default=20000)
    ap.add_argument("--albedo_rescale", type=int, default=1)
    ap.add_argument("--diffuse_sample_num", type=int, default=512)
    ap.add_argument("--light_sample_num", type=int, default=256)
    ap.add_argument("--chunk_pixels", type=int, default=1024)
    ap.add_argument("--scale_json", default="")
    ap.add_argument("--env_root", default="")
    ap.add_argument("--no_lpips", action="store_true")
    ap.add_argument("--save_views", default="")
    ap.add_argument("--indices", default="")
    ap.add_argument("--shard_dir", default="")
    a = ap.parse_args()
    if not a.child:
        raise SystemExit("eval_sharded.py is driven by irhgp.native.evaluator as a child process")
    child_main(a)


if __name__ == "__main__":
    main()

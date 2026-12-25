#!/usr/bin/env python3
"""Download the public LuxDiT image checkpoint + HDR merger and required CogVideoX components.

Official sources:
  - https://huggingface.co/nvidia/LuxDiT             (luxdit_image, hdr_merge_mlp)
  - https://huggingface.co/zai-org/CogVideoX-5b-I2V  (THUDM/CogVideoX-5b-I2V redirects here; needs vae + scheduler)
Only the components used by LuxDiT single-image inference and hdr_merger are downloaded
(not luxdit_video, not CogVideoX text_encoder/transformer). Requires huggingface_hub
(installed in the LuxDiT environment created by scripts/install_luxdit.sh).
"""
import argparse
import json
import os
import sys

LUXDIT_REVISION = "6c10bcbbe11439660d4bad514250e6d30a32999d"
COG_REVISION = "a6f0f4858a8395e7429d82493864ce92bf73af11"
LUX_PATTERNS = [
    "luxdit_image/config.json",
    "luxdit_image/diffusion_pytorch_model.safetensors",
    "hdr_merge_mlp/config.json",
    "hdr_merge_mlp/diffusion_pytorch_model.safetensors",
    "LICENSE.md",
    "README.md",
]
COG_PATTERNS = [
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "scheduler/scheduler_config.json",
    "model_index.json",
]
REQ_FILES = [
    "LuxDiT/luxdit_image/config.json",
    "LuxDiT/luxdit_image/diffusion_pytorch_model.safetensors",
    "LuxDiT/hdr_merge_mlp/config.json",
    "LuxDiT/hdr_merge_mlp/diffusion_pytorch_model.safetensors",
    "CogVideoX-5b-I2V/vae/config.json",
    "CogVideoX-5b-I2V/vae/diffusion_pytorch_model.safetensors",
    "CogVideoX-5b-I2V/scheduler/scheduler_config.json",
    "CogVideoX-5b-I2V/model_index.json",
]


def repo_root_from_script():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def missing_required(weights_dir):
    out = []
    for rel in REQ_FILES:
        p = os.path.join(weights_dir, rel)
        if not (os.path.isfile(p) and os.path.getsize(p) > 0):
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=os.environ.get("LUXDIT_WEIGHTS") or os.path.join(repo_root_from_script(), "weights"))
    ap.add_argument("--luxdit-repo", default="nvidia/LuxDiT")
    ap.add_argument("--cogvideo-repo", default="zai-org/CogVideoX-5b-I2V",
                    help="CogVideoX model repo (THUDM/CogVideoX-5b-I2V redirects to zai-org/CogVideoX-5b-I2V)")
    ap.add_argument("--luxdit-revision", default=LUXDIT_REVISION)
    ap.add_argument("--cogvideo-revision", default=COG_REVISION)
    ap.add_argument("--check-only", action="store_true", help="only verify the canonical layout; do not download")
    ap.add_argument("--dry-run", action="store_true", help="print what would be downloaded")
    ap.add_argument("--force", action="store_true", help="re-download even if required files exist")
    a = ap.parse_args()
    weights_dir = os.path.abspath(a.weights_dir)
    missing = missing_required(weights_dir)
    print("[weights] target:", weights_dir)
    print("[weights] expected tree: LuxDiT/{luxdit_image,hdr_merge_mlp}, CogVideoX-5b-I2V/{vae,scheduler,model_index.json}")
    if not missing and not a.force and not a.dry_run:
        print("[weights] all required files already present; nothing to download (use --force to refresh).")
        a.check_only = True
    if a.check_only:
        if missing:
            print("[weights] MISSING:")
            for p in missing:
                print("  -", p)
            sys.exit(1)
        print("[weights] OK: required public weights present.")
        return
    if a.dry_run:
        print("[weights] dry-run: would download")
        print("  repo", a.luxdit_repo, "revision", a.luxdit_revision)
        for p in LUX_PATTERNS:
            print("    LuxDiT ->", os.path.join(weights_dir, "LuxDiT", p))
        print("  repo", a.cogvideo_repo, "revision", a.cogvideo_revision)
        for p in COG_PATTERNS:
            print("    CogVideoX ->", os.path.join(weights_dir, "CogVideoX-5b-I2V", p))
        if missing:
            print("[weights] currently missing %d required files" % len(missing))
        return
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    except Exception as e:
        raise SystemExit("[weights] ERROR: huggingface_hub is not importable (%r). Run with the LuxDiT environment Python "
                         "(bash scripts/download_prior_weights.sh) or `pip install huggingface_hub`." % (e,))
    os.makedirs(weights_dir, exist_ok=True)
    jobs = [
        (a.luxdit_repo, a.luxdit_revision, LUX_PATTERNS, os.path.join(weights_dir, "LuxDiT")),
        (a.cogvideo_repo, a.cogvideo_revision, COG_PATTERNS, os.path.join(weights_dir, "CogVideoX-5b-I2V")),
    ]
    for repo_id, rev, patterns, local_dir in jobs:
        print("[weights] downloading %s@%s -> %s" % (repo_id, (rev or "main")[:12], local_dir), flush=True)
        try:
            snapshot_download(repo_id=repo_id, revision=rev, local_dir=local_dir, allow_patterns=patterns)
        except GatedRepoError as e:
            raise SystemExit("[weights] ERROR: %s is gated/requires accepting model terms and an authenticated Hugging Face token. "
                             "Visit the model page, accept its license, run `hf auth login`, then retry. Details: %s" % (repo_id, e))
        except (HfHubHTTPError, RepositoryNotFoundError) as e:
            raise SystemExit("[weights] ERROR: Hugging Face rejected access to %s (%s). Check network/VPN, model id, revision, "
                             "and whether authentication is required. Details: %s" % (repo_id, rev, e))
        except Exception as e:
            raise SystemExit("[weights] ERROR: download failed for %s (network/proxy or storage limit?). "
                             "Check connectivity to huggingface.co and retry; details: %r" % (repo_id, e))
    missing = missing_required(weights_dir)
    if missing:
        print("[weights] ERROR: download completed but required files are missing:")
        for p in missing:
            print("  -", p)
        sys.exit(1)
    entries = []
    for rel in REQ_FILES:
        p = os.path.join(weights_dir, rel)
        entries.append({"path": rel, "size": os.path.getsize(p)})
    json.dump({"luxdit_repo": a.luxdit_repo, "luxdit_revision": a.luxdit_revision,
               "cogvideo_repo": a.cogvideo_repo, "cogvideo_revision": a.cogvideo_revision,
               "files": entries}, open(os.path.join(weights_dir, "weights_manifest.json"), "w"), indent=1)
    print("[weights] PUBLIC_WEIGHTS_READY ->", weights_dir, "(%d files)" % len(entries))


if __name__ == "__main__":
    main()

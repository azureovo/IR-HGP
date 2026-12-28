"""Compatibility and format-detection helpers for the Synthetic4Relight IR-HGP backend."""
import hashlib
import json
import os
import re
import subprocess

IRGS_PINNED_COMMIT = "c484710c17de48b0ee0097135a01b96aaf917d7f"
# IRGS applies this float32 rotation when scene.light_rotate is true (Synthetic4Relight).
ENV_ROTATION = [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]

_CHECKPOINT_RE = re.compile(r"^chkpnt(\d+)\.pth$")


def find_irgs_root(repo_root):
    root = os.environ.get("IRGS_ROOT") or os.path.join(repo_root, "submodules", "IRGS")
    return os.path.abspath(root)


def check_irgs_checkout(irgs_root, allow_unknown_commit=False):
    """Validate the read-only official IRGS dependency and return (root, git_head_or_None)."""
    root = os.path.abspath(irgs_root)
    if not os.path.isdir(root):
        raise RuntimeError(
            "IRGS checkout not found: %s. Clone official IRGS at commit %s into submodules/IRGS or set IRGS_ROOT."
            % (root, IRGS_PINNED_COMMIT))
    required = ["train.py", "train_refgaussian.py", "scene/dataset_readers.py",
                "submodules/diff-surfel-rasterization", "submodules/simple-knn",
                "submodules/raytracing", "submodules/surfel_tracer",
                "assets/bsdf_256_256.bin", "assets/env_map/envmap6.exr", "assets/env_map/envmap12.exr",
                "lpipsPyTorch/modules/lpips.py"]
    missing = [p for p in required if not os.path.exists(os.path.join(root, p))]
    if missing:
        raise RuntimeError(
            "IRGS checkout at %s is incomplete (missing: %s). Follow README.md Installation for commit %s and build "
            "the official CUDA/OptiX extensions." % (root, ", ".join(missing[:5]), IRGS_PINNED_COMMIT))
    head = None
    if os.path.exists(os.path.join(root, ".git")):
        try:
            head = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            head = None
    if head and not head.startswith(IRGS_PINNED_COMMIT[:7]) and not allow_unknown_commit:
        raise RuntimeError(
            "IRGS checkout HEAD=%s does not match the pinned commit %s. Run "
            "`git checkout %s` in IRGS_ROOT or set IRHGP_ALLOW_UNKNOWN_IRGS=1 for local testing."
            % (head, IRGS_PINNED_COMMIT, IRGS_PINNED_COMMIT))
    return root, head


def allow_unknown_irgs_commit():
    return str(os.environ.get("IRHGP_ALLOW_UNKNOWN_IRGS", "0")).strip().lower() in ("1", "true", "yes")


def _legacy_markers(model_dir, iteration):
    base = os.path.join(model_dir, "point_cloud", "iteration_%d" % int(iteration))
    markers = []
    for name in ("training_state.pt", "materials_extra.pt", "normal_res.pt"):
        if os.path.exists(os.path.join(base, name)):
            markers.append(name)
    if os.path.exists(os.path.join(model_dir, "train_summary.json")):
        markers.append("train_summary.json")
    return markers


def _native_markers(model_dir, iteration):
    markers = []
    if os.path.exists(os.path.join(model_dir, "native_modules.json")):
        markers.append("native_modules.json")
    if os.path.exists(os.path.join(model_dir, "chkpnt%d.pth" % int(iteration))):
        markers.append("chkpnt%d.pth" % int(iteration))
    return markers


def detect_model_format(model_dir, iteration):
    """Return 'native', 'legacy', 'missing', or 'unknown' for a model directory/iteration."""
    ply = os.path.join(model_dir, "point_cloud", "iteration_%d" % int(iteration), "point_cloud.ply")
    if not os.path.exists(ply):
        return "missing"
    nm = _native_markers(model_dir, iteration)
    lm = _legacy_markers(model_dir, iteration)
    if nm and lm:
        return "ambiguous"
    if nm:
        return "native"
    if lm:
        return "legacy"
    # Older IR-HGP checkpoints all carry training_state.pt / materials_extra.pt / normal_res.pt.
    # Native IRGS checkpoints written by the native backend carry native_modules.json and chkpnt*.pth.
    return "unknown"


def model_dir_has_legacy(model_dir):
    if os.path.exists(os.path.join(model_dir, "train_summary.json")):
        return True
    pc_root = os.path.join(model_dir, "point_cloud")
    if os.path.isdir(pc_root):
        for name in os.listdir(pc_root):
            base = os.path.join(pc_root, name)
            if not os.path.isdir(base):
                continue
            for marker in ("training_state.pt", "materials_extra.pt", "normal_res.pt"):
                if os.path.exists(os.path.join(base, marker)):
                    return True
    return False


def model_dir_has_native(model_dir):
    if os.path.exists(os.path.join(model_dir, "native_modules.json")):
        return True
    if os.path.isdir(model_dir):
        for name in os.listdir(model_dir):
            if _CHECKPOINT_RE.match(name):
                return True
    return False


def latest_native_checkpoint(model_dir, max_iteration=None):
    """Return the highest-iteration chkpntN.pth in model_dir, optionally requiring N < max_iteration."""
    if not os.path.isdir(model_dir):
        return None, None
    best = None
    for name in os.listdir(model_dir):
        m = _CHECKPOINT_RE.match(name)
        if not m:
            continue
        it = int(m.group(1))
        if max_iteration is not None and it >= int(max_iteration):
            continue
        p = os.path.join(model_dir, name)
        if os.path.isfile(p) and (best is None or it > best[0]):
            best = (it, p)
    if best is None:
        return None, None
    return best


def checkpoint_iteration_from_name(path):
    m = _CHECKPOINT_RE.match(os.path.basename(path))
    return int(m.group(1)) if m else None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fingerprint(model_dir, iteration):
    """Content/stat fingerprint of the evaluation-relevant model artefacts."""
    model_dir = os.path.abspath(model_dir)
    it = int(iteration)
    pc_dir = os.path.join(model_dir, "point_cloud", "iteration_%d" % it)
    entries = []
    for rel in ("point_cloud/iteration_%d/point_cloud.ply" % it,
                "point_cloud/iteration_%d/point_cloud1.map" % it,
                "native_modules.json", "cfg_args"):
        p = os.path.join(model_dir, rel)
        if os.path.isfile(p):
            entries.append([rel, os.path.getsize(p), file_sha256(p)])
    hvd_dir = os.path.join(model_dir, "hvd")
    if os.path.isdir(hvd_dir):
        latest = os.path.join(hvd_dir, "hvd_latest.json")
        if os.path.isfile(latest):
            entries.append(["hvd/hvd_latest.json", os.path.getsize(latest), file_sha256(latest)])
            try:
                meta = json.load(open(latest))
                mp = meta.get("mesh_path") or meta.get("latest_mesh")
                if mp:
                    mp = mp if os.path.isabs(mp) else os.path.join(hvd_dir, os.path.basename(mp))
                    if os.path.isfile(mp):
                        entries.append(["hvd/" + os.path.basename(mp), os.path.getsize(mp), file_sha256(mp)])
            except Exception:
                pass
        for name in sorted(os.listdir(hvd_dir)):
            if name.endswith(".ply") and not any(e[0].endswith("/" + name) for e in entries):
                p = os.path.join(hvd_dir, name)
                entries.append(["hvd/" + name, os.path.getsize(p), file_sha256(p)])
    ck = os.path.join(model_dir, "chkpnt%d.pth" % it)
    if os.path.isfile(ck):
        st = os.stat(ck)
        entries.append(["chkpnt%d.pth" % it, int(st.st_size), int(st.st_mtime_ns)])
    entries.sort()
    payload = json.dumps({"model_dir": model_dir, "iteration": it, "entries": entries}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

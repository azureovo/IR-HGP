"""Build an isolated runtime view of the read-only IRGS checkout with our overlay files.

The user's IRGS checkout is never modified: every non-overlay file is symlinked into a private
runtime directory, and only overlay files (regular files from irhgp/native/irgs_overlay) are
copied there.  Child processes run with cwd/PYTHONPATH/IRGS_ROOT pointing at this runtime directory.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

from irhgp.native.compat import check_irgs_checkout, allow_unknown_irgs_commit

OVERLAY_DIR = Path(__file__).resolve().parent / "irgs_overlay"
MANIFEST_NAME = ".irhgp_overlay_manifest.json"
SCHEMA_VERSION = "1"


def overlay_files():
    files = []
    for p in sorted(OVERLAY_DIR.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
            files.append((str(p.relative_to(OVERLAY_DIR)).replace("\\", "/"), p))
    return files


def overlay_digest():
    h = hashlib.sha256()
    h.update(SCHEMA_VERSION.encode("utf-8"))
    for rel, src in overlay_files():
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(src.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def runtime_root_for(output_root):
    digest = overlay_digest()[:12]
    return os.path.abspath(os.path.join(output_root, "_runtime", "irgs_overlay_" + digest))


def _valid_manifest(runtime_root, irgs_root, digest):
    mp = os.path.join(runtime_root, MANIFEST_NAME)
    if not os.path.isfile(mp):
        return False
    try:
        meta = json.load(open(mp))
        if meta.get("overlay_digest") != digest or meta.get("irgs_root") != os.path.abspath(irgs_root):
            return False
        for rel, _ in overlay_files():
            dst = os.path.join(runtime_root, rel)
            if not os.path.isfile(dst) or os.path.realpath(dst) == os.path.realpath(os.path.join(irgs_root, rel)):
                return False
        return True
    except Exception:
        return False


def ensure_readonly_runtime(irgs_root, runtime_root, verbose=True):
    """Create/reuse an isolated overlay runtime; never writes inside irgs_root."""
    irgs_root, head = check_irgs_checkout(irgs_root, allow_unknown_commit=allow_unknown_irgs_commit())
    runtime_root = os.path.abspath(runtime_root)
    if runtime_root == irgs_root or runtime_root.startswith(irgs_root + os.sep):
        raise RuntimeError("runtime directory must not be inside the read-only IRGS checkout: " + runtime_root)
    digest = overlay_digest()
    if _valid_manifest(runtime_root, irgs_root, digest):
        if verbose:
            print("[irhgp-native] reuse isolated IRGS overlay runtime:", runtime_root, flush=True)
        return runtime_root
    if os.path.isdir(runtime_root):
        shutil.rmtree(runtime_root)
    os.makedirs(runtime_root, exist_ok=True)
    overlays = {rel for rel, _ in overlay_files()}
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
    # Mirror the pristine IRGS tree as a forest of file symlinks in real runtime directories.
    for src_dir, dirs, files in os.walk(irgs_root):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        rel_dir = os.path.relpath(src_dir, irgs_root)
        if rel_dir == ".":
            rel_dir = ""
        dst_dir = os.path.join(runtime_root, rel_dir) if rel_dir else runtime_root
        os.makedirs(dst_dir, exist_ok=True)
        for fname in sorted(files):
            if fname.endswith(".pyc"):
                continue
            rel = os.path.join(rel_dir, fname).replace("\\", "/") if rel_dir else fname
            if rel in overlays:
                continue
            src_file = os.path.join(src_dir, fname)
            dst_file = os.path.join(dst_dir, fname)
            if os.path.lexists(dst_file):
                if os.path.isdir(dst_file) and not os.path.islink(dst_file):
                    continue
                os.unlink(dst_file)
            try:
                os.symlink(os.path.abspath(src_file), dst_file)
            except FileExistsError:
                pass
            except OSError:
                # Fallback for platforms without symlink privileges (e.g. Windows tests).
                try:
                    os.link(os.path.abspath(src_file), dst_file)
                except OSError:
                    shutil.copy2(src_file, dst_file)
    # Copy only the audited overlay files over the runtime tree.
    for rel, src in overlay_files():
        dst = os.path.join(runtime_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    manifest = {
        "schema": SCHEMA_VERSION,
        "overlay_digest": digest,
        "irgs_root": irgs_root,
        "irgs_head": head,
        "files": [rel for rel, _ in overlay_files()],
        "read_only_source": True,
    }
    with open(os.path.join(runtime_root, MANIFEST_NAME), "w") as f:
        json.dump(manifest, f, indent=1)
    if verbose:
        print("[irhgp-native] built isolated IRGS overlay runtime:", runtime_root,
              "(source IRGS untouched:", irgs_root + ")", flush=True)
    return runtime_root


def child_env(runtime_root, repo_root, base_env=None, gpu=None):
    env = dict(os.environ if base_env is None else base_env)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["IRGS_ROOT"] = os.path.abspath(runtime_root)
    env["PYTHONPATH"] = os.path.abspath(runtime_root) + os.pathsep + os.path.abspath(repo_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env

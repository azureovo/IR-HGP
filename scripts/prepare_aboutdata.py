#!/usr/bin/env python3
"""Reorganize official ReCap RelightObj scenes into the per-object/per-light layout used here.

The official RelightObj release stores one folder per object with images and transforms for all
environments. This utility copies each environment's train/test images, filters the combined
transforms_train.json into a per-environment file, renames transforms_test_<env>.json to
transforms_test.json, and copies points3d.ply. Pixel values and camera matrices are not modified.

Example:
    python scripts/prepare_aboutdata.py --src_root /path/to/RelightObj --dst_root data/AboutData \
        --objects ficus musclecar toaster helmet \
        --environments fireplace courtyard forest snow sunset
"""
import argparse
import json
import os
import shutil


DEFAULT_OBJECTS = [
    "chair", "coffee", "drums", "ficus", "helmet", "hotdog",
    "lego", "material", "mic", "musclecar", "ship", "teapot", "toaster",
]
DEFAULT_ENVIRONMENTS = [
    "bridge", "courtyard", "fireplace", "forest", "interior", "night", "snow", "sunset",
]


def copy_env_images(src_dir, dst_dir, env):
    count = 0
    if not os.path.isdir(src_dir):
        print(f"[prepare_aboutdata] warning: missing image directory {src_dir}")
        return count
    for filename in sorted(os.listdir(src_dir)):
        if filename.endswith(f"_{env}.png"):
            shutil.copy2(os.path.join(src_dir, filename), os.path.join(dst_dir, filename))
            count += 1
    return count


def process_object(src_root, dst_root, obj, environments):
    obj_src = os.path.join(src_root, f"{obj}_relight")
    if not os.path.isdir(obj_src):
        print(f"[prepare_aboutdata] skip missing object directory: {obj_src}")
        return
    obj_dst = os.path.join(dst_root, f"{obj}_relight")
    for env in environments:
        env_dst = os.path.join(obj_dst, env)
        train_dst = os.path.join(env_dst, "train")
        test_dst = os.path.join(env_dst, "test")
        os.makedirs(train_dst, exist_ok=True)
        os.makedirs(test_dst, exist_ok=True)

        n_train = copy_env_images(os.path.join(obj_src, "train"), train_dst, env)
        n_test = copy_env_images(os.path.join(obj_src, "test"), test_dst, env)

        src_train_json = os.path.join(obj_src, "transforms_train.json")
        if os.path.exists(src_train_json):
            with open(src_train_json) as f:
                data = json.load(f)
            frames = [fr for fr in data.get("frames", []) if fr.get("file_path", "").endswith(f"_{env}")]
            data["frames"] = frames
            with open(os.path.join(env_dst, "transforms_train.json"), "w") as f:
                json.dump(data, f, indent=4)
        else:
            print(f"[prepare_aboutdata] warning: missing {src_train_json}")

        src_test_json = os.path.join(obj_src, f"transforms_test_{env}.json")
        if os.path.exists(src_test_json):
            shutil.copy2(src_test_json, os.path.join(env_dst, "transforms_test.json"))
        else:
            print(f"[prepare_aboutdata] warning: missing {src_test_json}")

        src_ply = os.path.join(obj_src, "points3d.ply")
        if os.path.exists(src_ply):
            shutil.copy2(src_ply, os.path.join(env_dst, "points3d.ply"))

        print(f"[prepare_aboutdata] {obj}/{env}: train={n_train}, test={n_test}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src_root", required=True, help="official ReCap RelightObj directory")
    ap.add_argument("--dst_root", required=True, help="output AboutData directory")
    ap.add_argument("--objects", nargs="+", default=DEFAULT_OBJECTS)
    ap.add_argument("--environments", nargs="+", default=DEFAULT_ENVIRONMENTS)
    a = ap.parse_args()
    os.makedirs(a.dst_root, exist_ok=True)
    for obj in a.objects:
        process_object(os.path.abspath(a.src_root), os.path.abspath(a.dst_root), obj, a.environments)
    print("[prepare_aboutdata] done ->", os.path.abspath(a.dst_root))


if __name__ == "__main__":
    main()

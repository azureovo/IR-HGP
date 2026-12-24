#!/usr/bin/env python3
"""Prepare per-object train/val/test split JSONs for IR-HGP experiments.

Splits the 200 provided train images into 180 train + 20 held-out validation frames
(frame_idx 9,19,...,199), matching the helmet/fireplace split. Test split is the original
200 test images (never used for model selection). All main-split file paths are absolute.
Also writes a fixed 6-view internal-validation file from validation frames (default
frame_idx 9,49,89,119,159,199) and matching relighting validation transforms from the
relighting scene's TRAIN split at the same frame_idx (never its test split).
"""
import argparse, json, os


def abs_frames(frames, base_dir):
    out = []
    for f in frames:
        fp = f["file_path"]
        if not os.path.isabs(fp):
            fp = os.path.normpath(os.path.join(base_dir, fp))
        if not os.path.splitext(fp)[1]:
            fp = fp + ".png"
        if not os.path.exists(fp):
            cand = fp.replace("/./", "/")
            if os.path.exists(cand):
                fp = cand
        g = dict(f)
        g["file_path"] = fp
        out.append(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--about_root", default=os.environ.get("IRHGP_ABOUT_ROOT", "data/AboutData"))
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--objects", nargs="+", default=["helmet", "musclecar", "toaster", "ficus"])
    ap.add_argument("--light", default="fireplace")
    ap.add_argument("--val_indices", nargs="+", type=int, default=list(range(9, 200, 10)))
    ap.add_argument("--val6_indices", nargs="+", type=int, default=[9, 49, 89, 119, 159, 199])
    ap.add_argument("--relight_lights", nargs="+", default=["courtyard"])
    a = ap.parse_args()
    val_set = set(a.val_indices)
    val6_set = set(a.val6_indices)
    for obj in a.objects:
        src = os.path.join(a.about_root, f"{obj}_relight", a.light)
        tf_train = json.load(open(os.path.join(src, "transforms_train.json")))
        tf_test = json.load(open(os.path.join(src, "transforms_test.json")))
        frames = abs_frames(tf_train["frames"], src)
        tr, va = [], []
        for i, f in enumerate(frames):
            fid = int(f.get("frame_idx", i))
            if fid in val_set:
                va.append(f)
            else:
                tr.append(f)
        test_frames = abs_frames(tf_test["frames"], src)
        out = os.path.join(a.out_root, f"{obj}_relight", a.light)
        os.makedirs(out, exist_ok=True)
        json.dump({"camera_angle_x": tf_train.get("camera_angle_x"), "frames": tr}, open(os.path.join(out, "transforms_train.json"), "w"))
        json.dump({"camera_angle_x": tf_train.get("camera_angle_x"), "frames": va}, open(os.path.join(out, "transforms_val.json"), "w"))
        json.dump({"camera_angle_x": tf_test.get("camera_angle_x"), "frames": test_frames}, open(os.path.join(out, "transforms_test.json"), "w"))
        p3d = os.path.join(out, "points3d.ply")
        if not os.path.exists(p3d):
            os.symlink(os.path.join(src, "points3d.ply"), p3d)
        # fixed internal validation subset
        va6 = [f for f in frames if int(f.get("frame_idx", 0)) in val6_set]
        v6dir = os.path.join(a.out_root, f"{obj}_relight", "val6")
        os.makedirs(v6dir, exist_ok=True)
        json.dump({"camera_angle_x": tf_train.get("camera_angle_x"), "frames": va6},
                  open(os.path.join(v6dir, f"{a.light}_val6.json"), "w"))
        for rl in a.relight_lights:
            rsrc = os.path.join(a.about_root, f"{obj}_relight", rl)
            rp = os.path.join(rsrc, "transforms_train.json")
            if not os.path.exists(rp):
                print(f"WARN missing relight train transforms: {rp}")
                continue
            rtf = json.load(open(rp))
            # keep relight frames' paths as stored (resolved against relight_source_path by evaluator)
            rva6 = [f for f in rtf["frames"] if int(f.get("frame_idx", -1)) in val6_set]
            json.dump({"camera_angle_x": rtf.get("camera_angle_x"), "frames": rva6},
                      open(os.path.join(v6dir, f"{rl}_val6.json"), "w"))
        print(f"{obj}/{a.light}: train={len(tr)} val={len(va)} val6={len(va6)} test={len(test_frames)} -> {out}")


if __name__ == "__main__":
    main()

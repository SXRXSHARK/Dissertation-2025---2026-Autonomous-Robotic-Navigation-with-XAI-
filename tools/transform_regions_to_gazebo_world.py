#!/usr/bin/env python3
import argparse
import json
import copy
import math
import numpy as np


def as_xyz(v):
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.size != 3:
        raise ValueError(f"Expected 3 values, got {v}")
    return a


def transform_xyz(pt, flip_x=False, flip_y=False, yaw_deg=0.0, tx=0.0, ty=0.0, tz=0.0):
    p = np.asarray(pt, dtype=np.float64).copy()

    if flip_x:
        p[0] *= -1.0
    if flip_y:
        p[1] *= -1.0

    yaw = math.radians(float(yaw_deg))
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = float(p[0]), float(p[1])
    p[0] = c * x - s * y + float(tx)
    p[1] = s * x + c * y + float(ty)
    p[2] = float(p[2]) + float(tz)
    return p


def transform_region(reg, flip_x=False, flip_y=False, yaw_deg=0.0, tx=0.0, ty=0.0, tz=0.0):
    out = copy.deepcopy(reg)

    # 1) corners_xyz
    if "corners_xyz" in out:
        corners = np.asarray(out["corners_xyz"], dtype=np.float64)
        corners_tf = np.array(
            [transform_xyz(c, flip_x, flip_y, yaw_deg, tx, ty, tz) for c in corners],
            dtype=np.float64,
        )
        out["corners_xyz"] = corners_tf.tolist()

        # Also update AABB-style fields if present / useful
        mn = corners_tf.min(axis=0)
        mx = corners_tf.max(axis=0)
        out["x_min"], out["x_max"] = float(mn[0]), float(mx[0])
        out["y_min"], out["y_max"] = float(mn[1]), float(mx[1])
        out["z_min"], out["z_max"] = float(mn[2]), float(mx[2])

    # 2) center
    if "center" in out:
        c = as_xyz(out["center"])
        out["center"] = transform_xyz(c, flip_x, flip_y, yaw_deg, tx, ty, tz).tolist()

    # 3) min/max variants
    if "min" in out and "max" in out:
        mn = transform_xyz(as_xyz(out["min"]), flip_x, flip_y, yaw_deg, tx, ty, tz)
        mx = transform_xyz(as_xyz(out["max"]), flip_x, flip_y, yaw_deg, tx, ty, tz)
        lo = np.minimum(mn, mx)
        hi = np.maximum(mn, mx)
        out["min"] = lo.tolist()
        out["max"] = hi.tolist()

    if "min_bound" in out and "max_bound" in out:
        mn = transform_xyz(as_xyz(out["min_bound"]), flip_x, flip_y, yaw_deg, tx, ty, tz)
        mx = transform_xyz(as_xyz(out["max_bound"]), flip_x, flip_y, yaw_deg, tx, ty, tz)
        lo = np.minimum(mn, mx)
        hi = np.maximum(mn, mx)
        out["min_bound"] = lo.tolist()
        out["max_bound"] = hi.tolist()

    if "bounds" in out and isinstance(out["bounds"], dict):
        b = copy.deepcopy(out["bounds"])
        if "min" in b and "max" in b:
            mn = transform_xyz(as_xyz(b["min"]), flip_x, flip_y, yaw_deg, tx, ty, tz)
            mx = transform_xyz(as_xyz(b["max"]), flip_x, flip_y, yaw_deg, tx, ty, tz)
            lo = np.minimum(mn, mx)
            hi = np.maximum(mn, mx)
            b["min"] = lo.tolist()
            b["max"] = hi.tolist()
        if "min_bound" in b and "max_bound" in b:
            mn = transform_xyz(as_xyz(b["min_bound"]), flip_x, flip_y, yaw_deg, tx, ty, tz)
            mx = transform_xyz(as_xyz(b["max_bound"]), flip_x, flip_y, yaw_deg, tx, ty, tz)
            lo = np.minimum(mn, mx)
            hi = np.maximum(mn, mx)
            b["min_bound"] = lo.tolist()
            b["max_bound"] = hi.tolist()
        out["bounds"] = b

    # 4) axis-aligned fields only, if corners_xyz was not present
    if "corners_xyz" not in out and all(k in out for k in ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]):
        corners = np.array([
            [out["x_min"], out["y_min"], out["z_min"]],
            [out["x_min"], out["y_min"], out["z_max"]],
            [out["x_min"], out["y_max"], out["z_min"]],
            [out["x_min"], out["y_max"], out["z_max"]],
            [out["x_max"], out["y_min"], out["z_min"]],
            [out["x_max"], out["y_min"], out["z_max"]],
            [out["x_max"], out["y_max"], out["z_min"]],
            [out["x_max"], out["y_max"], out["z_max"]],
        ], dtype=np.float64)

        corners_tf = np.array(
            [transform_xyz(c, flip_x, flip_y, yaw_deg, tx, ty, tz) for c in corners],
            dtype=np.float64,
        )
        mn = corners_tf.min(axis=0)
        mx = corners_tf.max(axis=0)
        out["x_min"], out["x_max"] = float(mn[0]), float(mx[0])
        out["y_min"], out["y_max"] = float(mn[1]), float(mx[1])
        out["z_min"], out["z_max"] = float(mn[2]), float(mx[2])

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_json", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--flip_x", action="store_true")
    ap.add_argument("--flip_y", action="store_true")
    ap.add_argument("--yaw_deg", type=float, default=0.0)
    ap.add_argument("--tx", type=float, default=0.0)
    ap.add_argument("--ty", type=float, default=0.0)
    ap.add_argument("--tz", type=float, default=-17.2)
    args = ap.parse_args()

    with open(args.in_json, "r") as f:
        obj = json.load(f)

    if isinstance(obj, dict) and "regions" in obj:
        regs = obj["regions"]
        top = copy.deepcopy(obj)
        top["regions"] = [
            transform_region(
                r,
                flip_x=args.flip_x,
                flip_y=args.flip_y,
                yaw_deg=args.yaw_deg,
                tx=args.tx,
                ty=args.ty,
                tz=args.tz,
            )
            for r in regs
        ]
        top.setdefault("meta", {})
        top["meta"]["transformed_to_gazebo_world"] = True
        top["meta"]["applied_transform"] = {
            "flip_x": bool(args.flip_x),
            "flip_y": bool(args.flip_y),
            "yaw_deg": float(args.yaw_deg),
            "tx": float(args.tx),
            "ty": float(args.ty),
            "tz": float(args.tz),
        }
        out_obj = top
    elif isinstance(obj, list):
        out_obj = [
            transform_region(
                r,
                flip_x=args.flip_x,
                flip_y=args.flip_y,
                yaw_deg=args.yaw_deg,
                tx=args.tx,
                ty=args.ty,
                tz=args.tz,
            )
            for r in obj
        ]
    else:
        raise RuntimeError(f"Unsupported JSON format: {args.in_json}")

    with open(args.out_json, "w") as f:
        json.dump(out_obj, f, indent=2)

    print("Saved:", args.out_json)
    print("Applied transform:",
          {"flip_x": args.flip_x, "flip_y": args.flip_y, "yaw_deg": args.yaw_deg,
           "tx": args.tx, "ty": args.ty, "tz": args.tz})


if __name__ == "__main__":
    main()

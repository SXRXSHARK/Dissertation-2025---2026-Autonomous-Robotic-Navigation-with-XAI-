#!/usr/bin/env python3
import argparse
import json
import math
import os
from typing import Dict, Any, Tuple, Optional

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt


def load_pcd(path: str) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        raise RuntimeError(f"Loaded empty point cloud: {path}")
    return pcd


def apply_xy_frame_fix(
    pts: np.ndarray,
    yaw_deg: float,
    tx: float,
    ty: float,
    flip_x: bool,
    flip_y: bool,
) -> np.ndarray:
    out = pts.copy()

    if flip_x:
        out[:, 0] *= -1.0
    if flip_y:
        out[:, 1] *= -1.0

    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)

    x = out[:, 0].copy()
    y = out[:, 1].copy()

    out[:, 0] = c * x - s * y
    out[:, 1] = s * x + c * y

    out[:, 0] += tx
    out[:, 1] += ty
    return out


def load_regions_geom(path: str) -> Dict[str, dict]:
    with open(path, "r") as f:
        d = json.load(f)

    regs = d["regions"] if isinstance(d, dict) and "regions" in d else d
    regions: Dict[str, dict] = {}

    for reg in regs:
        if not isinstance(reg, dict):
            continue

        name = str(reg.get("name", reg.get("label", ""))).strip()
        if not name:
            continue

        t = str(reg.get("type", "")).lower()
        region_dict: Dict[str, Any] = {"type": t}

        if "corners_xyz" in reg:
            corners = np.array(reg["corners_xyz"], dtype=np.float64)
            if corners.ndim == 2 and corners.shape[1] == 3 and corners.shape[0] >= 4:
                region_dict["corners_xyz"] = corners
                region_dict["obb"] = o3d.geometry.OrientedBoundingBox.create_from_points(
                    o3d.utility.Vector3dVector(corners)
                )
                mins = corners.min(axis=0)
                maxs = corners.max(axis=0)
                region_dict["xmin"] = float(mins[0])
                region_dict["xmax"] = float(maxs[0])
                region_dict["y_min"] = float(mins[1])
                region_dict["y_max"] = float(maxs[1])
                region_dict["z_min"] = float(mins[2])
                region_dict["z_max"] = float(maxs[2])

        x0 = reg.get("x_min", reg.get("xmin", None))
        x1 = reg.get("x_max", reg.get("xmax", None))
        y0 = reg.get("y_min", reg.get("ymin", None))
        y1 = reg.get("y_max", reg.get("ymax", None))
        z0 = reg.get("z_min", reg.get("zmin", None))
        z1 = reg.get("z_max", reg.get("zmax", None))

        if x0 is not None and x1 is not None:
            xmin, xmax = sorted([float(x0), float(x1)])
            region_dict["xmin"] = xmin
            region_dict["xmax"] = xmax
        if y0 is not None and y1 is not None:
            ymin, ymax = sorted([float(y0), float(y1)])
            region_dict["y_min"] = ymin
            region_dict["y_max"] = ymax
        if z0 is not None and z1 is not None:
            zmin, zmax = sorted([float(z0), float(z1)])
            region_dict["z_min"] = zmin
            region_dict["z_max"] = zmax

        regions[name] = region_dict

    return regions


def crop_mask_aabb(
    xyz: np.ndarray,
    reg: dict,
    margin: float,
) -> np.ndarray:
    if not all(k in reg for k in ["xmin", "xmax", "y_min", "y_max", "z_min", "z_max"]):
        return np.zeros((xyz.shape[0],), dtype=bool)

    return (
        (xyz[:, 0] >= reg["xmin"] - margin) & (xyz[:, 0] <= reg["xmax"] + margin) &
        (xyz[:, 1] >= reg["y_min"] - margin) & (xyz[:, 1] <= reg["y_max"] + margin) &
        (xyz[:, 2] >= reg["z_min"] - margin) & (xyz[:, 2] <= reg["z_max"] + margin)
    )


def crop_mask_obb(
    xyz: np.ndarray,
    reg: dict,
    margin: float,
) -> Optional[np.ndarray]:
    if "obb" not in reg:
        return None

    obb = reg["obb"]
    obb_use = o3d.geometry.OrientedBoundingBox(
        obb.center,
        obb.R,
        obb.extent + np.array([2 * margin, 2 * margin, 2 * margin], dtype=np.float64),
    )
    idx = obb_use.get_point_indices_within_bounding_box(
        o3d.utility.Vector3dVector(xyz.astype(np.float64))
    )
    mask = np.zeros((xyz.shape[0],), dtype=bool)
    if idx:
        mask[np.asarray(idx, dtype=np.int64)] = True
    return mask


def save_crop(path: str, xyz: np.ndarray) -> None:
    if xyz.shape[0] == 0:
        return
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    o3d.io.write_point_cloud(path, pcd, compressed=True)


def print_bounds(label: str, xyz: np.ndarray) -> None:
    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)
    print(
        f"{label}: "
        f"x=[{mins[0]:.3f}, {maxs[0]:.3f}] "
        f"y=[{mins[1]:.3f}, {maxs[1]:.3f}] "
        f"z=[{mins[2]:.3f}, {maxs[2]:.3f}] "
        f"n={xyz.shape[0]}"
    )


def plot_overlay_xy(
    xyz: np.ndarray,
    regions: Dict[str, dict],
    out_path: str,
    title: str,
    point_stride: int = 10,
) -> None:
    plt.figure(figsize=(14, 8))

    if xyz.shape[0] > 0:
        pts = xyz[::max(1, point_stride)]
        plt.scatter(pts[:, 0], pts[:, 1], s=0.5)

    for name, reg in regions.items():
        if all(k in reg for k in ["xmin", "xmax", "y_min", "y_max"]):
            xs = [reg["xmin"], reg["xmax"], reg["xmax"], reg["xmin"], reg["xmin"]]
            ys = [reg["y_min"], reg["y_min"], reg["y_max"], reg["y_max"], reg["y_min"]]
            plt.plot(xs, ys)
            cx = 0.5 * (reg["xmin"] + reg["xmax"])
            cy = 0.5 * (reg["y_min"] + reg["y_max"])
            plt.text(cx, cy, name, fontsize=7)

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(title)
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", required=True, help="Input PCD file")
    ap.add_argument("--regions_json", required=True, help="Regions JSON file")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--margin", type=float, default=0.15, help="Region margin")
    ap.add_argument("--voxel", type=float, default=0.0, help="Optional voxel downsample")
    ap.add_argument("--xy_flip_x", action="store_true")
    ap.add_argument("--xy_flip_y", action="store_true")
    ap.add_argument("--xy_yaw_deg", type=float, default=0.0)
    ap.add_argument("--xy_tx", type=float, default=0.0)
    ap.add_argument("--xy_ty", type=float, default=0.0)
    ap.add_argument("--save_crops", action="store_true")
    ap.add_argument("--use_obb", action="store_true", help="Use OBB cropping when corners_xyz exists")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    crops_dir = os.path.join(args.outdir, "crops")
    if args.save_crops:
        os.makedirs(crops_dir, exist_ok=True)

    pcd = load_pcd(args.cloud)
    if args.voxel > 0:
        pcd = pcd.voxel_down_sample(args.voxel)

    xyz = np.asarray(pcd.points).astype(np.float64)
    print_bounds("RAW CLOUD", xyz)

    xyz_tf = apply_xy_frame_fix(
        xyz,
        yaw_deg=args.xy_yaw_deg,
        tx=args.xy_tx,
        ty=args.xy_ty,
        flip_x=args.xy_flip_x,
        flip_y=args.xy_flip_y,
    )
    print_bounds("TRANSFORMED CLOUD", xyz_tf)

    tf_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz_tf))
    tf_cloud_path = os.path.join(args.outdir, "transformed_cloud.pcd")
    o3d.io.write_point_cloud(tf_cloud_path, tf_pcd, compressed=True)

    regions = load_regions_geom(args.regions_json)
    print(f"Loaded {len(regions)} regions from {args.regions_json}")

    summary_rows = []

    for name, reg in sorted(regions.items()):
        if args.use_obb:
            mask = crop_mask_obb(xyz_tf, reg, args.margin)
            if mask is None:
                mask = crop_mask_aabb(xyz_tf, reg, args.margin)
        else:
            mask = crop_mask_aabb(xyz_tf, reg, args.margin)

        count = int(np.count_nonzero(mask))
        crop_xyz = xyz_tf[mask] if count > 0 else np.empty((0, 3), dtype=np.float64)

        row = {
            "name": name,
            "count": count,
            "xmin": reg.get("xmin"),
            "xmax": reg.get("xmax"),
            "y_min": reg.get("y_min"),
            "y_max": reg.get("y_max"),
            "z_min": reg.get("z_min"),
            "z_max": reg.get("z_max"),
            "has_obb": "obb" in reg,
        }
        summary_rows.append(row)

        print(
            f"{name:>12} | count={count:5d} | "
            f"x=[{reg.get('xmin', float('nan')):.3f}, {reg.get('xmax', float('nan')):.3f}] "
            f"y=[{reg.get('y_min', float('nan')):.3f}, {reg.get('y_max', float('nan')):.3f}] "
            f"z=[{reg.get('z_min', float('nan')):.3f}, {reg.get('z_max', float('nan')):.3f}] "
            f"| obb={row['has_obb']}"
        )

        if args.save_crops and count > 0:
            save_crop(os.path.join(crops_dir, f"{name}.pcd"), crop_xyz)

    summary_path = os.path.join(args.outdir, "region_counts.json")
    with open(summary_path, "w") as f:
        json.dump(summary_rows, f, indent=2)

    overlay_path = os.path.join(args.outdir, "overlay_xy.png")
    plot_overlay_xy(
        xyz_tf,
        regions,
        overlay_path,
        title=(
            f"Cloud vs Regions\n"
            f"flip_x={args.xy_flip_x} flip_y={args.xy_flip_y} "
            f"yaw={args.xy_yaw_deg} tx={args.xy_tx} ty={args.xy_ty}"
        ),
        point_stride=10,
    )

    print()
    print(f"Saved transformed cloud: {tf_cloud_path}")
    print(f"Saved overlay:           {overlay_path}")
    print(f"Saved summary:           {summary_path}")
    if args.save_crops:
        print(f"Saved crops in:          {crops_dir}")


if __name__ == "__main__":
    main()

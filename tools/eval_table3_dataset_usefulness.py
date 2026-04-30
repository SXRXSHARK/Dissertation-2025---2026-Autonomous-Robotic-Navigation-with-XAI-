#!/usr/bin/env python3
import argparse
import os
import json
import csv
import re
import numpy as np
import open3d as o3d

VALID_LABEL_RE = re.compile(r"^(Hole_\d+|Section_\d+)$")


def load_pcd(path, voxel=None):
    p = o3d.io.read_point_cloud(path)
    if len(p.points) == 0:
        raise RuntimeError(f"Loaded PCD has 0 points: {path}")
    if voxel and voxel > 0:
        p = p.voxel_down_sample(voxel)
    return p


def load_regions(path):
    with open(path, "r") as f:
        d = json.load(f)
    if isinstance(d, dict) and "regions" in d:
        return d["regions"]
    if isinstance(d, list):
        return d
    raise RuntimeError(f"Unsupported regions JSON format: {path}")


def region_mask(points, reg, region_pad):
    pad_xyz = np.array([region_pad, region_pad, region_pad], dtype=np.float64)

    if "corners_xyz" in reg:
        corners = np.array(reg["corners_xyz"], dtype=np.float64)
        try:
            obb = o3d.geometry.OrientedBoundingBox.create_from_points(
                o3d.utility.Vector3dVector(corners)
            )
            ext = np.maximum(np.asarray(obb.extent, dtype=np.float64), 1e-6) + 2.0 * pad_xyz
            obb = o3d.geometry.OrientedBoundingBox(obb.center, obb.R, ext)

            pts_vec = o3d.utility.Vector3dVector(points)
            indices = obb.get_point_indices_within_bounding_box(pts_vec)

            mask = np.zeros(len(points), dtype=bool)
            if len(indices) > 0:
                mask[indices] = True
            return mask
        except Exception:
            mn = corners.min(axis=0) - pad_xyz
            mx = corners.max(axis=0) + pad_xyz
            return (
                (points[:, 0] >= mn[0]) & (points[:, 0] <= mx[0]) &
                (points[:, 1] >= mn[1]) & (points[:, 1] <= mx[1]) &
                (points[:, 2] >= mn[2]) & (points[:, 2] <= mx[2])
            )

    t = str(reg.get("type", "")).lower().strip()
    if t in ("rect_hole", "box", "rect", "rectangle", "rect_box"):
        x_min = float(reg["x_min"]) - region_pad
        x_max = float(reg["x_max"]) + region_pad
        y_min = float(reg["y_min"]) - region_pad
        y_max = float(reg["y_max"]) + region_pad
        z_min = float(reg.get("z_min", -1e9)) - region_pad
        z_max = float(reg.get("z_max", 1e9)) + region_pad
        mask = (
            (points[:, 0] >= min(x_min, x_max)) & (points[:, 0] <= max(x_min, x_max)) &
            (points[:, 1] >= min(y_min, y_max)) & (points[:, 1] <= max(y_min, y_max)) &
            (points[:, 2] >= min(z_min, z_max)) & (points[:, 2] <= max(z_min, z_max))
        )
        return mask

    return np.zeros(len(points), dtype=bool)


def count_points_per_region(points, regions_json_path, region_pad):
    regs = load_regions(regions_json_path)
    out = []
    for reg in regs:
        name = str(reg.get("name", reg.get("label", ""))).strip()
        if not name or not VALID_LABEL_RE.match(name):
            continue
        mask = region_mask(points, reg, region_pad)
        cnt = int(np.count_nonzero(mask))
        out.append([name, cnt])
    return out


def extract_points_in_regions(points, regions_json_path, region_pad):
    regs = load_regions(regions_json_path)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)
    combined = np.zeros(len(points), dtype=bool)
    for reg in regs:
        name = str(reg.get("name", reg.get("label", ""))).strip()
        if not name or not VALID_LABEL_RE.match(name):
            continue
        combined |= region_mask(points, reg, region_pad)
    return points[combined]


def count_total_labeled_samples(dataset_root):
    total = 0
    per_label = {}
    for root, _, files in os.walk(dataset_root):
        label = os.path.basename(root)
        if not VALID_LABEL_RE.match(label):
            continue
        for f in files:
            if f.lower().endswith((".pcd", ".npy", ".npz")):
                total += 1
                per_label[label] = per_label.get(label, 0) + 1
    return total, per_label


def save_pcd(points, path):
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] == 0:
        return False
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(points)
    return o3d.io.write_point_cloud(path, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cad_pcd", required=True, help="Full CAD point cloud")
    ap.add_argument("--aligned_lidar_pcd", required=True, help="Aligned LiDAR point cloud")
    ap.add_argument("--regions_json", required=True, help="Regions JSON used for target areas")
    ap.add_argument("--dataset_root", required=True, help="Root folder of generated dataset")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--coverage_thr", type=float, default=0.08)
    ap.add_argument("--region_pad", type=float, default=0.08)
    ap.add_argument("--outdir", default="eval_out_table3")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    cad = load_pcd(args.cad_pcd, voxel=args.voxel)
    lidar = load_pcd(args.aligned_lidar_pcd, voxel=args.voxel)

    cad_pts = np.asarray(cad.points)
    lid_pts = np.asarray(lidar.points)

    cad_region_pts = extract_points_in_regions(cad_pts, args.regions_json, args.region_pad)
    lidar_region_pts = extract_points_in_regions(lid_pts, args.regions_json, args.region_pad)

    coverage_pct = 0.0
    if len(cad_region_pts) > 0 and len(lidar_region_pts) > 0:
        cad_reg_pcd = o3d.geometry.PointCloud()
        cad_reg_pcd.points = o3d.utility.Vector3dVector(cad_region_pts)

        lidar_reg_pcd = o3d.geometry.PointCloud()
        lidar_reg_pcd.points = o3d.utility.Vector3dVector(lidar_region_pts)

        dists = np.asarray(cad_reg_pcd.compute_point_cloud_distance(lidar_reg_pcd))
        covered = np.sum(dists <= args.coverage_thr)
        coverage_pct = 100.0 * covered / len(cad_region_pts)

    region_counts = count_points_per_region(lid_pts, args.regions_json, args.region_pad)
    counts = np.array([c for _, c in region_counts], dtype=float) if region_counts else np.array([], dtype=float)
    avg_points_per_region = float(counts.mean()) if len(counts) else 0.0

    total_samples, per_label = count_total_labeled_samples(args.dataset_root)

    summary = {
        "cad_surface_coverage_percent": float(coverage_pct),
        "avg_points_per_region": float(avg_points_per_region),
        "total_labeled_samples": int(total_samples),
        "coverage_threshold_m": float(args.coverage_thr),
        "voxel_m": float(args.voxel),
        "region_pad_m": float(args.region_pad),
        "regions_json_used": args.regions_json,
        "cad_points_total_after_voxel": int(len(cad_pts)),
        "lidar_points_total_after_voxel": int(len(lid_pts)),
        "cad_points_in_regions": int(len(cad_region_pts)),
        "lidar_points_in_regions": int(len(lidar_region_pts))
    }

    with open(os.path.join(args.outdir, "table3_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(args.outdir, "points_per_region.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "points"])
        w.writerows(region_counts)

    with open(os.path.join(args.outdir, "samples_per_label.json"), "w") as f:
        json.dump(per_label, f, indent=2)

    save_pcd(cad_region_pts, os.path.join(args.outdir, "cad_regions_only.pcd"))
    save_pcd(lidar_region_pts, os.path.join(args.outdir, "lidar_regions_only.pcd"))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

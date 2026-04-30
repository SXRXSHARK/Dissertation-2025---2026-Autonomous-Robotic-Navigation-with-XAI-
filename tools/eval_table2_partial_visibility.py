#!/usr/bin/env python3
import argparse
import json
import os
from typing import List, Tuple

import numpy as np
import open3d as o3d


def load_downsampled_pcd(path: str, voxel: float) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        raise RuntimeError(f"Empty point cloud: {path}")
    if voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    if len(pcd.points) == 0:
        raise RuntimeError(f"Empty point cloud after voxel downsample: {path}")
    return pcd


def get_axis_index(axis: str) -> int:
    axis = axis.lower()
    if axis == "x":
        return 0
    if axis == "y":
        return 1
    if axis == "z":
        return 2
    raise ValueError(f"Unsupported axis: {axis}")


def crop_axis_percent(
    pcd: o3d.geometry.PointCloud,
    axis_idx: int,
    visible_percent: float,
) -> o3d.geometry.PointCloud:
    pts = np.asarray(pcd.points)
    lo = float(np.min(pts[:, axis_idx]))
    hi = float(np.max(pts[:, axis_idx]))
    cut = lo + (visible_percent / 100.0) * (hi - lo)

    mask = pts[:, axis_idx] <= cut
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return o3d.geometry.PointCloud()
    return pcd.select_by_index(idx.tolist())


def crop_to_bbox_with_margin(
    pcd: o3d.geometry.PointCloud,
    bbox_source: o3d.geometry.PointCloud,
    margin_xyz: Tuple[float, float, float],
) -> o3d.geometry.PointCloud:
    if len(pcd.points) == 0 or len(bbox_source.points) == 0:
        return o3d.geometry.PointCloud()

    pts = np.asarray(pcd.points)
    src = np.asarray(bbox_source.points)

    mn = np.min(src, axis=0) - np.array(margin_xyz, dtype=float)
    mx = np.max(src, axis=0) + np.array(margin_xyz, dtype=float)

    mask = (
        (pts[:, 0] >= mn[0]) & (pts[:, 0] <= mx[0]) &
        (pts[:, 1] >= mn[1]) & (pts[:, 1] <= mx[1]) &
        (pts[:, 2] >= mn[2]) & (pts[:, 2] <= mx[2])
    )
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return o3d.geometry.PointCloud()
    return pcd.select_by_index(idx.tolist())


def translate_init_from_centroids(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
) -> np.ndarray:
    s = np.asarray(source.points)
    t = np.asarray(target.points)
    T = np.eye(4)
    T[:3, 3] = np.mean(t, axis=0) - np.mean(s, axis=0)
    return T


def run_icp_coarse_fine(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    max_corr: float,
    init: np.ndarray,
) -> o3d.pipelines.registration.RegistrationResult:
    coarse = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_corr * 2.0,
        init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )

    fine = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_corr,
        coarse.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )
    return fine


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_debug_clouds(
    outdir: str,
    visible_percent: int,
    scan_part: o3d.geometry.PointCloud,
    cad_part: o3d.geometry.PointCloud,
    aligned_cad: o3d.geometry.PointCloud,
) -> None:
    dbg_dir = os.path.join(outdir, "debug_pcds")
    ensure_dir(dbg_dir)

    o3d.io.write_point_cloud(os.path.join(dbg_dir, f"scan_{visible_percent}.pcd"), scan_part)
    o3d.io.write_point_cloud(os.path.join(dbg_dir, f"cad_{visible_percent}.pcd"), cad_part)
    o3d.io.write_point_cloud(os.path.join(dbg_dir, f"cad_aligned_{visible_percent}.pcd"), aligned_cad)


def parse_percents(s: str) -> List[int]:
    vals = []
    for x in s.split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(int(x))
    if not vals:
        raise ValueError("No percents provided")
    return vals


def main():
    ap = argparse.ArgumentParser(description="Visibility-aware Table 2 partial scan evaluation")
    ap.add_argument("--full_scan_pcd", required=True)
    ap.add_argument("--cad_pcd", required=True)
    ap.add_argument("--axis", default="x")
    ap.add_argument("--percents", default="30,50,70,100")
    ap.add_argument("--fitness_thr", type=float, default=0.3)
    ap.add_argument("--rmse_thr", type=float, default=0.3)
    ap.add_argument("--outdir", required=True)

    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--icp_max_corr_m", type=float, default=0.35)

    # CAD crop around each partial scan bbox
    ap.add_argument("--bbox_margin_x", type=float, default=0.20)
    ap.add_argument("--bbox_margin_y", type=float, default=0.20)
    ap.add_argument("--bbox_margin_z", type=float, default=0.20)

    ap.add_argument("--min_points_scan", type=int, default=200)
    ap.add_argument("--min_points_cad", type=int, default=200)
    ap.add_argument("--save_debug_pcds", action="store_true")
    args = ap.parse_args()

    ensure_dir(args.outdir)

    percents = parse_percents(args.percents)
    axis_idx = get_axis_index(args.axis)

    scan_full = load_downsampled_pcd(args.full_scan_pcd, args.voxel)
    cad_full = load_downsampled_pcd(args.cad_pcd, args.voxel)

    results = []

    success_flags = []
    rmses = []

    for p in percents:
        scan_part = crop_axis_percent(scan_full, axis_idx, p)

        if len(scan_part.points) < args.min_points_scan:
            results.append({
                "visible_percent": p,
                "fitness": 0.0,
                "rmse_m": 0.0,
                "success": 0,
                "num_points": int(len(scan_part.points)),
                "cad_points": 0,
                "reason": "scan_too_small",
            })
            success_flags.append(0)
            continue

        # First apply the same axis visibility crop to CAD
        cad_axis = crop_axis_percent(cad_full, axis_idx, p)

        # Then crop CAD to the actual partial scan bbox (+ margin)
        cad_part = crop_to_bbox_with_margin(
            cad_axis,
            scan_part,
            (args.bbox_margin_x, args.bbox_margin_y, args.bbox_margin_z),
        )

        if len(cad_part.points) < args.min_points_cad:
            results.append({
                "visible_percent": p,
                "fitness": 0.0,
                "rmse_m": 0.0,
                "success": 0,
                "num_points": int(len(scan_part.points)),
                "cad_points": int(len(cad_part.points)),
                "reason": "cad_too_small",
            })
            success_flags.append(0)
            continue

        init = translate_init_from_centroids(cad_part, scan_part)
        reg = run_icp_coarse_fine(
            source=cad_part,
            target=scan_part,
            max_corr=args.icp_max_corr_m,
            init=init,
        )

        success = int((reg.fitness >= args.fitness_thr) and (reg.inlier_rmse <= args.rmse_thr))
        success_flags.append(success)
        rmses.append(float(reg.inlier_rmse))

        aligned_cad = cad_part.transform(reg.transformation.copy())

        if args.save_debug_pcds:
            save_debug_clouds(args.outdir, p, scan_part, cad_part, aligned_cad)

        results.append({
            "visible_percent": p,
            "fitness": float(reg.fitness),
            "rmse_m": float(reg.inlier_rmse),
            "success": success,
            "num_points": int(len(scan_part.points)),
            "cad_points": int(len(cad_part.points)),
        })

    success_rate = 100.0 * float(np.mean(success_flags)) if success_flags else 0.0
    mean_rmse = float(np.mean(rmses)) if rmses else 0.0

    summary = {
        "axis": args.axis,
        "percents": percents,
        "fitness_threshold": args.fitness_thr,
        "rmse_threshold": args.rmse_thr,
        "success_rate_percent": success_rate,
        "mean_rmse_m": mean_rmse,
        "voxel_m": args.voxel,
        "icp_max_corr_m": args.icp_max_corr_m,
        "per_percent": results,
    }

    with open(os.path.join(args.outdir, "table2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

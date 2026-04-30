#!/usr/bin/env python3
import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d


def load_pcd(path: str) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        raise RuntimeError(f"Empty point cloud: {path}")
    return np.asarray(pcd.points).copy()


def save_pcd(path: str, pts: np.ndarray, voxel: Optional[float] = None) -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if voxel is not None and voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    ok = o3d.io.write_point_cloud(path, pcd)
    if not ok:
        raise RuntimeError(f"Failed to save point cloud: {path}")


def load_transform_json(path: str) -> np.ndarray:
    with open(path, "r") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "matrix" in obj:
        T = np.array(obj["matrix"], dtype=float)
    else:
        T = np.array(obj, dtype=float)
    if T.shape != (4, 4):
        raise RuntimeError(f"Transform in {path} is not 4x4")
    return T


def load_regions(path: str) -> List[Dict]:
    with open(path, "r") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "regions" in obj:
        regions = obj["regions"]
    elif isinstance(obj, list):
        regions = obj
    else:
        raise RuntimeError(f"Unsupported region JSON format: {path}")
    return regions


def region_name(region: Dict) -> str:
    return str(region.get("name", region.get("label", "")))


def get_region_bounds(region: Dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if all(k in region for k in ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]):
        mn = np.array([region["x_min"], region["y_min"], region["z_min"]], dtype=float)
        mx = np.array([region["x_max"], region["y_max"], region["z_max"]], dtype=float)
        return mn, mx

    if "min" in region and "max" in region:
        return np.array(region["min"], dtype=float), np.array(region["max"], dtype=float)

    if "min_bound" in region and "max_bound" in region:
        return np.array(region["min_bound"], dtype=float), np.array(region["max_bound"], dtype=float)

    if "bounds" in region and isinstance(region["bounds"], dict):
        b = region["bounds"]
        if "min" in b and "max" in b:
            return np.array(b["min"], dtype=float), np.array(b["max"], dtype=float)
        if "min_bound" in b and "max_bound" in b:
            return np.array(b["min_bound"], dtype=float), np.array(b["max_bound"], dtype=float)

    if "center" in region and "size" in region:
        c = np.array(region["center"], dtype=float)
        s = np.array(region["size"], dtype=float) / 2.0
        return c - s, c + s

    if "center" in region and "extent" in region:
        c = np.array(region["center"], dtype=float)
        s = np.array(region["extent"], dtype=float) / 2.0
        return c - s, c + s

    return None, None


def finish_to_scan_frame(
    pts_xyz: np.ndarray,
    cad_z_offset: float,
    flip_x: bool,
    flip_y: bool,
    yaw_deg: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    pts_xyz = pts_xyz.copy()

    pts_xyz[:, 2] += cad_z_offset

    if flip_x:
        pts_xyz[:, 0] *= -1.0
    if flip_y:
        pts_xyz[:, 1] *= -1.0

    yaw = np.deg2rad(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)

    x = pts_xyz[:, 0].copy()
    y = pts_xyz[:, 1].copy()
    pts_xyz[:, 0] = c * x - s * y
    pts_xyz[:, 1] = s * x + c * y

    pts_xyz[:, 0] += tx
    pts_xyz[:, 1] += ty
    return pts_xyz


def apply_homogeneous_transform(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    ones = np.ones((pts.shape[0], 1), dtype=float)
    pts_h = np.hstack([pts, ones])
    out = (T @ pts_h.T).T[:, :3]
    return out


def points_in_box(pts: np.ndarray, mn: np.ndarray, mx: np.ndarray) -> np.ndarray:
    return (
        (pts[:, 0] >= mn[0]) & (pts[:, 0] <= mx[0]) &
        (pts[:, 1] >= mn[1]) & (pts[:, 1] <= mx[1]) &
        (pts[:, 2] >= mn[2]) & (pts[:, 2] <= mx[2])
    )


def rigid_xy_from_points(src_xy: np.ndarray, dst_xy: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Finds 2D rigid transform from src_xy to dst_xy.
    Returns yaw_deg and translation_xy such that:
      dst ≈ R(yaw) @ src + t
    """
    if src_xy.shape[0] < 2 or dst_xy.shape[0] < 2:
        raise ValueError("Need at least 2 points for 2D rigid alignment")

    src_mean = src_xy.mean(axis=0)
    dst_mean = dst_xy.mean(axis=0)

    src_c = src_xy - src_mean
    dst_c = dst_xy - dst_mean

    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    t = dst_mean - (R @ src_mean)
    return yaw, t


def evaluate_candidate(
    cad_pts: np.ndarray,
    scan_pts: np.ndarray,
    regions: List[Dict],
    targets: Optional[set],
    pad: float,
) -> Dict:
    per_region = []
    matched_names = []
    cad_only_names = []
    scan_only_names = []
    unsupported = []

    cad_centroids = []
    scan_centroids = []
    deltas = []

    for r in regions:
        name = region_name(r)
        if not name:
            continue
        if targets and name not in targets:
            continue

        mn, mx = get_region_bounds(r)
        if mn is None or mx is None:
            unsupported.append(name)
            continue

        mn = mn - pad
        mx = mx + pad

        cad_mask = points_in_box(cad_pts, mn, mx)
        scan_mask = points_in_box(scan_pts, mn, mx)

        cad_count = int(cad_mask.sum())
        scan_count = int(scan_mask.sum())

        cad_centroid = None
        scan_centroid = None
        delta = None

        if cad_count > 0:
            cad_centroid = cad_pts[cad_mask].mean(axis=0)
        if scan_count > 0:
            scan_centroid = scan_pts[scan_mask].mean(axis=0)

        both = cad_count > 0 and scan_count > 0
        if both:
            delta = scan_centroid - cad_centroid
            cad_centroids.append(cad_centroid[:2])
            scan_centroids.append(scan_centroid[:2])
            deltas.append(delta)
            matched_names.append(name)
        elif cad_count > 0:
            cad_only_names.append(name)
        elif scan_count > 0:
            scan_only_names.append(name)

        per_region.append({
            "name": name,
            "cad_count": cad_count,
            "scan_count": scan_count,
            "cad_centroid": cad_centroid.tolist() if cad_centroid is not None else None,
            "scan_centroid": scan_centroid.tolist() if scan_centroid is not None else None,
            "delta_scan_minus_cad": delta.tolist() if delta is not None else None,
        })

    cad_centroids_arr = np.array(cad_centroids, dtype=float) if cad_centroids else np.zeros((0, 2))
    scan_centroids_arr = np.array(scan_centroids, dtype=float) if scan_centroids else np.zeros((0, 2))
    deltas_arr = np.array(deltas, dtype=float) if deltas else np.zeros((0, 3))

    suggested_translation = None
    suggested_yaw_deg = None
    suggested_rigid_translation_xy = None

    if len(deltas_arr) >= 1:
        suggested_translation = deltas_arr.mean(axis=0)

    if len(cad_centroids_arr) >= 2:
        try:
            yaw_deg, t_xy = rigid_xy_from_points(cad_centroids_arr, scan_centroids_arr)
            suggested_yaw_deg = float(yaw_deg)
            suggested_rigid_translation_xy = t_xy.tolist()
        except Exception:
            pass

    return {
        "matched_regions": matched_names,
        "cad_only_regions": cad_only_names,
        "scan_only_regions": scan_only_names,
        "unsupported_regions": unsupported,
        "n_matched_regions": len(matched_names),
        "n_cad_only_regions": len(cad_only_names),
        "n_scan_only_regions": len(scan_only_names),
        "per_region": per_region,
        "suggested_translation_scan_minus_cad_xyz": suggested_translation.tolist() if suggested_translation is not None else None,
        "suggested_rigid_xy_correction": {
            "extra_yaw_deg": suggested_yaw_deg,
            "translation_xy": suggested_rigid_translation_xy,
        } if suggested_yaw_deg is not None and suggested_rigid_translation_xy is not None else None,
    }


def build_candidates(
    cad_raw: np.ndarray,
    t_json: Optional[str],
    flip_x: bool,
    flip_y: bool,
    yaw_deg: float,
    tx: float,
    ty: float,
    cad_z_offset: float,
) -> Dict[str, np.ndarray]:
    candidates = {}

    if t_json:
        T = load_transform_json(t_json)
        T_inv = np.linalg.inv(T)

        cad_inv = apply_homogeneous_transform(cad_raw, T_inv)
        cad_inv = finish_to_scan_frame(cad_inv, cad_z_offset, flip_x, flip_y, yaw_deg, tx, ty)
        candidates["inv"] = cad_inv

        cad_direct = apply_homogeneous_transform(cad_raw, T)
        cad_direct = finish_to_scan_frame(cad_direct, cad_z_offset, flip_x, flip_y, yaw_deg, tx, ty)
        candidates["direct"] = cad_direct
    else:
        cad_done = finish_to_scan_frame(cad_raw, cad_z_offset, flip_x, flip_y, yaw_deg, tx, ty)
        candidates["raw_finish"] = cad_done

    return candidates


def main():
    ap = argparse.ArgumentParser(description="Verify alignment between CAD, scan, and regions.")
    ap.add_argument("--cad", required=True, help="Raw CAD PCD path")
    ap.add_argument("--scan", required=True, help="Merged/aligned scan PCD path")
    ap.add_argument("--regions", required=True, help="Aligned regions JSON")
    ap.add_argument("--t-json", default="", help="T_gt_to_cad JSON (optional)")
    ap.add_argument("--flip-x", action="store_true")
    ap.add_argument("--flip-y", action="store_true")
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--tx", type=float, default=0.0)
    ap.add_argument("--ty", type=float, default=0.0)
    ap.add_argument("--cad-z-offset", type=float, default=0.0)
    ap.add_argument("--targets", default="", help="Comma-separated target labels")
    ap.add_argument("--pad", type=float, default=0.02, help="Padding around each region")
    ap.add_argument("--candidate", choices=["auto", "inv", "direct", "raw_finish"], default="auto")
    ap.add_argument("--out-json", default="verify_alignment_summary.json")
    ap.add_argument("--save-best-cad", default="", help="Optional path to save chosen transformed CAD PCD")
    ap.add_argument("--voxel-save", type=float, default=0.03)
    args = ap.parse_args()

    cad_raw = load_pcd(args.cad)
    scan_pts = load_pcd(args.scan)
    regions = load_regions(args.regions)
    targets = {s.strip() for s in args.targets.split(",") if s.strip()} if args.targets else None

    candidates = build_candidates(
        cad_raw=cad_raw,
        t_json=args.t_json if args.t_json else None,
        flip_x=args.flip_x,
        flip_y=args.flip_y,
        yaw_deg=args.yaw_deg,
        tx=args.tx,
        ty=args.ty,
        cad_z_offset=args.cad_z_offset,
    )

    if args.candidate != "auto":
        if args.candidate not in candidates:
            raise RuntimeError(f"Requested candidate '{args.candidate}' not available. Available: {list(candidates.keys())}")
        candidates = {args.candidate: candidates[args.candidate]}

    results = {}
    best_name = None
    best_score = None

    for name, cad_pts in candidates.items():
        res = evaluate_candidate(
            cad_pts=cad_pts,
            scan_pts=scan_pts,
            regions=regions,
            targets=targets,
            pad=args.pad,
        )

        trans = res["suggested_translation_scan_minus_cad_xyz"]
        rigid = res["suggested_rigid_xy_correction"]

        recommended = {
            "current_xy_yaw": {
                "tx": args.tx,
                "ty": args.ty,
                "yaw_deg": args.yaw_deg,
            },
            "suggested_additive_translation_xyz": trans,
            "suggested_new_tx_ty": None,
            "suggested_extra_yaw_deg": None,
            "suggested_new_yaw_deg": None,
        }

        if trans is not None:
            recommended["suggested_new_tx_ty"] = {
                "tx": args.tx + float(trans[0]),
                "ty": args.ty + float(trans[1]),
            }

        if rigid is not None and rigid["extra_yaw_deg"] is not None:
            recommended["suggested_extra_yaw_deg"] = rigid["extra_yaw_deg"]
            recommended["suggested_new_yaw_deg"] = args.yaw_deg + float(rigid["extra_yaw_deg"])

        res["recommended_adjustment"] = recommended
        results[name] = res

        score = (
            int(res["n_matched_regions"]),
            -int(res["n_scan_only_regions"]),
            -int(res["n_cad_only_regions"]),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_name = name

    summary = {
        "inputs": {
            "cad": os.path.abspath(args.cad),
            "scan": os.path.abspath(args.scan),
            "regions": os.path.abspath(args.regions),
            "t_json": os.path.abspath(args.t_json) if args.t_json else "",
            "flip_x": args.flip_x,
            "flip_y": args.flip_y,
            "yaw_deg": args.yaw_deg,
            "tx": args.tx,
            "ty": args.ty,
            "cad_z_offset": args.cad_z_offset,
            "targets": sorted(list(targets)) if targets else [],
            "pad": args.pad,
        },
        "best_candidate": best_name,
        "candidates": results,
    }

    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved summary: {args.out_json}")
    print(f"Best candidate: {best_name}")

    for name, res in results.items():
        print("\n================================================")
        print(f"Candidate: {name}")
        print(f"Matched regions: {res['matched_regions']}")
        print(f"CAD-only regions: {res['cad_only_regions']}")
        print(f"Scan-only regions: {res['scan_only_regions']}")
        print(f"n_matched_regions: {res['n_matched_regions']}")
        print(f"Suggested additive translation xyz: {res['suggested_translation_scan_minus_cad_xyz']}")
        print(f"Suggested rigid XY correction: {res['suggested_rigid_xy_correction']}")
        print(f"Suggested new tx/ty: {res['recommended_adjustment']['suggested_new_tx_ty']}")
        print(f"Suggested new yaw_deg: {res['recommended_adjustment']['suggested_new_yaw_deg']}")

    if args.save_best_cad:
        save_pcd(args.save_best_cad, candidates[best_name], voxel=args.voxel_save)
        print(f"Saved best transformed CAD: {args.save_best_cad}")


if __name__ == "__main__":
    main()

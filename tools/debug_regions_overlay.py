#!/usr/bin/env python3
import os
import json
import csv
import argparse
from typing import List, Dict

import numpy as np
import open3d as o3d


BAG_TARGETS = {
    "1st_hole":  ["Hole_1", "Hole_5", "Hole_9", "Hole_13", "Hole_17"],
    "2nd_hole":  ["Hole_2", "Hole_6", "Hole_10", "Hole_14", "Hole_18"],
    "3rd_hole":  ["Hole_3", "Hole_7", "Hole_11", "Hole_15", "Hole_19"],
    "4th_hole":  ["Hole_4", "Hole_8", "Hole_12", "Hole_16", "Hole_20"],
    "section_1": ["Section_1"],
    "section_2": ["Section_2"],
    "section_3": ["Section_3"],
    "section_4": ["Section_4"],
}


def load_pcd(path: str) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(path)
    if len(pcd.points) == 0:
        raise RuntimeError(f"Loaded PCD has 0 points: {path}")
    return pcd


def load_regions(path: str) -> List[Dict]:
    with open(path, "r") as f:
        data = json.load(f)

    if isinstance(data, list):
        raw_regions = data
    elif isinstance(data, dict) and "regions" in data and isinstance(data["regions"], list):
        raw_regions = data["regions"]
    else:
        raise RuntimeError(f"Region file is empty or invalid: {path}")

    if len(raw_regions) == 0:
        raise RuntimeError(f"Region file contains 0 regions: {path}")

    regions = []
    for r in raw_regions:
        if "label" in r and "min" in r and "max" in r:
            regions.append({
                "label": r["label"],
                "min": r["min"],
                "max": r["max"],
            })
            continue

        if (
            "name" in r and
            "x_min" in r and "x_max" in r and
            "y_min" in r and "y_max" in r and
            "z_min" in r and "z_max" in r
        ):
            regions.append({
                "label": r["name"],
                "min": [r["x_min"], r["y_min"], r["z_min"]],
                "max": [r["x_max"], r["y_max"], r["z_max"]],
            })
            continue

        raise RuntimeError(f"Invalid region entry: {r}")

    return regions


def inflate_region(region: Dict, pad_x: float, pad_y: float, pad_z: float) -> Dict:
    rmin = np.array(region["min"], dtype=np.float64).copy()
    rmax = np.array(region["max"], dtype=np.float64).copy()

    rmin[0] -= pad_x
    rmin[1] -= pad_y
    rmin[2] -= pad_z
    rmax[0] += pad_x
    rmax[1] += pad_y
    rmax[2] += pad_z

    return {
        "label": region["label"],
        "min": rmin.tolist(),
        "max": rmax.tolist(),
    }


def inflate_regions(regions: List[Dict], pad_x: float, pad_y: float, pad_z: float) -> List[Dict]:
    return [inflate_region(r, pad_x, pad_y, pad_z) for r in regions]


def points_in_box(points_xyz: np.ndarray, box_min: np.ndarray, box_max: np.ndarray) -> np.ndarray:
    return np.all((points_xyz >= box_min) & (points_xyz <= box_max), axis=1)


def region_center(region: Dict) -> np.ndarray:
    rmin = np.array(region["min"], dtype=np.float64)
    rmax = np.array(region["max"], dtype=np.float64)
    return 0.5 * (rmin + rmax)


def deterministic_color_from_label(label: str) -> np.ndarray:
    seed = abs(hash(label)) % (2**32)
    rng = np.random.default_rng(seed)
    return rng.uniform(0.2, 0.95, size=3).astype(np.float64)


def save_region_csv(rows: List[Dict], out_csv: str) -> None:
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "label", "count",
            "center_x", "center_y", "center_z",
            "min_x", "min_y", "min_z",
            "max_x", "max_y", "max_z"
        ])
        for row in rows:
            c = row["center"]
            mn = row["min"]
            mx = row["max"]
            writer.writerow([
                row["label"], row["count"],
                c[0], c[1], c[2],
                mn[0], mn[1], mn[2],
                mx[0], mx[1], mx[2],
            ])


def summarize_expected_targets(summary_rows_sorted: List[Dict], bag_name: str) -> None:
    if bag_name not in BAG_TARGETS:
        print(f"\nNo BAG_TARGETS entry for bag '{bag_name}'")
        return

    expected = set(BAG_TARGETS[bag_name])
    print(f"\nExpected targets for '{bag_name}': {sorted(expected)}")

    expected_rows = [r for r in summary_rows_sorted if r["label"] in expected]
    other_rows = [r for r in summary_rows_sorted if r["label"] not in expected]

    expected_total = sum(r["count"] for r in expected_rows)
    other_total = sum(r["count"] for r in other_rows)

    print("\nExpected target counts:")
    for r in sorted(expected_rows, key=lambda x: x["label"]):
        print(f"  {r['label']}: {r['count']} pts")

    print(f"\nTotal expected-target points: {expected_total}")
    print(f"Total non-target points: {other_total}")

    if expected_rows:
        best_expected = max(expected_rows, key=lambda x: x["count"])
        print(f"Best expected match: {best_expected['label']} ({best_expected['count']} pts)")

    if summary_rows_sorted:
        best_overall = summary_rows_sorted[0]
        print(f"Best overall region: {best_overall['label']} ({best_overall['count']} pts)")
        if best_overall["label"] in expected:
            print("Top region is inside the expected bag target set.")
        else:
            print("Top region is NOT inside the expected bag target set.")


def main():
    parser = argparse.ArgumentParser(description="Debug overlay for PCD vs region boxes")
    parser.add_argument("--pcd", required=True)
    parser.add_argument("--regions", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bag-name", default="")
    parser.add_argument("--pad-x", type=float, default=0.0)
    parser.add_argument("--pad-y", type=float, default=0.0)
    parser.add_argument("--pad-z", type=float, default=0.0)
    parser.add_argument("--save-crops", action="store_true")
    parser.add_argument("--min-points", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading PCD: {args.pcd}")
    pcd = load_pcd(args.pcd)
    points = np.asarray(pcd.points, dtype=np.float64)
    print(f"Loaded {len(points)} points")
    print(f"PCD bounds min: {points.min(axis=0)}")
    print(f"PCD bounds max: {points.max(axis=0)}")

    print(f"Loading regions: {args.regions}")
    regions = load_regions(args.regions)

    if args.pad_x > 0 or args.pad_y > 0 or args.pad_z > 0:
        print(f"Inflating regions by pad_x={args.pad_x}, pad_y={args.pad_y}, pad_z={args.pad_z}")
        regions_used = inflate_regions(regions, args.pad_x, args.pad_y, args.pad_z)
    else:
        regions_used = regions

    all_mins = np.array([r["min"] for r in regions_used], dtype=np.float64)
    all_maxs = np.array([r["max"] for r in regions_used], dtype=np.float64)
    print(f"Region bounds min: {all_mins.min(axis=0)}")
    print(f"Region bounds max: {all_maxs.max(axis=0)}")

    overlay_colors = np.tile(np.array([[0.65, 0.65, 0.65]], dtype=np.float64), (len(points), 1))
    overlay_claimed = np.full(len(points), fill_value=-1, dtype=np.int32)

    summary_rows = []
    crop_dir = os.path.join(args.out_dir, "crops")
    if args.save_crops:
        os.makedirs(crop_dir, exist_ok=True)

    for region_idx, region in enumerate(regions_used):
        label = region["label"]
        box_min = np.array(region["min"], dtype=np.float64)
        box_max = np.array(region["max"], dtype=np.float64)

        mask = points_in_box(points, box_min, box_max)
        idx = np.where(mask)[0]
        count = int(len(idx))

        unclaimed = idx[overlay_claimed[idx] < 0]
        if len(unclaimed) > 0:
            overlay_colors[unclaimed] = deterministic_color_from_label(label)
            overlay_claimed[unclaimed] = region_idx

        center = region_center(region)

        summary_rows.append({
            "label": label,
            "count": count,
            "center": center.tolist(),
            "min": box_min.tolist(),
            "max": box_max.tolist(),
            "indices": idx,
        })

        if args.save_crops and count >= args.min_points:
            crop_pcd = o3d.geometry.PointCloud()
            crop_pcd.points = o3d.utility.Vector3dVector(points[idx])
            if len(np.asarray(pcd.colors)) == len(points):
                crop_pcd.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[idx])
            crop_path = os.path.join(crop_dir, f"{label}.pcd")
            o3d.io.write_point_cloud(crop_path, crop_pcd)
            print(f"Saved crop: {crop_path} ({count} pts)")

    summary_rows_sorted = sorted(summary_rows, key=lambda x: x["count"], reverse=True)

    print("\nTop regions by point count:")
    for row in summary_rows_sorted[:args.top_k]:
        print(f"  {row['label']}: {row['count']} pts")

    if args.bag_name:
        summarize_expected_targets(summary_rows_sorted, args.bag_name)

    overlay_pcd = o3d.geometry.PointCloud()
    overlay_pcd.points = o3d.utility.Vector3dVector(points)
    overlay_pcd.colors = o3d.utility.Vector3dVector(overlay_colors)
    overlay_path = os.path.join(args.out_dir, "overlay_colored_by_region.pcd")
    o3d.io.write_point_cloud(overlay_path, overlay_pcd)
    print(f"\nSaved colored overlay PCD: {overlay_path}")

    summary_csv = os.path.join(args.out_dir, "region_counts.csv")
    save_region_csv(summary_rows_sorted, summary_csv)
    print(f"Saved summary CSV: {summary_csv}")

    summary_json = os.path.join(args.out_dir, "region_counts.json")
    with open(summary_json, "w") as f:
        json.dump([
            {
                "label": row["label"],
                "count": row["count"],
                "center": row["center"],
                "min": row["min"],
                "max": row["max"],
            }
            for row in summary_rows_sorted
        ], f, indent=2)
    print(f"Saved summary JSON: {summary_json}")

    nonzero = [r for r in summary_rows_sorted if r["count"] > 0]
    print(f"\nNonzero regions: {len(nonzero)} / {len(summary_rows_sorted)}")
    if len(nonzero) == 0:
        print("No points fell inside any region. This usually means frame mismatch, bad registration, or boxes too strict.")


if __name__ == "__main__":
    main()

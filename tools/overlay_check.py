#!/usr/bin/env python3
import os
import glob
import json
import argparse
import re
from typing import Dict, List, Tuple, Optional

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


_BAG_TARGETS = {
    "1st_hole": ["Hole_1", "Section_1", "Hole_5", "Section_2", "Hole_9", "Section_3", "Hole_13", "Section_4", "Hole_17"],
    "2nd_hole": ["Hole_2", "Section_1", "Hole_6", "Section_2", "Hole_10", "Section_3", "Hole_14", "Section_4", "Hole_18"],
    "3rd_hole": ["Hole_3", "Section_1", "Hole_7", "Section_2", "Hole_11", "Section_3", "Hole_15", "Section_4", "Hole_19"],
    "4th_hole": ["Hole_4", "Section_1", "Hole_8", "Section_2", "Hole_12", "Section_3", "Hole_16", "Section_4", "Hole_20"],
}


def normalize_bag_name(name: str) -> str:
    s = str(name).strip().lower()
    s = s.replace("wing_3d_scan_-_", "")
    s = s.replace("wing_3d_scan - ", "")
    s = s.replace("wing_3d_scan-", "")
    s = s.replace("-", "_")
    s = s.replace(" ", "_")
    s = re.sub(r"_+", "_", s)
    return s


def targets_for_bag(bag_name: str) -> List[str]:
    return _BAG_TARGETS.get(normalize_bag_name(bag_name), [])


def infer_bag_name_from_path(path: str) -> Optional[str]:
    tail = os.path.basename(os.path.dirname(path.rstrip("/")))
    return normalize_bag_name(tail)


def load_regions_xy(reg_path: str):
    with open(reg_path, "r") as f:
        d = json.load(f)

    regs = d["regions"] if isinstance(d, dict) and "regions" in d else d

    holes = []
    secs = []
    reg_map = {}

    print(f"[DEBUG] Loaded JSON root type: {type(d).__name__}")
    print(f"[DEBUG] Number of raw region entries: {len(regs)}")

    for i, r in enumerate(regs):
        if not isinstance(r, dict):
            continue

        name = str(r.get("name", r.get("label", ""))).strip()
        t = str(r.get("type", "")).lower().strip()

        if not name:
            if i < 5:
                print(f"[DEBUG] Region {i} missing name/label: {r}")
            continue

        if i < 5:
            print(f"[DEBUG] Region {i}: name={name}, type={t}, keys={sorted(list(r.keys()))}")

        is_hole = name.startswith("Hole_")
        is_section = name.startswith("Section_")

        # Format A: min/max vectors  -> your current JSON
        if "min" in r and "max" in r:
            mn = r["min"]
            mx = r["max"]
            if isinstance(mn, (list, tuple)) and isinstance(mx, (list, tuple)) and len(mn) >= 2 and len(mx) >= 2:
                x0 = float(mn[0])
                y0 = float(mn[1])
                x1 = float(mx[0])
                y1 = float(mx[1])

                xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
                ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)

                if is_hole:
                    yc = 0.5 * (ymin + ymax)
                    holes.append((name, xmin, xmax, yc, ymin, ymax))
                    reg_map[name] = {
                        "type": "rect_xy",
                        "xmin": xmin,
                        "xmax": xmax,
                        "yc": yc,
                        "ymin": ymin,
                        "ymax": ymax,
                    }
                    continue

                if is_section:
                    secs.append((name, xmin, xmax, ymin, ymax))
                    reg_map[name] = {
                        "type": "box_xy",
                        "xmin": xmin,
                        "xmax": xmax,
                        "ymin": ymin,
                        "ymax": ymax,
                    }
                    continue

        # Format B: x_min/x_max/y_min/y_max
        if all(k in r for k in ("x_min", "x_max", "y_min", "y_max")):
            x0 = float(r["x_min"])
            x1 = float(r["x_max"])
            y0 = float(r["y_min"])
            y1 = float(r["y_max"])

            xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
            ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)

            if is_hole:
                yc = 0.5 * (ymin + ymax)
                holes.append((name, xmin, xmax, yc, ymin, ymax))
                reg_map[name] = {
                    "type": "rect_xy",
                    "xmin": xmin,
                    "xmax": xmax,
                    "yc": yc,
                    "ymin": ymin,
                    "ymax": ymax,
                }
                continue

            if is_section:
                secs.append((name, xmin, xmax, ymin, ymax))
                reg_map[name] = {
                    "type": "box_xy",
                    "xmin": xmin,
                    "xmax": xmax,
                    "ymin": ymin,
                    "ymax": ymax,
                }
                continue

        # Format C: circle-style region
        if is_hole and "center" in r and "radius" in r and "y_min" in r and "y_max" in r:
            center = r["center"]
            cx = float(center[0])
            rr = float(r["radius"])
            y0 = float(r["y_min"])
            y1 = float(r["y_max"])

            xmin = cx - rr
            xmax = cx + rr
            ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
            yc = 0.5 * (ymin + ymax)

            holes.append((name, xmin, xmax, yc, ymin, ymax))
            reg_map[name] = {
                "type": "rect_xy",
                "xmin": xmin,
                "xmax": xmax,
                "yc": yc,
                "ymin": ymin,
                "ymax": ymax,
            }
            continue

    holes.sort(key=lambda x: int(x[0].split("_")[1]))
    secs.sort(key=lambda x: int(x[0].split("_")[1]))

    print("loaded holes:", len(holes))
    print("loaded secs :", len(secs))
    print("loaded regs :", len(reg_map))

    if len(reg_map) == 0:
        print("[DEBUG] No regions parsed. Showing up to first 5 raw entries:")
        for r in regs[:5]:
            print(r)

    return holes, secs, reg_map


def merge_coverage_pcd(cov_dir: str, voxel: float = 0.05):
    paths = sorted(glob.glob(os.path.join(cov_dir, "*.pcd")))
    if not paths:
        return None, []

    p_all = o3d.geometry.PointCloud()
    for p in paths:
        q = o3d.io.read_point_cloud(p)
        if len(q.points) > 0:
            p_all += q

    if len(p_all.points) == 0:
        return None, paths

    if voxel > 0:
        p_all = p_all.voxel_down_sample(voxel)

    return p_all, paths


def compute_bag_band_xy_from_targets(
    regions: Dict[str, dict],
    targets: List[str],
    margin_x: float,
    margin_y: float,
) -> Optional[Tuple[float, float, float, float]]:
    xs = []
    ys = []

    for name in targets:
        reg = regions.get(name)
        if reg is None:
            continue

        xs.append((float(reg["xmin"]) - margin_x, float(reg["xmax"]) + margin_x))
        ys.append((float(reg["ymin"]) - margin_y, float(reg["ymax"]) + margin_y))

    if not xs or not ys:
        return None

    x_min = min(a for a, _ in xs)
    x_max = max(b for _, b in xs)
    y_min = min(a for a, _ in ys)
    y_max = max(b for _, b in ys)
    return (x_min, x_max, y_min, y_max)


def transform_xy_points(
    XY: np.ndarray,
    flip_x: bool = False,
    flip_y: bool = False,
    yaw_deg: float = 0.0,
    tx: float = 0.0,
    ty: float = 0.0,
) -> np.ndarray:
    Q = np.asarray(XY, dtype=float).copy()

    if flip_x:
        Q[:, 0] *= -1.0
    if flip_y:
        Q[:, 1] *= -1.0

    th = np.deg2rad(yaw_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=float)
    Q = Q @ R.T

    Q[:, 0] += tx
    Q[:, 1] += ty
    return Q


def points_in_region_xy(XY: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> np.ndarray:
    return (
        (XY[:, 0] >= xmin) &
        (XY[:, 0] <= xmax) &
        (XY[:, 1] >= ymin) &
        (XY[:, 1] <= ymax)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coverage_dir", help="Directory containing coverage_full *.pcd files")
    ap.add_argument("regions_json", help="regions json")
    ap.add_argument("--bag-name", default="", help="Bag name to highlight target corridor")
    ap.add_argument("--margin-x", type=float, default=1.5)
    ap.add_argument("--margin-y", type=float, default=1.0)
    ap.add_argument("--max-points", type=int, default=200000)
    ap.add_argument("--merge-voxel", type=float, default=0.05)
    ap.add_argument("--out", default="", help="Optional output image path")

    ap.add_argument("--flip-x", action="store_true", help="Flip cloud X before plotting")
    ap.add_argument("--flip-y", action="store_true", help="Flip cloud Y before plotting")
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="Rotate cloud in XY before plotting")
    ap.add_argument("--tx", type=float, default=0.0, help="Translate cloud X before plotting")
    ap.add_argument("--ty", type=float, default=0.0, help="Translate cloud Y before plotting")
    ap.add_argument("--invert-x-axis", action="store_true", help="Invert displayed X axis")

    ap.add_argument("--show-hits", action="store_true", help="Highlight points inside regions")
    ap.add_argument("--show-hits-only", action="store_true", help="Only display hit points, not all cloud points")
    ap.add_argument("--min-hit-points", type=int, default=30, help="Minimum hit count to label a region as HIT")
    ap.add_argument("--label-all-regions", action="store_true", help="Draw names for all regions, not only targets")

    args = ap.parse_args()

    cov_dir = args.coverage_dir
    reg_path = args.regions_json

    holes, secs, reg_map = load_regions_xy(reg_path)
    pcd, paths = merge_coverage_pcd(cov_dir, voxel=args.merge_voxel)

    bag_name = args.bag_name.strip() or infer_bag_name_from_path(cov_dir) or ""
    bag_targets = targets_for_bag(bag_name) if bag_name else []
    bag_band = None
    if bag_targets:
        bag_band = compute_bag_band_xy_from_targets(
            reg_map, bag_targets, args.margin_x, args.margin_y
        )

    print("Overlay Coverage Full (XY top view)")
    print(" coverage_dir:", cov_dir)
    print(" regions_json :", reg_path)
    print(" frames:", len(paths))
    print(" bag_name:", bag_name if bag_name else "(none)")
    print(" bag_targets:", bag_targets)
    print("Transform used:")
    print("  flip_x       :", args.flip_x)
    print("  flip_y       :", args.flip_y)
    print("  yaw_deg      :", args.yaw_deg)
    print("  tx           :", args.tx)
    print("  ty           :", args.ty)
    print("  invert_x_axis:", args.invert_x_axis)

    fig, ax = plt.subplots(figsize=(13, 9))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)

    ttl = f"Overlay Coverage Full (XY top view)\n{cov_dir}\nframes={len(paths)}"
    if bag_name:
        ttl += f"\nbag={bag_name}"
    ttl += (
        f"\nflip_x={args.flip_x}, flip_y={args.flip_y}, "
        f"yaw={args.yaw_deg:.3f}, tx={args.tx:.3f}, ty={args.ty:.3f}"
    )
    ax.set_title(ttl)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")

    XY = None
    if pcd is not None:
        P = np.asarray(pcd.points, float)
        XY_raw = P[:, [0, 1]]
        XY = transform_xy_points(
            XY_raw,
            flip_x=args.flip_x,
            flip_y=args.flip_y,
            yaw_deg=args.yaw_deg,
            tx=args.tx,
            ty=args.ty,
        )

        if not args.show_hits_only:
            take = min(args.max_points, len(XY))
            if len(XY) > take:
                idx = np.random.choice(len(XY), size=take, replace=False)
            else:
                idx = np.arange(len(XY))

            ax.scatter(XY[idx, 0], XY[idx, 1], s=0.2, alpha=0.35, label="Coverage points")

        c_raw = XY_raw.mean(axis=0)
        c_tf = XY.mean(axis=0)
        ax.scatter([c_tf[0]], [c_tf[1]], s=60, marker="o", label="Cloud Center (transformed)")
        ax.scatter([c_raw[0]], [c_raw[1]], s=40, marker="x", label="Cloud Center (raw)")

    region_hit_summary = []

    if XY is not None and args.show_hits:
        all_hit_mask = np.zeros(len(XY), dtype=bool)

        for name, reg in reg_map.items():
            mask = points_in_region_xy(
                XY,
                float(reg["xmin"]),
                float(reg["xmax"]),
                float(reg["ymin"]),
                float(reg["ymax"]),
            )
            hit_count = int(mask.sum())
            is_hit = hit_count >= args.min_hit_points
            region_hit_summary.append((name, hit_count, is_hit))
            all_hit_mask |= mask

        hit_idx = np.where(all_hit_mask)[0]
        if len(hit_idx) > 0:
            take_hits = min(args.max_points, len(hit_idx))
            if len(hit_idx) > take_hits:
                hit_idx = np.random.choice(hit_idx, size=take_hits, replace=False)

            ax.scatter(
                XY[hit_idx, 0],
                XY[hit_idx, 1],
                s=2.0,
                alpha=0.9,
                label="Hit points (inside regions)"
            )

    for name, x0, x1, y0, y1 in secs:
        is_target = name in bag_targets
        hit_count = None
        is_hit = None

        if XY is not None:
            mask = points_in_region_xy(XY, x0, x1, y0, y1)
            hit_count = int(mask.sum())
            is_hit = hit_count >= args.min_hit_points

        lw = 2.8 if is_target else 1.2
        ls = "-" if is_target else "--"
        alpha = 1.0 if is_target else 0.6

        rect = Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            linewidth=lw,
            linestyle=ls,
            edgecolor="black",
            alpha=alpha,
        )
        ax.add_patch(rect)

        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        ax.plot(cx, cy, marker="o", markersize=3, color="black")

        if args.label_all_regions or is_target:
            txt = name
            if hit_count is not None:
                txt += f"\n{hit_count}"
            ax.text(cx, cy, txt, fontsize=8, ha="center", va="center", color="black")

        if is_hit is not None:
            ax.text(
                x0,
                y1,
                "HIT" if is_hit else "MISS",
                fontsize=8,
                ha="left",
                va="bottom",
                color="black",
            )

    for name, x0, x1, yc, y0, y1 in holes:
        is_target = name in bag_targets
        hit_count = None
        is_hit = None

        if XY is not None:
            mask = points_in_region_xy(XY, x0, x1, y0, y1)
            hit_count = int(mask.sum())
            is_hit = hit_count >= args.min_hit_points

            if args.show_hits and hit_count > 0:
                idx = np.where(mask)[0]
                take = min(3000, len(idx))
                if len(idx) > take:
                    idx = np.random.choice(idx, size=take, replace=False)
                ax.scatter(XY[idx, 0], XY[idx, 1], s=3.0, alpha=0.95)

        lw = 2.2 if is_target else 1.0
        alpha = 1.0 if is_target else 0.7
        color = "orange"

        rect = Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            linewidth=lw,
            edgecolor=color,
            alpha=alpha,
        )
        ax.add_patch(rect)

        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        ax.plot(cx, cy, marker="o", markersize=4, color=color)

        label = name
        if hit_count is not None:
            label += f"\n{hit_count}"

        if args.label_all_regions or is_target:
            ax.text(
                cx,
                cy,
                label,
                fontsize=9 if is_target else 7,
                color=color,
                ha="center",
                va="center",
            )

        if is_hit is not None:
            ax.text(
                x0,
                y1,
                "HIT" if is_hit else "MISS",
                fontsize=8,
                color=color,
                ha="left",
                va="bottom",
            )

    if bag_band is not None:
        x_min, x_max, y_min, y_max = bag_band
        rect = Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            fill=False,
            linewidth=3.0,
            linestyle="--",
            edgecolor="black",
        )
        ax.add_patch(rect)
        ax.text(
            x_min,
            y_max,
            "Bag target rectangle",
            fontsize=9,
            ha="left",
            va="bottom",
            color="black",
        )

    if args.invert_x_axis:
        ax.invert_xaxis()

    print("\nRegion hit summary:")
    if XY is None:
        print("  No cloud points loaded.")
    elif len(region_hit_summary) == 0:
        print("  No region hits computed. Check whether reg_map loaded correctly.")
    else:
        for name in sorted(reg_map.keys(), key=lambda s: (0 if s.startswith("Section_") else 1, s)):
            match = [t for t in region_hit_summary if t[0] == name]
            if match:
                _, hit_count, is_hit = match[0]
                print(f"  {name:>10s}: {hit_count:6d}  {'HIT' if is_hit else 'MISS'}")

    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(loc="upper right")

    plt.tight_layout()

    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        plt.savefig(args.out, dpi=180, bbox_inches="tight")
        print("\nSaved figure:", args.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()

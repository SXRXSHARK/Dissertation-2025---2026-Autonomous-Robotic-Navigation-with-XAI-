#!/usr/bin/env python3
import os
import json
import math
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAD_PATH = os.environ.get("CAD_PATH", "/home/saras/slam_ws/tools/a380_centered_final_meters.pcd")
SCAN_PATH = os.environ.get("SCAN_PATH", "/home/saras/slam_ws/logs/eval/wing_3d_scan_-_1st_Hole/aligned_merged_scan_table3_final.pcd")
REGIONS_PATH = os.environ.get("REGIONS_PATH", "/home/saras/slam_ws/tools/Wing_380_Final2_aligned_to_scan_v7.json")
OUT_DIR = os.environ.get("OUT_DIR", "/home/saras/slam_ws/logs/alignment_check_v3")

CAD_Z_OFFSET = float(os.environ.get("CAD_Z_OFFSET", "17.2"))
XY_FLIP_X = os.environ.get("XY_FLIP_X", "true").lower() == "true"
XY_FLIP_Y = os.environ.get("XY_FLIP_Y", "false").lower() == "true"
XY_YAW_DEG = float(os.environ.get("XY_YAW_DEG", "0.0"))
XY_TX = float(os.environ.get("XY_TX", "-27.15"))
XY_TY = float(os.environ.get("XY_TY", "0.0"))

CAD_PRE_R = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)

os.makedirs(OUT_DIR, exist_ok=True)

def sample_points(pts, max_n=50000):
    if len(pts) <= max_n:
        return pts
    idx = np.random.default_rng(0).choice(len(pts), size=max_n, replace=False)
    return pts[idx]

def load_pcd(path):
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float64)
    if len(pts) == 0:
        raise RuntimeError(f"No points in: {path}")
    return pts

def corners_from_minmax(mn, mx):
    xs = [mn[0], mx[0]]
    ys = [mn[1], mx[1]]
    zs = [mn[2], mx[2]]
    out = []
    for x in xs:
        for y in ys:
            for z in zs:
                out.append([x, y, z])
    return np.array(out, dtype=np.float64)

def try_arr(d, *keys):
    for k in keys:
        if isinstance(d, dict) and k in d:
            v = np.asarray(d[k], dtype=np.float64)
            if v.ndim == 1 and len(v) == 3:
                return v
    return None

def region_to_points(region):
    if not isinstance(region, dict):
        return None

    # direct min/max forms
    mn = try_arr(region, "min_bound", "min", "xyz_min", "pmin", "lower", "start")
    mx = try_arr(region, "max_bound", "max", "xyz_max", "pmax", "upper", "end")
    if mn is not None and mx is not None:
        return corners_from_minmax(mn, mx)

    # nested bbox/bounds forms
    for box_key in ["bbox", "bounds", "box", "aabb"]:
        if box_key in region and isinstance(region[box_key], dict):
            box = region[box_key]
            mn = try_arr(box, "min_bound", "min", "xyz_min", "pmin", "lower", "start")
            mx = try_arr(box, "max_bound", "max", "xyz_max", "pmax", "upper", "end")
            if mn is not None and mx is not None:
                return corners_from_minmax(mn, mx)

    # center + size/extents
    c = try_arr(region, "center", "centre", "xyz_center")
    s = try_arr(region, "size", "extent", "extents", "dimensions")
    if c is not None and s is not None:
        return corners_from_minmax(c - 0.5 * s, c + 0.5 * s)

    # explicit axis mins/maxes
    axis_keys = [
        ("x_min", "y_min", "z_min", "x_max", "y_max", "z_max"),
        ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax"),
    ]
    for a in axis_keys:
        if all(k in region for k in a):
            mn = np.array([region[a[0]], region[a[1]], region[a[2]]], dtype=np.float64)
            mx = np.array([region[a[3]], region[a[4]], region[a[5]]], dtype=np.float64)
            return corners_from_minmax(mn, mx)

    # list of corners / points
    for pts_key in ["corners", "vertices", "points"]:
        if pts_key in region:
            pts = np.asarray(region[pts_key], dtype=np.float64)
            if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0:
                return pts

    return None

def load_regions(path):
    with open(path, "r") as f:
        data = json.load(f)

    print("\n=== REGIONS JSON INFO ===")
    print("Top-level type:", type(data).__name__)
    if isinstance(data, dict):
        print("Top-level keys (first 15):", list(data.keys())[:15])
    elif isinstance(data, list):
        print("List length:", len(data))
        if len(data) > 0:
            print("First item type:", type(data[0]).__name__)
            if isinstance(data[0], dict):
                print("First item keys:", list(data[0].keys())[:20])

    raw_regions = []

    if isinstance(data, dict):
        if "regions" in data and isinstance(data["regions"], list):
            raw_regions = data["regions"]
        elif "boxes" in data and isinstance(data["boxes"], list):
            raw_regions = data["boxes"]
        else:
            # dictionary keyed by region name
            for k, v in data.items():
                if isinstance(v, dict):
                    vv = dict(v)
                    vv.setdefault("name", k)
                    raw_regions.append(vv)

    elif isinstance(data, list):
        raw_regions = data

    out = []
    failed = []

    for i, r in enumerate(raw_regions):
        if isinstance(r, dict):
            name = r.get("name", f"region_{i}")
        else:
            name = f"region_{i}"

        pts = region_to_points(r)
        if pts is None or len(pts) == 0:
            failed.append((name, list(r.keys())[:15] if isinstance(r, dict) else type(r).__name__))
            continue

        out.append((name, pts))

    print("Regions parsed:", len(out))
    print("Regions failed:", len(failed))
    if failed:
        print("First 10 failed examples:")
        for name, info in failed[:10]:
            print(" -", name, "keys/info:", info)

    return out

def apply_chain(pts):
    q = np.asarray(pts, dtype=np.float64).copy()
    q = q @ CAD_PRE_R.T
    q[:, 2] += CAD_Z_OFFSET

    if XY_FLIP_X:
        q[:, 0] *= -1.0
    if XY_FLIP_Y:
        q[:, 1] *= -1.0

    yaw = math.radians(XY_YAW_DEG)
    c, s = math.cos(yaw), math.sin(yaw)
    x = q[:, 0].copy()
    y = q[:, 1].copy()
    q[:, 0] = c * x - s * y
    q[:, 1] = s * x + c * y

    q[:, 0] += XY_TX
    q[:, 1] += XY_TY
    return q

def rect_xy(pts):
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return np.array([
        [mn[0], mn[1]],
        [mx[0], mn[1]],
        [mx[0], mx[1]],
        [mn[0], mx[1]],
        [mn[0], mn[1]],
    ], dtype=np.float64)

def rect_xz(pts):
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return np.array([
        [mn[0], mn[2]],
        [mx[0], mn[2]],
        [mx[0], mx[2]],
        [mn[0], mx[2]],
        [mn[0], mn[2]],
    ], dtype=np.float64)

def plot_xy(cad_pts, scan_pts, regions_t):
    fig, ax = plt.subplots(figsize=(12, 9))
    cad_s = sample_points(cad_pts, 40000)
    scan_s = sample_points(scan_pts, 40000)

    ax.scatter(cad_s[:, 0], cad_s[:, 1], s=0.2, alpha=0.35, label="CAD")
    ax.scatter(scan_s[:, 0], scan_s[:, 1], s=0.2, alpha=0.35, label="SCAN")

    for name, pts in regions_t:
        rr = rect_xy(pts)
        ax.plot(rr[:, 0], rr[:, 1], linewidth=1.0)
        cx = rr[:-1, 0].mean()
        cy = rr[:-1, 1].mean()
        ax.text(cx, cy, name, fontsize=7)

    ax.set_title("Alignment check (XY)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True)
    ax.legend()
    ax.set_aspect("equal", adjustable="box")
    ax.invert_xaxis()
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "alignment_xy.png")
    plt.savefig(out, dpi=250)
    print("Saved:", out)

def plot_xz(cad_pts, scan_pts, regions_t):
    fig, ax = plt.subplots(figsize=(12, 9))
    cad_s = sample_points(cad_pts, 40000)
    scan_s = sample_points(scan_pts, 40000)

    ax.scatter(cad_s[:, 0], cad_s[:, 2], s=0.2, alpha=0.35, label="CAD")
    ax.scatter(scan_s[:, 0], scan_s[:, 2], s=0.2, alpha=0.35, label="SCAN")

    for name, pts in regions_t:
        rr = rect_xz(pts)
        ax.plot(rr[:, 0], rr[:, 1], linewidth=1.0)

    ax.set_title("Alignment check (XZ)")
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.grid(True)
    ax.legend()
    ax.set_aspect("equal", adjustable="box")
    ax.invert_xaxis()
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "alignment_xz.png")
    plt.savefig(out, dpi=250)
    print("Saved:", out)

def main():
    print("\n=== USING TRANSFORM CHAIN ===")
    print("POSE FRAME   : /drone/odom")
    print("CAD_PRE_R    :\n", CAD_PRE_R)
    print("CAD_Z_OFFSET :", CAD_Z_OFFSET)
    print("XY_FLIP_X    :", XY_FLIP_X)
    print("XY_FLIP_Y    :", XY_FLIP_Y)
    print("XY_YAW_DEG   :", XY_YAW_DEG)
    print("XY_TX        :", XY_TX)
    print("XY_TY        :", XY_TY)

    cad = load_pcd(CAD_PATH)
    scan = load_pcd(SCAN_PATH)
    regions = load_regions(REGIONS_PATH)

    cad_t = apply_chain(cad)
    regions_t = [(name, apply_chain(pts)) for name, pts in regions]

    print("\n=== BOUNDS ===")
    print("CAD raw bounds  :", cad.min(axis=0), cad.max(axis=0))
    print("CAD xform bounds:", cad_t.min(axis=0), cad_t.max(axis=0))
    print("SCAN bounds     :", scan.min(axis=0), scan.max(axis=0))
    print("Regions loaded  :", len(regions_t))

    print("\n=== CENTERS ===")
    cad_ctr = cad_t.mean(axis=0)
    scan_ctr = scan.mean(axis=0)
    print("CAD center      :", cad_ctr)
    print("SCAN center     :", scan_ctr)
    print("Center delta    :", scan_ctr - cad_ctr)
    print("Note: center delta is only rough, because the merged scan is partial coverage.")

    plot_xy(cad_t, scan, regions_t)
    plot_xz(cad_t, scan, regions_t)

if __name__ == "__main__":
    main()

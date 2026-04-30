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
OUT_DIR = os.environ.get("OUT_DIR", "/home/saras/slam_ws/logs/alignment_check_v2")

CAD_Z_OFFSET = float(os.environ.get("CAD_Z_OFFSET", "0.0"))
XY_FLIP_X = os.environ.get("XY_FLIP_X", "true").lower() == "true"
XY_FLIP_Y = os.environ.get("XY_FLIP_Y", "false").lower() == "true"
XY_YAW_DEG = float(os.environ.get("XY_YAW_DEG", "0.0"))
XY_TX = float(os.environ.get("XY_TX", "-27.5"))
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

def region_to_points(region):
    if isinstance(region, dict):
        if "min_bound" in region and "max_bound" in region:
            mn = np.array(region["min_bound"], dtype=float)
            mx = np.array(region["max_bound"], dtype=float)
            return corners_from_minmax(mn, mx)

        if "bbox" in region and isinstance(region["bbox"], dict):
            box = region["bbox"]
            if "min" in box and "max" in box:
                mn = np.array(box["min"], dtype=float)
                mx = np.array(box["max"], dtype=float)
                return corners_from_minmax(mn, mx)

        if "center" in region and "size" in region:
            c = np.array(region["center"], dtype=float)
            s = np.array(region["size"], dtype=float) / 2.0
            return corners_from_minmax(c - s, c + s)

        if "corners" in region:
            return np.array(region["corners"], dtype=float)

        if "vertices" in region:
            return np.array(region["vertices"], dtype=float)

        if "points" in region:
            return np.array(region["points"], dtype=float)

    return None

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

def load_regions(path):
    with open(path, "r") as f:
        data = json.load(f)

    if isinstance(data, dict):
        if "regions" in data:
            raw_regions = data["regions"]
        elif "boxes" in data:
            raw_regions = data["boxes"]
        else:
            raw_regions = []
            for k, v in data.items():
                if isinstance(v, dict):
                    vv = dict(v)
                    vv.setdefault("name", k)
                    raw_regions.append(vv)
    elif isinstance(data, list):
        raw_regions = data
    else:
        raw_regions = []

    out = []
    for i, r in enumerate(raw_regions):
        pts = region_to_points(r)
        if pts is None or len(pts) == 0:
            continue
        name = r.get("name", f"region_{i}") if isinstance(r, dict) else f"region_{i}"
        out.append((name, pts))
    return out

def apply_chain(pts):
    q = np.asarray(pts, dtype=np.float64).copy()

    # 1) CAD pre-rotation
    q = q @ CAD_PRE_R.T

    # 2) Z offset
    q[:, 2] += CAD_Z_OFFSET

    # 3) XY flips
    if XY_FLIP_X:
        q[:, 0] *= -1.0
    if XY_FLIP_Y:
        q[:, 1] *= -1.0

    # 4) XY yaw
    yaw = math.radians(XY_YAW_DEG)
    c, s = math.cos(yaw), math.sin(yaw)
    x = q[:, 0].copy()
    y = q[:, 1].copy()
    q[:, 0] = c * x - s * y
    q[:, 1] = s * x + c * y

    # 5) XY translation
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

    ax.scatter(cad_s[:, 0], cad_s[:, 1], s=0.2, alpha=0.45, label="CAD")
    ax.scatter(scan_s[:, 0], scan_s[:, 1], s=0.2, alpha=0.45, label="SCAN")

    for name, pts in regions_t:
        rr = rect_xy(pts)
        ax.plot(rr[:, 0], rr[:, 1], linewidth=1.1)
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

    ax.scatter(cad_s[:, 0], cad_s[:, 2], s=0.2, alpha=0.45, label="CAD")
    ax.scatter(scan_s[:, 0], scan_s[:, 2], s=0.2, alpha=0.45, label="SCAN")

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
    print("\n=== Using transform chain ===")
    print("POSE FRAME  : /drone/odom")
    print("CAD_PRE_R   :\n", CAD_PRE_R)
    print("CAD_Z_OFFSET:", CAD_Z_OFFSET)
    print("XY_FLIP_X   :", XY_FLIP_X)
    print("XY_FLIP_Y   :", XY_FLIP_Y)
    print("XY_YAW_DEG  :", XY_YAW_DEG)
    print("XY_TX       :", XY_TX)
    print("XY_TY       :", XY_TY)
    print()

    cad = load_pcd(CAD_PATH)
    scan = load_pcd(SCAN_PATH)
    regions = load_regions(REGIONS_PATH)

    cad_t = apply_chain(cad)
    regions_t = [(name, apply_chain(pts)) for name, pts in regions]

    print("CAD raw bounds     :", cad.min(axis=0), cad.max(axis=0))
    print("CAD transformed    :", cad_t.min(axis=0), cad_t.max(axis=0))
    print("SCAN bounds        :", scan.min(axis=0), scan.max(axis=0))
    print("Regions loaded     :", len(regions_t))

    cad_ctr = cad_t.mean(axis=0)
    scan_ctr = scan.mean(axis=0)
    print("CAD center         :", cad_ctr)
    print("SCAN center        :", scan_ctr)
    print("Center delta       :", scan_ctr - cad_ctr)

    plot_xy(cad_t, scan, regions_t)
    plot_xz(cad_t, scan, regions_t)

if __name__ == "__main__":
    main()

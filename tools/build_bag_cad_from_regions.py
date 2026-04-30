#!/usr/bin/env python3
"""
build_bag_cad_from_regions.py

Recreated dataset/overlay helper for:
- reading a ROS 2 bag
- extracting /drone/points and /drone/odom
- applying the CAD/scan XY alignment transform
- comparing scan points with CAD region boxes
- saving a region-count summary and optional overlay plot

Default settings are based on the recovered project notes:
XY_FLIP_X=true
XY_FLIP_Y=false
XY_YAW_DEG=0.0
XY_TX=-42.0
XY_TY=15.0
POSE_IN=/drone/odom
POSE_MODE=odom
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

try:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import sensor_msgs_py.point_cloud2 as pc2
except Exception as e:
    rosbag2_py = None
    print("[WARN] ROS 2 Python imports failed. Run inside your ROS 2/Singularity environment.")
    print(f"[WARN] Import error: {e}")


# ============================================================
# DEFAULT ALIGNMENT SETTINGS
# ============================================================
XY_FLIP_X = True
XY_FLIP_Y = False
XY_YAW_DEG = 0.0
XY_TX = -42.0
XY_TY = 15.0

POSE_IN = "/drone/odom"
POINTS_IN = "/drone/points"
POSE_MODE = "odom"


def yaw_from_quaternion(q):
    """Return yaw angle from quaternion."""
    x, y, z, w = q.x, q.y, q.z, q.w
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def transform_xy(points, flip_x=True, flip_y=False, yaw_deg=0.0, tx=0.0, ty=0.0):
    """Apply 2D flip, yaw, and translation to point cloud XY."""
    pts = points.copy()

    if flip_x:
        pts[:, 0] *= -1.0
    if flip_y:
        pts[:, 1] *= -1.0

    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)

    x = pts[:, 0].copy()
    y = pts[:, 1].copy()

    pts[:, 0] = c * x - s * y + tx
    pts[:, 1] = s * x + c * y + ty

    return pts


def load_regions(region_json):
    """Load CAD region boxes from JSON."""
    with open(region_json, "r") as f:
        data = json.load(f)

    regions = []

    if isinstance(data, dict):
        if "regions" in data:
            raw_regions = data["regions"]
        elif "boxes" in data:
            raw_regions = data["boxes"]
        else:
            raw_regions = []
            for key, value in data.items():
                if isinstance(value, dict):
                    value = dict(value)
                    value.setdefault("name", key)
                    raw_regions.append(value)
    elif isinstance(data, list):
        raw_regions = data
    else:
        raise ValueError("Unsupported region JSON format")

    for r in raw_regions:
        name = r.get("name") or r.get("label") or r.get("class") or r.get("region")

        # Supports either min/max style or centre/size style
        if all(k in r for k in ["xmin", "xmax", "ymin", "ymax"]):
            xmin, xmax = float(r["xmin"]), float(r["xmax"])
            ymin, ymax = float(r["ymin"]), float(r["ymax"])
            zmin = float(r.get("zmin", -1e9))
            zmax = float(r.get("zmax", 1e9))

        elif all(k in r for k in ["center", "size"]):
            cx, cy, cz = r["center"]
            sx, sy, sz = r["size"]
            xmin, xmax = cx - sx / 2, cx + sx / 2
            ymin, ymax = cy - sy / 2, cy + sy / 2
            zmin, zmax = cz - sz / 2, cz + sz / 2

        elif all(k in r for k in ["cx", "cy", "sx", "sy"]):
            cx, cy = float(r["cx"]), float(r["cy"])
            cz = float(r.get("cz", 0.0))
            sx, sy = float(r["sx"]), float(r["sy"])
            sz = float(r.get("sz", 1e9))
            xmin, xmax = cx - sx / 2, cx + sx / 2
            ymin, ymax = cy - sy / 2, cy + sy / 2
            zmin, zmax = cz - sz / 2, cz + sz / 2

        else:
            print(f"[WARN] Skipping unsupported region format: {r}")
            continue

        regions.append({
            "name": name,
            "xmin": min(xmin, xmax),
            "xmax": max(xmin, xmax),
            "ymin": min(ymin, ymax),
            "ymax": max(ymin, ymax),
            "zmin": min(zmin, zmax),
            "zmax": max(zmin, zmax),
        })

    return regions


def points_in_region(points, region):
    mask = (
        (points[:, 0] >= region["xmin"]) &
        (points[:, 0] <= region["xmax"]) &
        (points[:, 1] >= region["ymin"]) &
        (points[:, 1] <= region["ymax"]) &
        (points[:, 2] >= region["zmin"]) &
        (points[:, 2] <= region["zmax"])
    )
    return mask


def open_bag_reader(bag_path):
    storage_options = rosbag2_py.StorageOptions(
        uri=str(bag_path),
        storage_id="sqlite3"
    )
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr"
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    return reader


def read_bag_points_and_odom(bag_path, points_topic=POINTS_IN, odom_topic=POSE_IN, max_clouds=0):
    """Read point clouds and odometry from a ROS 2 bag."""
    if rosbag2_py is None:
        raise RuntimeError("ROS 2 Python modules are not available.")

    reader = open_bag_reader(bag_path)

    topic_types = reader.get_all_topics_and_types()
    type_map = {t.name: t.type for t in topic_types}

    if points_topic not in type_map:
        raise RuntimeError(f"Point topic {points_topic} not found. Available: {list(type_map.keys())}")

    point_msg_type = get_message(type_map[points_topic])

    odom_msg_type = None
    if odom_topic in type_map:
        odom_msg_type = get_message(type_map[odom_topic])
    else:
        print(f"[WARN] Odom topic {odom_topic} not found. Continuing without odom.")

    odom_records = []
    cloud_records = []
    cloud_count = 0

    print("[INFO] Reading bag...")

    while reader.has_next():
        topic, data, timestamp = reader.read_next()

        if topic == odom_topic and odom_msg_type is not None:
            msg = deserialize_message(data, odom_msg_type)
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            odom_records.append({
                "t": timestamp,
                "x": p.x,
                "y": p.y,
                "z": p.z,
                "yaw": yaw_from_quaternion(q),
            })

        elif topic == points_topic:
            msg = deserialize_message(data, point_msg_type)
            arr = []
            for p in pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True):
                arr.append([p[0], p[1], p[2]])

            if arr:
                pts = np.asarray(arr, dtype=np.float32)
                cloud_records.append({
                    "t": timestamp,
                    "points": pts,
                })
                cloud_count += 1

            if max_clouds > 0 and cloud_count >= max_clouds:
                break

    print(f"[INFO] Loaded {len(cloud_records)} point clouds")
    print(f"[INFO] Loaded {len(odom_records)} odom messages")

    return cloud_records, odom_records


def nearest_odom(timestamp, odom_records):
    if not odom_records:
        return None

    times = np.array([o["t"] for o in odom_records], dtype=np.int64)
    idx = int(np.argmin(np.abs(times - timestamp)))
    return odom_records[idx]


def apply_odom_transform(points, odom):
    """Apply simple odometry pose transform to local cloud."""
    if odom is None:
        return points

    yaw = odom["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)

    x = points[:, 0].copy()
    y = points[:, 1].copy()
    z = points[:, 2].copy()

    out = np.empty_like(points)
    out[:, 0] = c * x - s * y + odom["x"]
    out[:, 1] = s * x + c * y + odom["y"]
    out[:, 2] = z + odom["z"]

    return out


def make_overlay(points, regions, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(10, 8))

    if len(points) > 200000:
        idx = np.random.choice(len(points), 200000, replace=False)
        plot_pts = points[idx]
    else:
        plot_pts = points

    ax.scatter(plot_pts[:, 0], plot_pts[:, 1], s=0.2, alpha=0.4)

    for r in regions:
        w = r["xmax"] - r["xmin"]
        h = r["ymax"] - r["ymin"]
        rect = Rectangle(
            (r["xmin"], r["ymin"]),
            w,
            h,
            fill=False,
            linestyle="--",
            linewidth=1.0
        )
        ax.add_patch(rect)
        ax.text(
            (r["xmin"] + r["xmax"]) / 2,
            (r["ymin"] + r["ymax"]) / 2,
            str(r["name"]),
            ha="center",
            va="center",
            fontsize=7
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Aligned scan points over CAD region boxes")
    ax.grid(True, linewidth=0.3)

    # This matches the earlier plotting behaviour from your notes
    ax.invert_xaxis()

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--bag", required=True, help="Path to ROS 2 bag folder")
    parser.add_argument("--regions", required=True, help="Path to CAD region JSON")
    parser.add_argument("--out", default="bag_cad_region_output", help="Output folder")

    parser.add_argument("--points-topic", default=POINTS_IN)
    parser.add_argument("--odom-topic", default=POSE_IN)
    parser.add_argument("--pose-mode", default=POSE_MODE, choices=["odom", "none"])

    parser.add_argument("--max-clouds", type=int, default=0)

    parser.add_argument("--xy-flip-x", action="store_true", default=XY_FLIP_X)
    parser.add_argument("--no-xy-flip-x", dest="xy_flip_x", action="store_false")
    parser.add_argument("--xy-flip-y", action="store_true", default=XY_FLIP_Y)
    parser.add_argument("--xy-yaw-deg", type=float, default=XY_YAW_DEG)
    parser.add_argument("--xy-tx", type=float, default=XY_TX)
    parser.add_argument("--xy-ty", type=float, default=XY_TY)

    args = parser.parse_args()

    bag_path = Path(args.bag).expanduser()
    region_path = Path(args.regions).expanduser()
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Settings:")
    print(f"  bag         = {bag_path}")
    print(f"  regions     = {region_path}")
    print(f"  points      = {args.points_topic}")
    print(f"  odom        = {args.odom_topic}")
    print(f"  pose_mode   = {args.pose_mode}")
    print(f"  XY_FLIP_X   = {args.xy_flip_x}")
    print(f"  XY_FLIP_Y   = {args.xy_flip_y}")
    print(f"  XY_YAW_DEG  = {args.xy_yaw_deg}")
    print(f"  XY_TX       = {args.xy_tx}")
    print(f"  XY_TY       = {args.xy_ty}")

    regions = load_regions(region_path)
    print(f"[INFO] Loaded {len(regions)} regions")

    cloud_records, odom_records = read_bag_points_and_odom(
        bag_path,
        points_topic=args.points_topic,
        odom_topic=args.odom_topic,
        max_clouds=args.max_clouds
    )

    all_points = []

    for rec in cloud_records:
        pts = rec["points"]

        if args.pose_mode == "odom":
            odom = nearest_odom(rec["t"], odom_records)
            pts = apply_odom_transform(pts, odom)

        pts = transform_xy(
            pts,
            flip_x=args.xy_flip_x,
            flip_y=args.xy_flip_y,
            yaw_deg=args.xy_yaw_deg,
            tx=args.xy_tx,
            ty=args.xy_ty
        )

        all_points.append(pts)

    if not all_points:
        raise RuntimeError("No points loaded from bag.")

    all_points = np.vstack(all_points)
    print(f"[INFO] Total points after alignment: {len(all_points)}")

    summary = {
        "bag": str(bag_path),
        "regions": str(region_path),
        "total_points": int(len(all_points)),
        "settings": {
            "pose_mode": args.pose_mode,
            "points_topic": args.points_topic,
            "odom_topic": args.odom_topic,
            "xy_flip_x": args.xy_flip_x,
            "xy_flip_y": args.xy_flip_y,
            "xy_yaw_deg": args.xy_yaw_deg,
            "xy_tx": args.xy_tx,
            "xy_ty": args.xy_ty,
        },
        "region_counts": []
    }

    labelled_points = []

    for r in regions:
        mask = points_in_region(all_points, r)
        count = int(mask.sum())

        summary["region_counts"].append({
            "name": r["name"],
            "count": count,
            "bounds": {
                "xmin": r["xmin"],
                "xmax": r["xmax"],
                "ymin": r["ymin"],
                "ymax": r["ymax"],
                "zmin": r["zmin"],
                "zmax": r["zmax"],
            }
        })

        if count > 0:
            pts_r = all_points[mask]
            labelled_points.append((r["name"], pts_r))

    with open(out_dir / "region_counts.json", "w") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(out_dir / "aligned_points.npz", points=all_points)

    # Save each region as a separate NPZ
    region_npz_dir = out_dir / "region_npz"
    region_npz_dir.mkdir(exist_ok=True)

    for name, pts_r in labelled_points:
        safe_name = str(name).replace("/", "_").replace(" ", "_")
        np.savez_compressed(region_npz_dir / f"{safe_name}.npz", points=pts_r, label=name)

    make_overlay(all_points, regions, out_dir / "overlay_scan_vs_regions.png")

    print("[DONE] Outputs written to:")
    print(f"  {out_dir}")
    print(f"  {out_dir / 'region_counts.json'}")
    print(f"  {out_dir / 'aligned_points.npz'}")
    print(f"  {out_dir / 'overlay_scan_vs_regions.png'}")


if __name__ == "__main__":
    main()

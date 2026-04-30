#!/usr/bin/env python3
import os
import json
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException

from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs_py import point_cloud2
from scipy.spatial.transform import Rotation as R
from message_filters import Subscriber, ApproximateTimeSynchronizer


def pose_to_T(msg: PoseWithCovarianceStamped) -> np.ndarray:
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    rot = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def transform_pts(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    P = np.hstack([pts.astype(np.float64), ones])
    Q = (T @ P.T).T
    return Q[:, :3]


def load_regions(path: str):
    d = json.load(open(path, "r"))
    keys = [k for k in d.keys() if k.startswith("hole_") or k.startswith("section_")]
    regions = {}
    for k in keys:
        mn = np.array(d[k]["min"], dtype=np.float64)
        mx = np.array(d[k]["max"], dtype=np.float64)
        regions[k] = (mn, mx)
    return regions


def inside_aabb(xyz: np.ndarray, mn: np.ndarray, mx: np.ndarray, use_xy_only: bool) -> np.ndarray:
    """
    Returns a boolean mask of points inside an AABB.
    If use_xy_only=True, ignores Z (top-down 2D capture).
    """
    if use_xy_only:
        return (
            (xyz[:, 0] >= mn[0]) & (xyz[:, 0] <= mx[0]) &
            (xyz[:, 1] >= mn[1]) & (xyz[:, 1] <= mx[1])
        )
    return np.all((xyz >= mn) & (xyz <= mx), axis=1)


class RegionProfiler(Node):
    """
    Counts POINTS (not frames) that fall inside each region across the whole bag.

    Outputs:
      - stats JSON: counts per region
      - trimmed regions JSON: only regions above min_points_total, capped to top_k,
        optionally always keeping section_* boxes.

    New:
      - use_xy_only (default True): treat regions as XY AABBs and ignore Z.
    """

    def __init__(self):
        super().__init__("region_profiler")

        self.declare_parameter("regions_json", "")
        self.declare_parameter("out_stats_json", "")
        self.declare_parameter("out_regions_json", "")
        self.declare_parameter("sync_slop", 0.5)
        self.declare_parameter("sync_queue", 200)

        # Trimming defaults
        self.declare_parameter("min_points_total", 100)
        self.declare_parameter("top_k", 64)
        self.declare_parameter("always_keep_sections", True)

        # NEW: 2D mode
        self.declare_parameter("use_xy_only", True)

        regions_path = self.get_parameter("regions_json").value
        self.out_stats_json = self.get_parameter("out_stats_json").value
        self.out_regions_json = self.get_parameter("out_regions_json").value

        if not regions_path or (not os.path.isfile(regions_path)):
            raise RuntimeError(f"regions_json invalid: {regions_path}")
        if not self.out_stats_json:
            raise RuntimeError("out_stats_json is required")
        if not self.out_regions_json:
            raise RuntimeError("out_regions_json is required")

        self.use_xy_only = bool(self.get_parameter("use_xy_only").value)

        self.regions = load_regions(regions_path)
        self.region_names = sorted(self.regions.keys())
        self.counts = {k: 0 for k in self.region_names}
        self.total_points = 0
        self.total_frames = 0

        slop = float(self.get_parameter("sync_slop").value)
        q = int(self.get_parameter("sync_queue").value)

        self.sub_cloud = Subscriber(self, PointCloud2, "/drone/points")
        self.sub_pose = Subscriber(self, PoseWithCovarianceStamped, "/drone/pose_abs")

        self.sync = ApproximateTimeSynchronizer(
            [self.sub_cloud, self.sub_pose],
            queue_size=q,
            slop=slop,
        )
        self.sync.registerCallback(self.cb)

        mode = "XY-only" if self.use_xy_only else "XYZ"
        self.get_logger().info(f"Region profiler ready ({mode})")

    def cb(self, cloud_msg: PointCloud2, pose_msg: PoseWithCovarianceStamped):
        # Fast numpy build
        pts_iter = point_cloud2.read_points(
            cloud_msg, field_names=("x", "y", "z"), skip_nans=True
        )
        pts = np.fromiter((c for p in pts_iter for c in p), dtype=np.float32)
        if pts.size < 200 * 3:
            return
        xyz = pts.reshape(-1, 3).astype(np.float64)

        T = pose_to_T(pose_msg)
        xyz_cad = transform_pts(xyz, T)

        self.total_frames += 1
        self.total_points += int(xyz_cad.shape[0])

        for name in self.region_names:
            mn, mx = self.regions[name]
            inside = inside_aabb(xyz_cad, mn, mx, self.use_xy_only)
            self.counts[name] += int(np.count_nonzero(inside))

        if self.total_frames % 200 == 0:
            top = sorted(self.counts.items(), key=lambda kv: kv[1], reverse=True)[:8]
            self.get_logger().info(
                f"Frames={self.total_frames} TotalPts={self.total_points} Top={top}"
            )

    def write_outputs(self):
        os.makedirs(os.path.dirname(self.out_stats_json), exist_ok=True)
        os.makedirs(os.path.dirname(self.out_regions_json), exist_ok=True)

        stats = {
            "total_frames": self.total_frames,
            "total_points": self.total_points,
            "use_xy_only": self.use_xy_only,
            "counts": self.counts,
        }
        with open(self.out_stats_json, "w") as f:
            json.dump(stats, f, indent=2)

        min_pts = int(self.get_parameter("min_points_total").value)
        top_k = int(self.get_parameter("top_k").value)
        keep_sections = bool(self.get_parameter("always_keep_sections").value)

        kept = [(k, v) for k, v in self.counts.items() if v >= min_pts]
        kept.sort(key=lambda kv: kv[1], reverse=True)
        kept = kept[:top_k]
        kept_names = set(k for k, _ in kept)

        if keep_sections:
            for k in self.counts.keys():
                if k.startswith("section_"):
                    kept_names.add(k)

        full = json.load(open(self.get_parameter("regions_json").value, "r"))
        trimmed = {k: full[k] for k in full.keys() if k in kept_names}

        with open(self.out_regions_json, "w") as f:
            json.dump(trimmed, f, indent=2)

        self.get_logger().info(f"Wrote stats: {self.out_stats_json}")
        self.get_logger().info(
            f"Wrote trimmed regions ({len(trimmed)}): {self.out_regions_json}"
        )

    def destroy_node(self):
        try:
            self.write_outputs()
        except Exception as e:
            self.get_logger().error(f"Failed writing outputs: {repr(e)}")
        super().destroy_node()


def main():
    rclpy.init()
    node = RegionProfiler()
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
import os
import json
import random
import math
import re
import ast
import copy
import csv
from threading import Lock
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import open3d as o3d

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry

from scipy.spatial.transform import Rotation as R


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


def parse_target_labels_param(value) -> List[str]:
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]
    if not isinstance(value, str):
        return []
    s = value.strip()
    if not s:
        return []
    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, (list, tuple)):
            return [str(x).strip() for x in obj if str(x).strip()]
    except Exception:
        pass
    s = re.sub(r"^\[|\]$", "", s).strip()
    parts = [p.strip().strip("'\"") for p in s.split(",")]
    return [p for p in parts if p]


def read_points_fast(cloud: PointCloud2) -> np.ndarray:
    it = point_cloud2.read_points(cloud, field_names=("x", "y", "z"), skip_nans=True)
    arr = np.fromiter((c for p in it for c in p), dtype=np.float32)
    if arr.size < 600:
        return np.empty((0, 3), dtype=np.float64)
    return arr.reshape(-1, 3).astype(np.float64)


def pose_to_T_from_pose(p, q) -> np.ndarray:
    Rm = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def posemsg_to_T(msg: Any) -> np.ndarray:
    if isinstance(msg, PoseWithCovarianceStamped):
        return pose_to_T_from_pose(msg.pose.pose.position, msg.pose.pose.orientation)
    if isinstance(msg, PoseStamped):
        return pose_to_T_from_pose(msg.pose.position, msg.pose.orientation)
    if isinstance(msg, Odometry):
        return pose_to_T_from_pose(msg.pose.pose.position, msg.pose.pose.orientation)
    if hasattr(msg, "pose") and hasattr(msg.pose, "pose"):
        return pose_to_T_from_pose(msg.pose.pose.position, msg.pose.pose.orientation)
    if hasattr(msg, "pose") and hasattr(msg.pose, "position"):
        return pose_to_T_from_pose(msg.pose.position, msg.pose.orientation)
    raise TypeError(f"Unsupported pose message type: {type(msg)}")


def stamp_to_float(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def transform_pts(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    return (T @ np.hstack([pts, ones]).T).T[:, :3]


def load_T_world_from_odom_from_anchor(path: str) -> np.ndarray:
    with open(path, "r") as f:
        obj = json.load(f)
    T = np.array(obj.get("T_world_from_odom", np.eye(4)), dtype=np.float64)
    if T.shape != (4, 4):
        raise RuntimeError(f"T_world_from_odom in {path} is not 4x4")
    return T


def transform_pcd(pcd: o3d.geometry.PointCloud, T: np.ndarray) -> o3d.geometry.PointCloud:
    q = copy.deepcopy(pcd)
    q.transform(T)
    return q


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


def mirror_scan_x_about_center(pts: np.ndarray, x_center: float) -> np.ndarray:
    out = pts.copy()
    if out.shape[0] == 0:
        return out
    out[:, 0] = 2.0 * float(x_center) - out[:, 0]
    return out


def load_regions_geom(path: str) -> Dict[str, dict]:
    with open(path, "r") as f:
        d = json.load(f)

    regs = d["regions"] if isinstance(d, dict) and "regions" in d else d
    regions: Dict[str, dict] = {}

    for reg in regs:
        name = str(reg.get("name", reg.get("label", ""))).strip()
        if not name:
            continue

        t = str(reg.get("type", "")).lower()
        region_dict = {"type": t}

        if "corners_xyz" in reg:
            corners = np.array(reg["corners_xyz"], dtype=np.float64)
            region_dict["corners_xyz"] = corners
            corner_vec = o3d.utility.Vector3dVector(corners)
            region_dict["obb"] = o3d.geometry.OrientedBoundingBox.create_from_points(corner_vec)

        if t in ("rect_hole", "box", "rect", "rectangle", "circle"):
            x0 = float(reg.get("x_min", 0))
            x1 = float(reg.get("x_max", 0))
            xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
            region_dict["xmin"] = xmin
            region_dict["xmax"] = xmax
            region_dict["y_min"] = float(reg.get("y_min", -1e9))
            region_dict["y_max"] = float(reg.get("y_max", 1e9))
            region_dict["z_min"] = float(reg.get("z_min", -1e9))
            region_dict["z_max"] = float(reg.get("z_max", 1e9))

        regions[name] = region_dict

    return regions


def inside_rect_hole_xy(
    points_xyz: np.ndarray,
    xmin: float,
    xmax: float,
    y_min: float,
    y_max: float,
    z_min: float = -1e9,
    z_max: float = 1e9,
) -> np.ndarray:
    return (
        (points_xyz[:, 0] >= xmin) & (points_xyz[:, 0] <= xmax) &
        (points_xyz[:, 1] >= y_min) & (points_xyz[:, 1] <= y_max) &
        (points_xyz[:, 2] >= z_min) & (points_xyz[:, 2] <= z_max)
    )


def inside_box_xy(
    points_xyz: np.ndarray,
    xmin: float,
    xmax: float,
    y_min: float,
    y_max: float,
    z_min: float = -1e9,
    z_max: float = 1e9,
) -> np.ndarray:
    return (
        (points_xyz[:, 0] >= xmin) & (points_xyz[:, 0] <= xmax) &
        (points_xyz[:, 1] >= y_min) & (points_xyz[:, 1] <= y_max) &
        (points_xyz[:, 2] >= z_min) & (points_xyz[:, 2] <= z_max)
    )


def compute_bag_band_xy_from_targets(
    regions: Dict[str, dict],
    targets: List[str],
    margin_x: float,
    margin_y: float,
) -> Optional[Tuple[float, float, float, float]]:
    xs, ys = [], []
    for name in targets:
        reg = regions.get(name)
        if reg is None or "xmin" not in reg:
            continue
        xs.append((float(reg["xmin"]) - margin_x, float(reg["xmax"]) + margin_x))
        ys.append((float(reg["y_min"]) - margin_y, float(reg["y_max"]) + margin_y))
    if not xs or not ys:
        return None
    return (
        min(a for a, _ in xs),
        max(b for _, b in xs),
        min(a for a, _ in ys),
        max(b for _, b in ys),
    )


def compute_layout_x_center(regions: Dict[str, dict]) -> Optional[float]:
    xs = []
    for reg in regions.values():
        if "xmin" in reg and "xmax" in reg:
            xs.extend([float(reg["xmin"]), float(reg["xmax"])])
    if not xs:
        return None
    return 0.5 * (min(xs) + max(xs))


def crop_pcd_by_mask(pcd: o3d.geometry.PointCloud, mask: np.ndarray) -> o3d.geometry.PointCloud:
    idx = np.flatnonzero(mask).astype(np.int64)
    if idx.size == 0:
        return o3d.geometry.PointCloud()
    return pcd.select_by_index(idx.tolist())


class DatasetGenerator(Node):
    def __init__(self):
        super().__init__("dataset_generator")

        defaults = [
            ("regions_json", ""),
            ("dataset_root", ""),
            ("cloud_in", "/drone/points"),
            ("pose_in", "/drone/pose_abs"),
            ("pose_mode", "pose_with_cov"),
            ("voxel", 0.01),

            ("cad_z_offset", 0.0),
            ("xy_yaw_deg", 0.0),
            ("xy_tx", 0.0),
            ("xy_ty", 0.0),
            ("xy_flip_x", False),
            ("xy_flip_y", False),
            ("mirror_scan_x", False),

            ("per_label_min_pts", 1),
            ("hole_fallback_min_pts", 1),
            ("min_save_per_target", 200),
            ("save_background", False),
            ("background_keep_prob", 0.10),
            ("save_coverage_full", False),
            ("coverage_full_every_n", 1),
            ("coverage_subsample", 0.02),
            ("filter_by_bag_band_xy", False),
            ("bag_band_margin_x", 1.5),
            ("bag_band_margin_y", 1.0),
            ("hole_inflate", 0.10),
            ("save_cropped_regions", True),
            ("max_pose_age_sec", 1.0),
            ("debug_every_n_callbacks", 1),
            ("z_margin", 5.0),

            ("cad_pcd", ""),
            ("cad_verify_enabled", False),
            ("cad_verify_every_n", 5),
            ("cad_verify_dist_thr", 0.12),
            ("cad_verify_min_ratio", 0.10),
            ("cad_verify_require_for_save", False),

            ("frame_anchor_json", ""),
            ("verify_in_gazebo_world", False),
        ]

        for name, default in defaults:
            self.declare_parameter(name, default)

        self.declare_parameter("target_labels", [""])
        self.declare_parameter("target_labels_str", "")
        self.declare_parameter("bag_name", "")

        regions_path = str(self.get_parameter("regions_json").value)
        out_dir = str(self.get_parameter("dataset_root").value)

        if not os.path.isfile(regions_path):
            raise RuntimeError(f"Missing regions file: {regions_path}")
        if not out_dir:
            raise RuntimeError("dataset_root parameter is empty")
        os.makedirs(out_dir, exist_ok=True)

        self.out_dir = out_dir
        self.regions = load_regions_geom(regions_path)
        self.get_logger().info(f"Loaded {len(self.regions)} regions from {regions_path}")

        self.verify_in_gazebo_world = bool(self.get_parameter("verify_in_gazebo_world").value)
        self.T_world_from_odom = np.eye(4, dtype=np.float64)

        frame_anchor_json = str(self.get_parameter("frame_anchor_json").value).strip()
        if self.verify_in_gazebo_world:
            if not frame_anchor_json:
                raise RuntimeError("verify_in_gazebo_world=True but frame_anchor_json is empty")
            if not os.path.isfile(frame_anchor_json):
                raise RuntimeError(f"Missing frame_anchor_json: {frame_anchor_json}")

            self.T_world_from_odom = load_T_world_from_odom_from_anchor(frame_anchor_json)
            self.get_logger().info(
                f"Loaded frame anchor {frame_anchor_json}; "
                f"T_world_from_odom translation=({self.T_world_from_odom[0,3]:.4f}, "
                f"{self.T_world_from_odom[1,3]:.4f}, {self.T_world_from_odom[2,3]:.4f})"
            )

        self.cad_verify_enabled = bool(self.get_parameter("cad_verify_enabled").value)
        self.cad_verify_every_n = max(1, int(self.get_parameter("cad_verify_every_n").value))
        self.cad_verify_dist_thr = float(self.get_parameter("cad_verify_dist_thr").value)
        self.cad_verify_min_ratio = float(self.get_parameter("cad_verify_min_ratio").value)
        self.cad_verify_require_for_save = bool(self.get_parameter("cad_verify_require_for_save").value)

        self.cad_pcd: Optional[o3d.geometry.PointCloud] = None
        self.cad_verify_csv_path = os.path.join(out_dir, "cad_verify_live.csv")
        self.cad_verify_pass = 0
        self.cad_verify_fail = 0
        self.skip_cad_verify_fail = 0

        if self.cad_verify_enabled:
            cad_path = str(self.get_parameter("cad_pcd").value).strip()
            if not cad_path:
                raise RuntimeError("cad_verify_enabled=True but cad_pcd is empty")
            if not os.path.isfile(cad_path):
                raise RuntimeError(f"Missing CAD PCD for verification: {cad_path}")

            cad = o3d.io.read_point_cloud(cad_path)
            if len(cad.points) == 0:
                raise RuntimeError(f"CAD PCD is empty: {cad_path}")

            cad = cad.voxel_down_sample(max(0.02, float(self.get_parameter("voxel").value)))

            if self.verify_in_gazebo_world:
                cad = transform_pcd(cad, self.T_world_from_odom)

            self.cad_pcd = cad

            self.get_logger().info(
                f"Loaded CAD verifier: {cad_path} "
                f"(points={len(self.cad_pcd.points)}, world_verify={self.verify_in_gazebo_world}, "
                f"dist_thr={self.cad_verify_dist_thr}, min_ratio={self.cad_verify_min_ratio})"
            )

            with open(self.cad_verify_csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "cb_count",
                    "cloud_sec",
                    "cloud_nanosec",
                    "num_scan_points",
                    "mean_dist",
                    "median_dist",
                    "p90_dist",
                    "ratio_within_thr",
                    "passed",
                    "verify_in_gazebo_world",
                ])

        bag = str(self.get_parameter("bag_name").value).strip()
        targets = targets_for_bag(bag)

        override = parse_target_labels_param(self.get_parameter("target_labels").value)
        if not override:
            override = parse_target_labels_param(self.get_parameter("target_labels_str").value)

        if override:
            targets = override
            self.get_logger().warn(f"Using override targets instead of bag mapping: {targets}")

        if not targets:
            raise RuntimeError(f"No targets resolved for bag '{bag}'")

        self.targets: List[str] = [t for t in targets if t != "background"]
        missing = [t for t in self.targets if t not in self.regions]
        if missing:
            raise RuntimeError(f"Missing target labels in regions_json '{regions_path}': {missing}")

        for t in self.targets:
            os.makedirs(os.path.join(out_dir, t), exist_ok=True)

        self.save_background = bool(self.get_parameter("save_background").value)
        self.save_coverage_full = bool(self.get_parameter("save_coverage_full").value)
        self.save_cropped = bool(self.get_parameter("save_cropped_regions").value)
        self.mirror_scan_x = bool(self.get_parameter("mirror_scan_x").value)

        if self.save_background:
            os.makedirs(os.path.join(out_dir, "background"), exist_ok=True)
        if self.save_coverage_full:
            os.makedirs(os.path.join(out_dir, "coverage_full"), exist_ok=True)

        self.target_holes = [t for t in self.targets if self.regions[t]["type"] in ("rect_hole", "circle")]

        self.bag_band_xy: Optional[Tuple[float, float, float, float]] = None
        if bool(self.get_parameter("filter_by_bag_band_xy").value):
            mx = float(self.get_parameter("bag_band_margin_x").value)
            my = float(self.get_parameter("bag_band_margin_y").value)
            self.bag_band_xy = compute_bag_band_xy_from_targets(self.regions, self.targets, mx, my)

        self.layout_x_center = compute_layout_x_center(self.regions)
        self.voxel = float(self.get_parameter("voxel").value)
        self.min_save_per_target = int(self.get_parameter("min_save_per_target").value)
        self.per_label_min_pts = int(self.get_parameter("per_label_min_pts").value)
        self.hole_fallback_min_pts = int(self.get_parameter("hole_fallback_min_pts").value)
        self.hole_inflate = float(self.get_parameter("hole_inflate").value)
        self.coverage_full_every_n = int(self.get_parameter("coverage_full_every_n").value)
        self.coverage_subsample = float(self.get_parameter("coverage_subsample").value)
        self.background_keep_prob = float(self.get_parameter("background_keep_prob").value)
        self.max_pose_age_sec = float(self.get_parameter("max_pose_age_sec").value)
        self.debug_every_n_callbacks = max(1, int(self.get_parameter("debug_every_n_callbacks").value))
        self.z_margin = float(self.get_parameter("z_margin").value)

        self.cad_z_offset = float(self.get_parameter("cad_z_offset").value)
        self.xy_yaw_deg = float(self.get_parameter("xy_yaw_deg").value)
        self.xy_tx = float(self.get_parameter("xy_tx").value)
        self.xy_ty = float(self.get_parameter("xy_ty").value)
        self.xy_flip_x = bool(self.get_parameter("xy_flip_x").value)
        self.xy_flip_y = bool(self.get_parameter("xy_flip_y").value)

        self.saved_total = 0
        self.saved_per_label = {lbl: 0 for lbl in self.targets}
        if self.save_background:
            self.saved_per_label["background"] = 0
        if self.save_coverage_full:
            self.saved_per_label["coverage_full"] = 0

        self.cloud_count = 0
        self.pose_count = 0
        self.cb_count = 0

        self.skip_no_pose = 0
        self.skip_pose_too_old = 0
        self.skip_too_few_input = 0
        self.skip_too_few_after_voxel = 0
        self.skip_too_few_after_bag_crop = 0

        self.pose_age_sum = 0.0
        self.pose_age_max = 0.0

        cloud_topic = str(self.get_parameter("cloud_in").value)
        pose_topic = str(self.get_parameter("pose_in").value)
        pose_mode = str(self.get_parameter("pose_mode").value).strip().lower()

        if pose_mode in ("odom", "odometry"):
            PoseMsg = Odometry
        elif pose_mode in ("pose", "posestamped"):
            PoseMsg = PoseStamped
        else:
            PoseMsg = PoseWithCovarianceStamped

        self.pose_lock = Lock()
        self.latest_pose_msg: Optional[Any] = None
        self.latest_pose_stamp = None

        cloud_qos = qos_profile_sensor_data
        pose_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
        )

        self.pose_sub = self.create_subscription(PoseMsg, pose_topic, self.pose_cb, pose_qos)
        self.cloud_sub = self.create_subscription(PointCloud2, cloud_topic, self.cloud_cb, cloud_qos)
        self.create_timer(2.0, self._hb)

    def _hb(self):
        mean_pose_age = (self.pose_age_sum / self.cb_count) if self.cb_count > 0 else 0.0
        self.get_logger().info(
            f"Heartbeat: cb_count={self.cb_count}, saved_total={self.saved_total}, "
            f"pose_age_mean={mean_pose_age:.4f}, cad_verify_pass={self.cad_verify_pass}, "
            f"cad_verify_fail={self.cad_verify_fail}"
        )

    def quota_met(self, label: str) -> bool:
        return self.saved_per_label.get(label, 0) >= self.min_save_per_target

    def _save_pcd(self, folder: str, stamp, pcd: o3d.geometry.PointCloud):
        out_dir = os.path.join(self.out_dir, folder)
        out_path = os.path.join(out_dir, f"{stamp.sec}_{stamp.nanosec}_{self.saved_total}.pcd")
        if o3d.io.write_point_cloud(out_path, pcd, compressed=True):
            self.saved_total += 1
            self.saved_per_label[folder] = self.saved_per_label.get(folder, 0) + 1

    def _compute_cad_verify_metrics(self, pcd_scan: o3d.geometry.PointCloud) -> Optional[Dict[str, float]]:
        if self.cad_pcd is None or len(pcd_scan.points) == 0:
            return None

        dists = np.asarray(pcd_scan.compute_point_cloud_distance(self.cad_pcd), dtype=np.float64)
        if dists.size == 0:
            return None

        ratio = float(np.mean(dists <= self.cad_verify_dist_thr))
        mean_d = float(np.mean(dists))
        med_d = float(np.median(dists))
        p90_d = float(np.percentile(dists, 90.0))
        passed = ratio >= self.cad_verify_min_ratio

        return {
            "num_scan_points": int(dists.size),
            "mean_dist": mean_d,
            "median_dist": med_d,
            "p90_dist": p90_d,
            "ratio_within_thr": ratio,
            "passed": passed,
        }

    def _append_cad_verify_csv(self, stamp, metrics: Dict[str, float]):
        with open(self.cad_verify_csv_path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                self.cb_count,
                int(stamp.sec),
                int(stamp.nanosec),
                int(metrics["num_scan_points"]),
                float(metrics["mean_dist"]),
                float(metrics["median_dist"]),
                float(metrics["p90_dist"]),
                float(metrics["ratio_within_thr"]),
                int(bool(metrics["passed"])),
                int(bool(self.verify_in_gazebo_world)),
            ])

    def pose_cb(self, msg: Any):
        with self.pose_lock:
            self.latest_pose_msg = copy.deepcopy(msg)
            self.latest_pose_stamp = msg.header.stamp
            self.pose_count += 1

    def cloud_cb(self, cloud: PointCloud2):
        self.cloud_count += 1
        self.cb_count += 1

        with self.pose_lock:
            pose_msg = copy.deepcopy(self.latest_pose_msg)
            pose_stamp = self.latest_pose_stamp

        if pose_msg is None or pose_stamp is None:
            self.skip_no_pose += 1
            return

        cloud_t = stamp_to_float(cloud.header.stamp)
        pose_t = stamp_to_float(pose_stamp)
        pose_age = abs(cloud_t - pose_t)
        self.pose_age_sum += pose_age
        self.pose_age_max = max(self.pose_age_max, pose_age)

        if self.max_pose_age_sec >= 0.0 and pose_age > self.max_pose_age_sec:
            self.skip_pose_too_old += 1
            return

        xyz_in = read_points_fast(cloud)
        if xyz_in.shape[0] < 200:
            self.skip_too_few_input += 1
            return

        T = posemsg_to_T(pose_msg)
        pts = transform_pts(xyz_in, T)

        if abs(self.cad_z_offset) > 1e-9:
            pts[:, 2] += self.cad_z_offset

        pts = apply_xy_frame_fix(
            pts,
            self.xy_yaw_deg,
            self.xy_tx,
            self.xy_ty,
            self.xy_flip_x,
            self.xy_flip_y,
        )

        if self.mirror_scan_x and self.layout_x_center is not None:
            pts = mirror_scan_x_about_center(pts, self.layout_x_center)

        pcd_full = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        if self.voxel > 0:
            pcd_full = pcd_full.voxel_down_sample(self.voxel)

        xyz = np.asarray(pcd_full.points)
        if xyz.shape[0] < 50:
            self.skip_too_few_after_voxel += 1
            return

        stamp = cloud.header.stamp

        if self.save_coverage_full and (self.cb_count % max(1, self.coverage_full_every_n) == 0):
            cov = pcd_full.voxel_down_sample(self.coverage_subsample) if self.coverage_subsample > 0 else pcd_full
            self._save_pcd("coverage_full", stamp, cov)

        if self.bag_band_xy is not None:
            x_min, x_max, y_min, y_max = self.bag_band_xy
            keep = (
                (xyz[:, 0] >= x_min) & (xyz[:, 0] <= x_max) &
                (xyz[:, 1] >= y_min) & (xyz[:, 1] <= y_max)
            )
            xyz = xyz[keep]
            if xyz.shape[0] < 50:
                self.skip_too_few_after_bag_crop += 1
                return
            pcd_full = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))

        if self.cad_verify_enabled:
            should_check = self.cad_verify_require_for_save or (self.cb_count % self.cad_verify_every_n == 0)
            if should_check:
                pcd_verify = pcd_full
                if self.verify_in_gazebo_world:
                    pcd_verify = transform_pcd(pcd_full, self.T_world_from_odom)

                cad_metrics = self._compute_cad_verify_metrics(pcd_verify)
                if cad_metrics is not None:
                    self._append_cad_verify_csv(stamp, cad_metrics)

                    if cad_metrics["passed"]:
                        self.cad_verify_pass += 1
                    else:
                        self.cad_verify_fail += 1

                    if self.cb_count % self.debug_every_n_callbacks == 0:
                        self.get_logger().info(
                            f"CAD verify(world={self.verify_in_gazebo_world}): "
                            f"pass={cad_metrics['passed']} "
                            f"ratio={cad_metrics['ratio_within_thr']:.3f} "
                            f"mean={cad_metrics['mean_dist']:.3f} "
                            f"med={cad_metrics['median_dist']:.3f} "
                            f"p90={cad_metrics['p90_dist']:.3f} "
                            f"pts={cad_metrics['num_scan_points']}"
                        )

                    if self.cad_verify_require_for_save and not cad_metrics["passed"]:
                        self.skip_cad_verify_fail += 1
                        return

        xyz = np.asarray(pcd_full.points)
        z_med = float(np.median(xyz[:, 2])) if xyz.shape[0] > 0 else 0.0

        counts: Dict[str, int] = {}
        masks: Dict[str, np.ndarray] = {}
        pts_vec = o3d.utility.Vector3dVector(xyz)

        for name in self.targets:
            reg = self.regions.get(name)
            if reg is None:
                counts[name] = 0
                masks[name] = np.zeros((xyz.shape[0],), dtype=bool)
                continue

            if "obb" in reg:
                obb = reg["obb"]
                if reg["type"] == "rect_hole" and self.hole_inflate > 0:
                    obb_inflated = o3d.geometry.OrientedBoundingBox(
                        obb.center,
                        obb.R,
                        obb.extent + np.array(
                            [self.hole_inflate, self.hole_inflate, self.hole_inflate],
                            dtype=np.float64,
                        ),
                    )
                    indices = obb_inflated.get_point_indices_within_bounding_box(pts_vec)
                else:
                    indices = obb.get_point_indices_within_bounding_box(pts_vec)

                mask = np.zeros(len(xyz), dtype=bool)
                mask[indices] = True
            else:
                if reg["type"] == "rect_hole":
                    mask = inside_rect_hole_xy(
                        xyz,
                        float(reg["xmin"]) - self.hole_inflate,
                        float(reg["xmax"]) + self.hole_inflate,
                        float(reg["y_min"]),
                        float(reg["y_max"]),
                        z_med - self.z_margin,
                        z_med + self.z_margin,
                    )
                else:
                    mask = inside_box_xy(
                        xyz,
                        float(reg["xmin"]),
                        float(reg["xmax"]),
                        float(reg["y_min"]),
                        float(reg["y_max"]),
                        z_med - self.z_margin,
                        z_med + self.z_margin,
                    )

            masks[name] = mask
            counts[name] = int(np.count_nonzero(mask))

        chosen: List[str] = [
            name for name in self.targets
            if (not self.quota_met(name)) and counts.get(name, 0) >= self.per_label_min_pts
        ]

        if not chosen and self.target_holes:
            best_h, best_c = max(
                ((h, counts.get(h, 0)) for h in self.target_holes),
                key=lambda x: x[1],
                default=(None, 0),
            )
            if best_h is not None and (not self.quota_met(best_h)) and best_c >= self.hole_fallback_min_pts:
                chosen = [best_h]

        for label in chosen:
            if self.save_cropped:
                pcd_crop = crop_pcd_by_mask(pcd_full, masks[label])
                if len(pcd_crop.points) >= max(1, self.per_label_min_pts):
                    self._save_pcd(label, stamp, pcd_crop)
            else:
                self._save_pcd(label, stamp, pcd_full)

        if self.save_background and random.random() <= self.background_keep_prob:
            self._save_pcd("background", stamp, pcd_full)

    def destroy_node(self):
        self.get_logger().info(
            f"FINAL: cb_count={self.cb_count}, saved_total={self.saved_total}, "
            f"saved_per_label={self.saved_per_label}, "
            f"cad_verify_pass={self.cad_verify_pass}, cad_verify_fail={self.cad_verify_fail}, "
            f"skip_cad_verify_fail={self.skip_cad_verify_fail}, "
            f"verify_in_gazebo_world={self.verify_in_gazebo_world}"
        )
        super().destroy_node()


def main():
    rclpy.init()
    node = DatasetGenerator()
    try:
        rclpy.spin(node)
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()

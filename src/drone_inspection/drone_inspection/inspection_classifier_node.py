#!/home/saras/slam_ws/clean_plot_env/bin/python3
import json
import os
import sys
import math
import copy
import textwrap
from threading import Lock, Thread
from typing import Optional, Dict, Any, Tuple, List

import cv2
import numpy as np
import open3d as o3d
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy

from std_msgs.msg import String
from sensor_msgs.msg import PointCloud2, Image
from sensor_msgs_py import point_cloud2
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge

import torch
import torch.nn.functional as F

from scipy.spatial.transform import Rotation as R

sys.path.append("/home/saras/slam_ws/tools")
from train_point_transformer_classifier import PointTransformerClassifier


HOLE_EXPECTED_DIAMETER_M = {
    "Hole_1": 1.6, "Hole_5": 1.6, "Hole_9": 1.6, "Hole_13": 1.6, "Hole_17": 1.6,
    "Hole_2": 1.7, "Hole_6": 1.7, "Hole_10": 1.7, "Hole_14": 1.7, "Hole_18": 1.7,
    "Hole_3": 1.8, "Hole_7": 1.8, "Hole_11": 1.8, "Hole_15": 1.8, "Hole_19": 1.8,
    "Hole_4": 1.9, "Hole_8": 1.9, "Hole_12": 1.9, "Hole_16": 1.9, "Hole_20": 1.9,
}


class NeedRetryError(RuntimeError):
    pass


def read_points_fast(cloud: PointCloud2) -> np.ndarray:
    it = point_cloud2.read_points(cloud, field_names=("x", "y", "z"), skip_nans=True)
    arr = np.fromiter((c for p in it for c in p), dtype=np.float32)
    if arr.size < 3:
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


def extract_position_xyz(msg: Any) -> np.ndarray:
    if isinstance(msg, PoseWithCovarianceStamped):
        p = msg.pose.pose.position
    elif isinstance(msg, PoseStamped):
        p = msg.pose.position
    elif isinstance(msg, Odometry):
        p = msg.pose.pose.position
    elif hasattr(msg, "pose") and hasattr(msg.pose, "pose"):
        p = msg.pose.pose.position
    elif hasattr(msg, "pose") and hasattr(msg.pose, "position"):
        p = msg.pose.position
    else:
        raise TypeError(f"Unsupported pose message type: {type(msg)}")
    return np.array([p.x, p.y, p.z], dtype=np.float64)


def stamp_to_float(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def transform_pts(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    if pts.shape[0] == 0:
        return pts.copy()
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    return (T @ np.hstack([pts, ones]).T).T[:, :3]


def apply_xy_frame_fix(
    pts: np.ndarray,
    yaw_deg: float,
    tx: float,
    ty: float,
    flip_x: bool,
    flip_y: bool,
) -> np.ndarray:
    out = pts.copy()
    if out.shape[0] == 0:
        return out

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


def crop_pcd_by_mask(pcd: o3d.geometry.PointCloud, mask: np.ndarray) -> o3d.geometry.PointCloud:
    idx = np.flatnonzero(mask).astype(np.int64)
    if idx.size == 0:
        return o3d.geometry.PointCloud()
    return pcd.select_by_index(idx.tolist())


def compute_layout_x_center(regions: Dict[str, dict]) -> Optional[float]:
    xs = []
    for reg in regions.values():
        if "xmin" in reg and "xmax" in reg:
            xs.extend([float(reg["xmin"]), float(reg["xmax"])])
        elif "obb" in reg:
            obb = reg["obb"]
            corners = np.asarray(obb.get_box_points())
            xs.extend(corners[:, 0].tolist())
    if not xs:
        return None
    return 0.5 * (min(xs) + max(xs))


def load_regions_geom(path: str) -> Dict[str, dict]:
    with open(path, "r") as f:
        d = json.load(f)

    regs = d["regions"] if isinstance(d, dict) and "regions" in d else d
    regions: Dict[str, dict] = {}

    for reg in regs:
        if not isinstance(reg, dict):
            continue

        name = str(reg.get("name", reg.get("label", ""))).strip()
        if not name:
            continue

        t = str(reg.get("type", "")).lower()
        region_dict: Dict[str, Any] = {"type": t}

        if "corners_xyz" in reg:
            corners = np.array(reg["corners_xyz"], dtype=np.float64)
            if corners.ndim == 2 and corners.shape[1] == 3 and corners.shape[0] >= 4:
                region_dict["corners_xyz"] = corners
                corner_vec = o3d.utility.Vector3dVector(corners)
                region_dict["obb"] = o3d.geometry.OrientedBoundingBox.create_from_points(corner_vec)

                mins = corners.min(axis=0)
                maxs = corners.max(axis=0)
                region_dict["xmin"] = float(mins[0])
                region_dict["xmax"] = float(maxs[0])
                region_dict["y_min"] = float(mins[1])
                region_dict["y_max"] = float(maxs[1])
                region_dict["z_min"] = float(mins[2])
                region_dict["z_max"] = float(maxs[2])

        if t in ("rect_hole", "box", "rect", "rectangle", "circle") and "xmin" not in region_dict:
            if "x_min" in reg and "x_max" in reg:
                x0 = float(reg.get("x_min", 0))
                x1 = float(reg.get("x_max", 0))
                xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
                region_dict["xmin"] = xmin
                region_dict["xmax"] = xmax
                region_dict["y_min"] = float(reg.get("y_min", -1e9))
                region_dict["y_max"] = float(reg.get("y_max", 1e9))
                region_dict["z_min"] = float(reg.get("z_min", -1e9))
                region_dict["z_max"] = float(reg.get("z_max", 1e9))
            elif "min" in reg and "max" in reg:
                mn = np.array(reg["min"], dtype=np.float64)
                mx = np.array(reg["max"], dtype=np.float64)
                region_dict["xmin"] = float(min(mn[0], mx[0]))
                region_dict["xmax"] = float(max(mn[0], mx[0]))
                region_dict["y_min"] = float(min(mn[1], mx[1]))
                region_dict["y_max"] = float(max(mn[1], mx[1]))
                region_dict["z_min"] = float(min(mn[2], mx[2]))
                region_dict["z_max"] = float(max(mn[2], mx[2]))

        regions[name] = region_dict

    return regions


def prepare_coverage_for_shap_import():
    try:
        import coverage  # noqa: F401
    except Exception:
        return

    try:
        import coverage

        cov_types = getattr(coverage, "types", None)
        if cov_types is None:
            class _CoverageTypes:
                pass
            coverage.types = _CoverageTypes()
            cov_types = coverage.types

        if not hasattr(cov_types, "Tracer"):
            tracer_alias = getattr(cov_types, "TTracer", None)
            if tracer_alias is not None:
                setattr(cov_types, "Tracer", tracer_alias)
            else:
                class _DummyTracer:
                    pass
                setattr(cov_types, "Tracer", _DummyTracer)
    except Exception:
        pass


def import_shap_safe():
    prepare_coverage_for_shap_import()
    import shap
    return shap


class WrappedSingleClassModel(torch.nn.Module):
    def __init__(self, base_model, class_idx: int, num_points: int):
        super().__init__()
        self.base_model = base_model
        self.class_idx = int(class_idx)
        self.num_points = int(num_points)
        self.flat_pts_dim = self.num_points * 3

    def forward(self, x_flat):
        pts = x_flat[:, :self.flat_pts_dim].reshape(-1, self.num_points, 3)
        centroid = x_flat[:, self.flat_pts_dim:self.flat_pts_dim + 3]
        scale = x_flat[:, self.flat_pts_dim + 3:self.flat_pts_dim + 4]
        logits = self.base_model(pts, centroid, scale)
        return logits[:, self.class_idx:self.class_idx + 1]


class InspectionClassifierNode(Node):
    def __init__(self):
        super().__init__("inspection_classifier_node")

        self.declare_parameter("mission_status_topic", "/mission/status")
        self.declare_parameter("points_topic", "/drone/points")
        self.declare_parameter("result_topic", "/inspection/prediction")
        self.declare_parameter("xai_image_topic", "/inspection/xai_image")
        self.declare_parameter("target_pose_topic", "/mission/target_pose")
        self.declare_parameter("trigger_state", "HOVERING_AT_WAYPOINT")
        self.declare_parameter("min_repeat_sec", 3.0)
        self.declare_parameter("inference_check_period_sec", 0.1)

        self.declare_parameter("model_path", "/home/saras/slam_ws/runs/pt_balanced_sampler/best.pt")
        self.declare_parameter("num_points", 1024)
        self.declare_parameter("device", "cpu")

        self.declare_parameter("save_debug_clouds", True)
        self.declare_parameter("debug_cloud_dir", "/home/saras/slam_ws/logs/live_inference_clouds")

        self.declare_parameter(
            "regions_json",
            "/home/saras/slam_ws/tools/Wing_380_Final2_gazebo_world_v1.json",
        )

        self.declare_parameter("pose_in", "/drone/odom")
        self.declare_parameter("pose_mode", "odom")
        self.declare_parameter("max_pose_age_sec", 1.0)
        self.declare_parameter("max_target_age_sec", 2.0)

        self.declare_parameter("voxel", 0.01)
        self.declare_parameter("cad_z_offset", 0.0)
        self.declare_parameter("xy_yaw_deg", 0.0)
        self.declare_parameter("xy_tx", 0.0)
        self.declare_parameter("xy_ty", 0.0)
        self.declare_parameter("xy_flip_x", False)
        self.declare_parameter("xy_flip_y", False)
        self.declare_parameter("mirror_scan_x", False)

        self.declare_parameter("hole_inflate", 0.10)
        self.declare_parameter("z_margin", 5.0)

        self.declare_parameter("section_min_crop_points", 50)
        self.declare_parameter("hole_min_crop_points", 120)
        self.declare_parameter("allow_full_cloud_fallback_for_sections", True)
        self.declare_parameter("allow_full_cloud_fallback_for_holes", False)

        self.declare_parameter("section_pose_gate_m", 0.20)
        self.declare_parameter("hole_pose_gate_m", 0.15)
        self.declare_parameter("section_settle_time_sec", 0.25)
        self.declare_parameter("hole_settle_time_sec", 0.75)

        self.declare_parameter("use_largest_cluster_filter", False)
        self.declare_parameter("cluster_eps", 0.08)
        self.declare_parameter("cluster_min_points", 20)

        self.declare_parameter("centroid_divisor", 20.0)
        self.declare_parameter("scale_use_log1p", True)

        self.declare_parameter("restrict_to_expected_family", True)
        self.declare_parameter("hole_family_confidence_threshold", 0.60)

        self.declare_parameter("enable_hole_width_guard", True)
        self.declare_parameter("hole_width_guard_margin", 0.15)
        self.declare_parameter("hole_width_source", "clustered")

        self.declare_parameter("enable_hole_y_guard", True)
        self.declare_parameter("hole_y_guard_margin", 0.45)
        self.declare_parameter("hole_y_source", "clustered")

        self.declare_parameter("enable_xai", False)
        self.declare_parameter("xai_mode", "always")
        self.declare_parameter("xai_output_dir", "/home/saras/slam_ws/logs/live_xai")
        self.declare_parameter("xai_nsamples", 64)

        self.declare_parameter("allow_repeat_inference_same_waypoint", True)
        self.declare_parameter("repeat_inference_period_sec", 0.80)
        self.declare_parameter("shap_overlap_topk", 64)
        self.declare_parameter("min_accept_confidence", 0.90)
        self.declare_parameter("collection_mode", False)
        self.declare_parameter("max_saved_samples_per_waypoint", 6)

        self.allow_repeat_inference_same_waypoint = bool(
            self.get_parameter("allow_repeat_inference_same_waypoint").value
        )
        self.repeat_inference_period_sec = float(
            self.get_parameter("repeat_inference_period_sec").value
        )
        self.shap_overlap_topk = int(self.get_parameter("shap_overlap_topk").value)
        self.min_accept_confidence = float(
            self.get_parameter("min_accept_confidence").value
        )
        self.collection_mode = bool(self.get_parameter("collection_mode").value)
        self.max_saved_samples_per_waypoint = int(
            self.get_parameter("max_saved_samples_per_waypoint").value
        )

        self.mission_status_topic = self.get_parameter("mission_status_topic").value
        self.points_topic = self.get_parameter("points_topic").value
        self.result_topic = self.get_parameter("result_topic").value
        self.xai_image_topic = self.get_parameter("xai_image_topic").value
        self.target_pose_topic = self.get_parameter("target_pose_topic").value
        self.trigger_state = self.get_parameter("trigger_state").value
        self.min_repeat_sec = float(self.get_parameter("min_repeat_sec").value)
        self.inference_check_period_sec = float(
            self.get_parameter("inference_check_period_sec").value
        )

        self.model_path = self.get_parameter("model_path").value
        self.num_points = int(self.get_parameter("num_points").value)
        self.device = self.get_parameter("device").value

        self.save_debug_clouds = bool(self.get_parameter("save_debug_clouds").value)
        self.debug_cloud_dir = self.get_parameter("debug_cloud_dir").value
        os.makedirs(self.debug_cloud_dir, exist_ok=True)

        self.regions_json = self.get_parameter("regions_json").value
        self.pose_topic = self.get_parameter("pose_in").value
        self.pose_mode = str(self.get_parameter("pose_mode").value).strip().lower()
        self.max_pose_age_sec = float(self.get_parameter("max_pose_age_sec").value)
        self.max_target_age_sec = float(self.get_parameter("max_target_age_sec").value)

        self.voxel = float(self.get_parameter("voxel").value)
        self.cad_z_offset = float(self.get_parameter("cad_z_offset").value)
        self.xy_yaw_deg = float(self.get_parameter("xy_yaw_deg").value)
        self.xy_tx = float(self.get_parameter("xy_tx").value)
        self.xy_ty = float(self.get_parameter("xy_ty").value)
        self.xy_flip_x = bool(self.get_parameter("xy_flip_x").value)
        self.xy_flip_y = bool(self.get_parameter("xy_flip_y").value)
        self.mirror_scan_x = bool(self.get_parameter("mirror_scan_x").value)

        self.hole_inflate = float(self.get_parameter("hole_inflate").value)
        self.z_margin = float(self.get_parameter("z_margin").value)

        self.section_min_crop_points = int(self.get_parameter("section_min_crop_points").value)
        self.hole_min_crop_points = int(self.get_parameter("hole_min_crop_points").value)
        self.allow_full_cloud_fallback_for_sections = bool(
            self.get_parameter("allow_full_cloud_fallback_for_sections").value
        )
        self.allow_full_cloud_fallback_for_holes = bool(
            self.get_parameter("allow_full_cloud_fallback_for_holes").value
        )

        self.section_pose_gate_m = float(self.get_parameter("section_pose_gate_m").value)
        self.hole_pose_gate_m = float(self.get_parameter("hole_pose_gate_m").value)
        self.section_settle_time_sec = float(self.get_parameter("section_settle_time_sec").value)
        self.hole_settle_time_sec = float(self.get_parameter("hole_settle_time_sec").value)

        self.use_largest_cluster_filter = bool(self.get_parameter("use_largest_cluster_filter").value)
        self.cluster_eps = float(self.get_parameter("cluster_eps").value)
        self.cluster_min_points = int(self.get_parameter("cluster_min_points").value)

        self.centroid_divisor = float(self.get_parameter("centroid_divisor").value)
        self.scale_use_log1p = bool(self.get_parameter("scale_use_log1p").value)

        self.restrict_to_expected_family = bool(
            self.get_parameter("restrict_to_expected_family").value
        )
        self.hole_family_confidence_threshold = float(
            self.get_parameter("hole_family_confidence_threshold").value
        )

        self.enable_hole_width_guard = bool(
            self.get_parameter("enable_hole_width_guard").value
        )
        self.hole_width_guard_margin = float(
            self.get_parameter("hole_width_guard_margin").value
        )
        self.hole_width_source = str(
            self.get_parameter("hole_width_source").value
        ).strip().lower()

        self.enable_hole_y_guard = bool(
            self.get_parameter("enable_hole_y_guard").value
        )
        self.hole_y_guard_margin = float(
            self.get_parameter("hole_y_guard_margin").value
        )
        self.hole_y_source = str(
            self.get_parameter("hole_y_source").value
        ).strip().lower()

        self.enable_xai = bool(self.get_parameter("enable_xai").value)
        self.xai_mode = str(self.get_parameter("xai_mode").value).strip().lower()
        self.xai_output_dir = self.get_parameter("xai_output_dir").value
        self.xai_nsamples = int(self.get_parameter("xai_nsamples").value)
        os.makedirs(self.xai_output_dir, exist_ok=True)

        self.settle_hold_sec = 0.40
        self.first_waypoint_extra_hold_sec = 0.80

        self._gate_waypoint_name = None
        self._gate_enter_time_sec = None
        self._first_waypoint_done = False
        self._last_inferred_waypoint = None

        if self.inference_check_period_sec <= 0.0:
            raise RuntimeError(
                f"inference_check_period_sec must be > 0, got {self.inference_check_period_sec}"
            )

        self.current_status: Optional[Dict[str, Any]] = None
        self.latest_cloud: Optional[PointCloud2] = None

        self.last_inferred_waypoint: Optional[str] = None
        self.last_inferred_time_sec: float = -1e9

        self.saved_samples_this_waypoint = 0
        self.saved_samples_waypoint_uid = ""

        self.labels: List[str] = []
        self.label_to_id: Dict[str, int] = {}

        self.regions = load_regions_geom(self.regions_json)
        self.layout_x_center = compute_layout_x_center(self.regions)
        self.model = self.load_model()

        self.xai_model = copy.deepcopy(self.model) if self.enable_xai else None
        self.xai_busy = False
        self.xai_state_lock = Lock()

        self.pose_lock = Lock()
        self.latest_pose_msg: Optional[Any] = None
        self.latest_pose_stamp = None

        self.target_lock = Lock()
        self.latest_target_pose_msg: Optional[PoseStamped] = None
        self.latest_target_pose_stamp = None

        self.bridge = CvBridge()

        if self.pose_mode in ("odom", "odometry"):
            PoseMsg = Odometry
        elif self.pose_mode in ("pose", "posestamped"):
            PoseMsg = PoseStamped
        else:
            PoseMsg = PoseWithCovarianceStamped

        pose_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
        )

        self.create_subscription(String, self.mission_status_topic, self.status_callback, 10)
        self.create_subscription(PointCloud2, self.points_topic, self.cloud_callback, qos_profile_sensor_data)
        self.create_subscription(PoseMsg, self.pose_topic, self.pose_callback, pose_qos)
        self.create_subscription(PoseStamped, self.target_pose_topic, self.target_pose_callback, 10)

        self.result_pub = self.create_publisher(String, self.result_topic, 10)
        self.xai_image_pub = self.create_publisher(Image, self.xai_image_topic, 10)
        self.timer = self.create_timer(self.inference_check_period_sec, self.timer_callback)

        self.get_logger().info("Inspection classifier node started")
        self.get_logger().info(f"Mission status topic: {self.mission_status_topic}")
        self.get_logger().info(f"Point cloud topic: {self.points_topic}")
        self.get_logger().info(f"Pose topic: {self.pose_topic}")
        self.get_logger().info(f"Target pose topic: {self.target_pose_topic}")
        self.get_logger().info(f"Result topic: {self.result_topic}")
        self.get_logger().info(f"XAI image topic: {self.xai_image_topic}")
        self.get_logger().info(f"Model path: {self.model_path}")
        self.get_logger().info(f"Device: {self.device}")
        self.get_logger().info(f"Loaded {len(self.regions)} regions from {self.regions_json}")
        self.get_logger().info(
            f"Transform params: voxel={self.voxel}, cad_z_offset={self.cad_z_offset}, "
            f"xy_yaw_deg={self.xy_yaw_deg}, xy_tx={self.xy_tx}, xy_ty={self.xy_ty}, "
            f"xy_flip_x={self.xy_flip_x}, xy_flip_y={self.xy_flip_y}, "
            f"mirror_scan_x={self.mirror_scan_x}"
        )
        self.get_logger().info(
            f"inference_check_period_sec={self.inference_check_period_sec:.3f}, "
            f"xai_enabled={self.enable_xai}, xai_mode={self.xai_mode}"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def load_model(self):
        ckpt = torch.load(self.model_path, map_location=self.device)
        cfg = ckpt["cfg"]
        self.label_to_id = ckpt["label_to_id"]

        id_to_label = {v: k for k, v in self.label_to_id.items()}
        expected_ids = list(range(len(id_to_label)))
        actual_ids = sorted(id_to_label.keys())
        if actual_ids != expected_ids:
            raise RuntimeError(f"Checkpoint label ids are not contiguous 0..N-1. Got ids={actual_ids}")

        self.labels = [id_to_label[i] for i in range(len(id_to_label))]

        dim = cfg["dim"] if isinstance(cfg, dict) else cfg.dim
        depth = cfg["depth"] if isinstance(cfg, dict) else cfg.depth
        k = cfg["k"] if isinstance(cfg, dict) else cfg.k
        dropout = cfg["dropout"] if isinstance(cfg, dict) else cfg.dropout

        model = PointTransformerClassifier(
            num_classes=len(self.labels),
            dim=dim,
            depth=depth,
            k=k,
            dropout=dropout,
        )

        model.load_state_dict(ckpt["model"])
        model.to(self.device)
        model.eval()

        self.get_logger().info(f"Loaded {len(self.labels)} labels")
        return model

    def pose_callback(self, msg: Any):
        with self.pose_lock:
            self.latest_pose_msg = copy.deepcopy(msg)
            self.latest_pose_stamp = msg.header.stamp

    def target_pose_callback(self, msg: PoseStamped):
        with self.target_lock:
            self.latest_target_pose_msg = copy.deepcopy(msg)
            self.latest_target_pose_stamp = msg.header.stamp

    def status_callback(self, msg: String):
        try:
            new_status = json.loads(msg.data)
            old_uid = self.current_status.get("waypoint_uid", "") if self.current_status else ""
            new_uid = str(new_status.get("waypoint_uid", ""))

            if new_uid != old_uid:
                self._gate_waypoint_name = None
                self._gate_enter_time_sec = None
                self._last_inferred_waypoint = None
                self.saved_samples_this_waypoint = 0
                self.saved_samples_waypoint_uid = new_uid

            self.current_status = new_status
        except Exception as e:
            self.get_logger().warn(f"Failed to parse mission status JSON: {e}")

    def cloud_callback(self, msg: PointCloud2):
        self.latest_cloud = msg

    def now_sec(self) -> float:
        return self._now_sec()

    def extract_expected_region(self) -> str:
        if self.current_status is None:
            return "Unknown"
        expected_region = self.current_status.get("expected_region")
        if expected_region:
            return str(expected_region)
        waypoint_name = self.current_status.get("waypoint_name", "")
        if waypoint_name in self.regions:
            return waypoint_name
        return "Unknown"

    def pose_gate_params_for_region(self, expected_region: str) -> Tuple[float, float]:
        if expected_region.startswith("Hole_"):
            return self.hole_pose_gate_m, self.hole_settle_time_sec
        return self.section_pose_gate_m, self.section_settle_time_sec

    def crop_min_points_for_region(self, expected_region: str) -> int:
        if expected_region.startswith("Hole_"):
            return self.hole_min_crop_points
        return self.section_min_crop_points

    def allow_full_cloud_fallback_for_region(self, expected_region: str) -> bool:
        if expected_region.startswith("Hole_"):
            return self.allow_full_cloud_fallback_for_holes
        return self.allow_full_cloud_fallback_for_sections

    def get_pose_gate_state(self, waypoint_name: str, expected_region: str) -> Tuple[bool, float]:
        with self.pose_lock:
            pose_msg = copy.deepcopy(self.latest_pose_msg)
            pose_stamp = self.latest_pose_stamp

        with self.target_lock:
            target_msg = copy.deepcopy(self.latest_target_pose_msg)
            target_stamp = self.latest_target_pose_stamp

        if pose_msg is None or pose_stamp is None:
            return False, float("inf")
        if target_msg is None or target_stamp is None:
            return False, float("inf")

        now_sec = self._now_sec()
        pose_age = now_sec - stamp_to_float(pose_stamp)
        target_age = now_sec - stamp_to_float(target_stamp)

        if self.max_pose_age_sec >= 0.0 and pose_age > self.max_pose_age_sec:
            return False, float("inf")
        if self.max_target_age_sec >= 0.0 and target_age > self.max_target_age_sec:
            return False, float("inf")

        cur = extract_position_xyz(pose_msg)
        tgt = extract_position_xyz(target_msg)
        dist = float(np.linalg.norm(cur - tgt))
        return True, dist

    def hole_number(self, region_name: str) -> Optional[int]:
        if not region_name.startswith("Hole_"):
            return None
        try:
            return int(region_name.split("_")[1])
        except Exception:
            return None

    def hole_relation_flags(self, expected_region: str, predicted_region: str) -> Tuple[bool, bool]:
        e = self.hole_number(expected_region)
        p = self.hole_number(predicted_region)
        if e is None or p is None:
            return False, False
        same_column = ((e - 1) // 4) == ((p - 1) // 4)
        adjacent_row = abs(((e - 1) % 4) - ((p - 1) % 4)) == 1
        return same_column, adjacent_row

    def topk_overlap_score(self, a: np.ndarray, b: np.ndarray, k: int) -> float:
        if a is None or b is None:
            return 0.0
        k = max(1, min(int(k), len(a), len(b)))
        idx_a = set(np.argsort(a)[-k:].tolist())
        idx_b = set(np.argsort(b)[-k:].tolist())
        return float(len(idx_a & idx_b)) / float(k)

    def should_infer(self) -> bool:
        if self.current_status is None or self.latest_cloud is None:
            return False

        state = self.current_status.get("state", "")
        waypoint_name = self.current_status.get("waypoint_name", "")
        waypoint_uid = str(self.current_status.get("waypoint_uid", waypoint_name))
        expected_region = self.extract_expected_region()

        if state != self.trigger_state:
            self._gate_enter_time_sec = None
            return False

        gate_ok, dist_to_target = self.get_pose_gate_state(waypoint_name, expected_region)
        if not gate_ok:
            return False

        dist_threshold, _ = self.pose_gate_params_for_region(expected_region)

        if waypoint_uid != self._gate_waypoint_name:
            self._gate_waypoint_name = waypoint_uid
            self._gate_enter_time_sec = None
            self._last_inferred_waypoint = None

        required_hold = self.settle_hold_sec
        if not self._first_waypoint_done:
            required_hold += self.first_waypoint_extra_hold_sec

        if dist_to_target > dist_threshold:
            self._gate_enter_time_sec = None
            self.get_logger().info(
                f"Waiting for settle gate at {waypoint_name}: "
                f"expected={expected_region} dist_to_target={dist_to_target:.3f}m "
                f"thr={dist_threshold:.3f} hold={required_hold:.2f}s",
                throttle_duration_sec=1.0,
            )
            return False

        now_sec = self._now_sec()
        if self._gate_enter_time_sec is None:
            self._gate_enter_time_sec = now_sec
            self.get_logger().info(
                f"Waiting for settle gate at {waypoint_name}: "
                f"expected={expected_region} dist_to_target={dist_to_target:.3f}m "
                f"thr={dist_threshold:.3f} hold={required_hold:.2f}s",
                throttle_duration_sec=1.0,
            )
            return False

        held_sec = now_sec - self._gate_enter_time_sec
        if held_sec < required_hold:
            return False

        if self._last_inferred_waypoint == waypoint_uid:
            if not self.allow_repeat_inference_same_waypoint:
                return False
            if (now_sec - self.last_inferred_time_sec) < self.repeat_inference_period_sec:
                return False

        return True

    def log_cloud_bounds(self, xyz: np.ndarray, label: str):
        if xyz.shape[0] == 0:
            self.get_logger().warn(f"{label}: empty cloud")
            return
        mins = xyz.min(axis=0)
        maxs = xyz.max(axis=0)
        self.get_logger().info(
            f"{label} bounds: "
            f"x=[{mins[0]:.3f}, {maxs[0]:.3f}] "
            f"y=[{mins[1]:.3f}, {maxs[1]:.3f}] "
            f"z=[{mins[2]:.3f}, {maxs[2]:.3f}]",
            throttle_duration_sec=2.0,
        )

    def compute_extents(self, xyz: np.ndarray) -> np.ndarray:
        if xyz.shape[0] == 0:
            return np.zeros(3, dtype=np.float32)
        mins = xyz.min(axis=0)
        maxs = xyz.max(axis=0)
        return (maxs - mins).astype(np.float32)

    def expected_hole_diameter(self, region_name: str) -> Optional[float]:
        return HOLE_EXPECTED_DIAMETER_M.get(region_name)

    def expected_hole_x_length(self, region_name: str) -> Optional[float]:
        n = self.hole_number(region_name)
        if n is None:
            return None
        if 1 <= n <= 4:
            return 5.0
        if 5 <= n <= 16:
            return 1.0
        if 17 <= n <= 20:
            return 1.88089
        return None

    def estimate_observed_hole_geometry(
        self,
        xyz_clustered: np.ndarray,
        region_name: str,
    ) -> Tuple[Optional[float], Optional[float]]:
        if not region_name.startswith("Hole_"):
            return None, None
        if xyz_clustered.shape[0] == 0:
            return None, None
        ext = self.compute_extents(xyz_clustered)
        observed_x_length_m = float(ext[0])
        observed_y_diameter_m = float(ext[1])
        return observed_x_length_m, observed_y_diameter_m

    def diameter_score(
        self,
        observed_diameter_m: Optional[float],
        region_name: str,
    ) -> float:
        expected_d = self.expected_hole_diameter(region_name)
        if expected_d is None or observed_diameter_m is None:
            return 0.0
        err = abs(float(observed_diameter_m) - float(expected_d))
        sigma = 0.08
        return float(math.exp(-(err * err) / (2.0 * sigma * sigma)))

    def length_score(
        self,
        observed_length_m: Optional[float],
        region_name: str,
    ) -> float:
        expected_l = self.expected_hole_x_length(region_name)
        if expected_l is None or observed_length_m is None:
            return 0.0
        err = abs(float(observed_length_m) - float(expected_l))
        sigma = 0.18
        return float(math.exp(-(err * err) / (2.0 * sigma * sigma)))

    def combined_region_score(
        self,
        raw_model_prob: Optional[float],
        observed_length_m: Optional[float],
        observed_diameter_m: Optional[float],
        region_name: str,
    ) -> float:
        model_score = float(raw_model_prob) if raw_model_prob is not None else 0.0
        if not region_name.startswith("Hole_"):
            return model_score
        d_score = self.diameter_score(observed_diameter_m, region_name)
        l_score = self.length_score(observed_length_m, region_name)
        return 0.60 * model_score + 0.25 * d_score + 0.15 * l_score

    def keep_largest_cluster(self, xyz: np.ndarray) -> np.ndarray:
        if not self.use_largest_cluster_filter:
            return xyz.astype(np.float32)
        if len(xyz) < self.cluster_min_points:
            return xyz.astype(np.float32)

        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
            labels = np.array(
                pcd.cluster_dbscan(
                    eps=self.cluster_eps,
                    min_points=self.cluster_min_points,
                    print_progress=False,
                )
            )
        except Exception as e:
            self.get_logger().warn(f"Cluster filtering failed: {e}")
            return xyz.astype(np.float32)

        if labels.size == 0 or np.all(labels < 0):
            return xyz.astype(np.float32)

        valid = labels[labels >= 0]
        if valid.size == 0:
            return xyz.astype(np.float32)

        largest = np.bincount(valid).argmax()
        kept = xyz[labels == largest]
        min_needed = max(1, self.cluster_min_points)
        if len(kept) < min_needed:
            self.get_logger().warn(f"Largest cluster too small ({len(kept)} pts); using original cropped cloud")
            return xyz.astype(np.float32)

        self.get_logger().info(
            f"Largest cluster filter: before={len(xyz)} after={len(kept)}",
            throttle_duration_sec=2.0,
        )
        return kept.astype(np.float32)

    def preprocess_points(self, xyz: np.ndarray):
        if xyz.shape[0] == 0:
            raise RuntimeError("Empty point cloud received.")

        n = xyz.shape[0]
        if n >= self.num_points:
            idx = np.random.choice(n, self.num_points, replace=False)
        else:
            idx = np.random.choice(n, self.num_points, replace=True)

        xyz_sampled = xyz[idx].astype(np.float32)
        centroid_raw = np.mean(xyz_sampled, axis=0).astype(np.float32)
        xyz_centered = xyz_sampled - centroid_raw[None, :]

        scale_raw = float(np.max(np.linalg.norm(xyz_centered, axis=1)))
        if scale_raw <= 1e-8 or not np.isfinite(scale_raw):
            scale_raw = 1.0

        xyz_norm = (xyz_centered / scale_raw).astype(np.float32)
        centroid_model = (
            (centroid_raw / self.centroid_divisor).astype(np.float32)
            if self.centroid_divisor != 0.0
            else centroid_raw.astype(np.float32)
        )
        scale_model = np.float32(np.log1p(scale_raw) if self.scale_use_log1p else scale_raw)

        pts = torch.from_numpy(xyz_norm).float().unsqueeze(0).to(self.device)
        centroid = torch.from_numpy(centroid_model).float().unsqueeze(0).to(self.device)
        scale = torch.tensor([scale_model], dtype=torch.float32, device=self.device)

        debug = {
            "xyz_sampled": xyz_sampled,
            "xyz_norm": xyz_norm,
            "centroid_raw": centroid_raw,
            "centroid_model": centroid_model,
            "scale_raw": np.float32(scale_raw),
            "scale_model": np.float32(scale_model),
        }
        return pts, centroid, scale, debug

    def crop_expected_region(
        self,
        xyz: np.ndarray,
        pcd_full: o3d.geometry.PointCloud,
        expected_region: str,
    ) -> Tuple[np.ndarray, str]:
        if expected_region not in self.regions:
            raise NeedRetryError(f"Expected region '{expected_region}' not found in regions JSON")

        reg = self.regions[expected_region]
        pts_vec = o3d.utility.Vector3dVector(xyz)
        z_med = float(np.median(xyz[:, 2])) if xyz.shape[0] > 0 else 0.0

        if "obb" in reg:
            obb = reg["obb"]
            if reg["type"] == "rect_hole" and self.hole_inflate > 0:
                obb = o3d.geometry.OrientedBoundingBox(
                    obb.center,
                    obb.R,
                    obb.extent + np.array(
                        [self.hole_inflate, self.hole_inflate, self.hole_inflate],
                        dtype=np.float64,
                    ),
                )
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

        count = int(np.count_nonzero(mask))
        self.get_logger().info(
            f"Crop for {expected_region}: aligned={len(xyz)} cropped={count}",
            throttle_duration_sec=2.0,
        )

        min_needed = self.crop_min_points_for_region(expected_region)
        allow_fallback = self.allow_full_cloud_fallback_for_region(expected_region)

        if count < min_needed:
            msg = (
                f"Cropped cloud too small for {expected_region} "
                f"({count} pts < {min_needed})"
            )
            if allow_fallback:
                self.get_logger().warn(f"{msg}; falling back to full aligned cloud")
                return xyz.astype(np.float32), "full_cloud_fallback"
            raise NeedRetryError(msg)

        pcd_crop = crop_pcd_by_mask(pcd_full, mask)
        xyz_crop = np.asarray(pcd_crop.points, dtype=np.float32)
        return xyz_crop, expected_region

    def save_debug_artifacts(
        self,
        waypoint_name: str,
        expected_region: str,
        inference: Dict[str, Any],
        debug: Dict[str, Any],
        cloud_msg: PointCloud2,
    ):
        if not self.save_debug_clouds:
            return False

        stamp_sec = int(cloud_msg.header.stamp.sec)
        stamp_nanosec = int(cloud_msg.header.stamp.nanosec)
        safe_waypoint = waypoint_name.replace("/", "_").replace(" ", "_")
        base = f"{safe_waypoint}_{stamp_sec}_{stamp_nanosec}"

        npz_path = os.path.join(self.debug_cloud_dir, base + ".npz")
        json_path = os.path.join(self.debug_cloud_dir, base + ".json")

        np.savez_compressed(
            npz_path,
            xyz_raw=debug["xyz_raw"],
            xyz_aligned=debug["xyz_aligned"],
            xyz_cropped=debug["xyz_cropped"],
            xyz_clustered=debug["xyz_clustered"],
            xyz_sampled=debug["xyz_sampled"],
            xyz_norm=debug["xyz_norm"],
            cropped_extents=debug["cropped_extents"],
            clustered_extents=debug["clustered_extents"],
            sampled_extents=debug["sampled_extents"],
            norm_extents=debug["norm_extents"],
            centroid_raw=debug["centroid_raw"],
            centroid_model=debug["centroid_model"],
            scale_raw=debug["scale_raw"],
            scale_model=debug["scale_model"],
            logits=debug["logits"],
            probs=debug["probs"],
            pred_idx=np.int32(debug["pred_idx"]),
            pred_label=np.array(debug["pred_label"]),
            global_pred_idx=np.int32(debug["global_pred_idx"]),
            global_pred_label=np.array(debug["global_pred_label"]),
            global_confidence=np.float32(debug["global_confidence"]),
            family_confidence=np.float32(debug["family_confidence"]),
            override_to_expected=np.int32(0),
        )

        meta = {
            "waypoint_name": waypoint_name,
            "expected_region": expected_region,
            "crop_region_used": inference["crop_region_used"],
            "predicted_class": inference["predicted_class"],
            "predicted_index": int(inference["predicted_index"]),
            "confidence": float(inference["confidence"]),
            "top3": inference["top3"],
            "top5": inference["top5"],
            "cloud_frame": cloud_msg.header.frame_id,
            "cloud_stamp_sec": stamp_sec,
            "cloud_stamp_nanosec": stamp_nanosec,
            "num_raw_points": int(debug["xyz_raw"].shape[0]),
            "num_aligned_points": int(debug["xyz_aligned"].shape[0]),
            "num_cropped_points": int(debug["xyz_cropped"].shape[0]),
            "num_clustered_points": int(debug["xyz_clustered"].shape[0]),
            "num_sampled_points": int(debug["xyz_sampled"].shape[0]),
            "cropped_extents": debug["cropped_extents"].tolist(),
            "clustered_extents": debug["clustered_extents"].tolist(),
            "sampled_extents": debug["sampled_extents"].tolist(),
            "norm_extents": debug["norm_extents"].tolist(),
            "centroid_raw": debug["centroid_raw"].tolist(),
            "centroid_model": debug["centroid_model"].tolist(),
            "scale_raw": float(debug["scale_raw"]),
            "scale_model": float(debug["scale_model"]),
            "logits": debug["logits"].tolist(),
            "probs": debug["probs"].tolist(),
            "width_guard_info": {},
            "y_guard_info": {},
            "observed_diameter_m": debug.get("observed_diameter_m", None),
            "expected_diameter_m": debug.get("expected_diameter_m", None),
            "predicted_diameter_m": debug.get("predicted_diameter_m", None),
            "observed_x_length_m": debug.get("observed_x_length_m", None),
            "expected_x_length_m": debug.get("expected_x_length_m", None),
            "predicted_x_length_m": debug.get("predicted_x_length_m", None),
            "expected_prob_raw": debug.get("expected_prob_raw", None),
            "predicted_prob_raw": debug.get("predicted_prob_raw", None),
            "diameter_score_expected": debug.get("diameter_score_expected", None),
            "diameter_score_predicted": debug.get("diameter_score_predicted", None),
            "length_score_expected": debug.get("length_score_expected", None),
            "length_score_predicted": debug.get("length_score_predicted", None),
            "combined_score_expected": debug.get("combined_score_expected", None),
            "combined_score_predicted": debug.get("combined_score_predicted", None),
            "geometry_prefers_expected": debug.get("geometry_prefers_expected", None),
        }

        with open(json_path, "w") as f:
            json.dump(meta, f, indent=2)

        self.get_logger().info(f"Saved debug cloud: {npz_path}")
        return True

    def should_run_xai(self, internal_result: Dict[str, Any]) -> bool:
        if not self.enable_xai:
            return False

        expected_region = str(internal_result.get("expected_region", ""))
        predicted_class = str(internal_result.get("predicted_region", ""))

        if self.xai_mode == "always":
            return True
        if self.xai_mode == "mismatch":
            return expected_region != predicted_class
        if self.xai_mode == "hole_mismatch":
            return expected_region.startswith("Hole_") and expected_region != predicted_class
        return False

    def build_xai_input_vector(self, debug: Dict[str, Any]) -> np.ndarray:
        xyz_norm = debug["xyz_norm"].astype(np.float32)
        centroid_model = debug["centroid_model"].astype(np.float32)
        scale_model = np.array([debug["scale_model"]], dtype=np.float32)
        x = np.concatenate(
            [
                xyz_norm.reshape(-1),
                centroid_model.reshape(-1),
                scale_model.reshape(-1),
            ],
            axis=0,
        ).astype(np.float32)
        return x

    def build_xai_background(self, x: np.ndarray) -> np.ndarray:
        bg = [
            np.zeros_like(x, dtype=np.float32),
            0.25 * x,
            0.50 * x,
            0.75 * x,
        ]
        return np.stack(bg, axis=0).astype(np.float32)

    def summarize_point_shap(self, shap_flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts_shap = shap_flat[: self.num_points * 3].reshape(self.num_points, 3)
        point_signed = pts_shap.sum(axis=1).astype(np.float32)
        point_abs = np.abs(pts_shap).sum(axis=1).astype(np.float32)
        return pts_shap.astype(np.float32), point_signed, point_abs

    def compute_shap_direction_scores(self, xyz_norm: np.ndarray, point_abs: np.ndarray) -> Dict[str, float]:
        if xyz_norm is None or point_abs is None:
            return {
                "front": 0.0,
                "back": 0.0,
                "left": 0.0,
                "right": 0.0,
                "centre": 0.0,
                "weighted_x": 0.0,
                "weighted_y": 0.0,
            }

        xyz_norm = np.asarray(xyz_norm, dtype=np.float32)
        point_abs = np.asarray(point_abs, dtype=np.float32).reshape(-1)

        if xyz_norm.ndim != 2 or xyz_norm.shape[0] == 0 or xyz_norm.shape[1] < 2:
            return {
                "front": 0.0,
                "back": 0.0,
                "left": 0.0,
                "right": 0.0,
                "centre": 0.0,
                "weighted_x": 0.0,
                "weighted_y": 0.0,
            }

        n = min(xyz_norm.shape[0], point_abs.shape[0])
        xyz = xyz_norm[:n, :3]
        w = np.maximum(point_abs[:n], 0.0)

        total = float(np.sum(w))
        if total <= 1e-8:
            return {
                "front": 0.0,
                "back": 0.0,
                "left": 0.0,
                "right": 0.0,
                "centre": 0.0,
                "weighted_x": 0.0,
                "weighted_y": 0.0,
            }

        x = xyz[:, 0]
        y = xyz[:, 1]
        deadband = 0.10

        front = float(np.sum(w[x > deadband]) / total)
        back = float(np.sum(w[x < -deadband]) / total)
        left = float(np.sum(w[y > deadband]) / total)
        right = float(np.sum(w[y < -deadband]) / total)
        centre = float(np.sum(w[(np.abs(x) <= deadband) & (np.abs(y) <= deadband)]) / total)

        weighted_x = float(np.sum(w * x) / total)
        weighted_y = float(np.sum(w * y) / total)

        return {
            "front": front,
            "back": back,
            "left": left,
            "right": right,
            "centre": centre,
            "weighted_x": weighted_x,
            "weighted_y": weighted_y,
        }

    def choose_rescan_hint_from_shap(
        self,
        expected_region: str,
        predicted_region: str,
        confidence: float,
        shap_scores: Dict[str, float],
    ) -> Tuple[str, str]:
        if predicted_region == expected_region and confidence >= self.min_accept_confidence:
            return "none", "prediction already acceptable"

        wx = float(shap_scores.get("weighted_x", 0.0))
        wy = float(shap_scores.get("weighted_y", 0.0))
        centre = float(shap_scores.get("centre", 0.0))
        edge_peak = max(
            float(shap_scores.get("front", 0.0)),
            float(shap_scores.get("back", 0.0)),
            float(shap_scores.get("left", 0.0)),
            float(shap_scores.get("right", 0.0)),
        )

        axis_thresh = 0.08

        if abs(wx) >= abs(wy):
            if wx > axis_thresh:
                return "forward", f"SHAP is biased forward (weighted_x={wx:.3f})"
            if wx < -axis_thresh:
                return "backward", f"SHAP is biased backward (weighted_x={wx:.3f})"
        else:
            if wy > axis_thresh:
                return "left", f"SHAP is biased left (weighted_y={wy:.3f})"
            if wy < -axis_thresh:
                return "right", f"SHAP is biased right (weighted_y={wy:.3f})"

        if centre < 0.20 and edge_peak > 0.45:
            return "backward", "important SHAP points are too edge-heavy, widen the view"

        return "forward", "no strong SHAP bias, try a forward rescan first"

    def build_reason_text(
        self,
        expected_region: str,
        predicted_region: str,
        confidence: float,
        override_to_expected: bool,
    ) -> str:
        if not predicted_region or predicted_region == "N/A":
            return "No prediction available yet."
        if predicted_region == expected_region:
            if confidence >= 0.85:
                return "Strong match: observed structure agrees well with the expected region."
            return "Moderate match: observed structure is consistent with the expected region."
        if expected_region.startswith("Section_") and predicted_region.startswith("Section_"):
            return "Section-to-section confusion likely comes from repetitive internal wall geometry."
        if expected_region.startswith("Hole_") and predicted_region.startswith("Hole_"):
            return "Hole-to-hole confusion likely comes from similar opening geometry and repeated corridor structure."
        if confidence < 0.55:
            return "Low confidence suggests partial visibility, sparse points, or off-axis structure."
        return "The model found stronger evidence for another structural pattern than the expected target."

    def build_xai_note(
        self,
        expected_region: str,
        predicted_region: str,
        confidence: float,
        override_to_expected: bool,
        raw_predicted_region: Optional[str] = None,
    ) -> str:
        if not self.enable_xai:
            return "XAI disabled."
        raw_region = raw_predicted_region if raw_predicted_region else predicted_region
        if predicted_region == expected_region:
            return f"SHAP enabled; prediction matches expected region at confidence {confidence:.3f}."
        return (
            f"SHAP enabled; mismatch detected between expected {expected_region} "
            f"and predicted {raw_region}."
        )

    def draw_text_block(
        self,
        img: np.ndarray,
        text: str,
        x: int,
        y: int,
        line_height: int = 24,
        scale: float = 0.6,
        color=(255, 255, 255),
        thickness: int = 2,
        wrap: int = 42,
    ):
        lines = []
        for paragraph in text.split("\n"):
            lines.extend(textwrap.wrap(paragraph, width=wrap) or [""])
        for i, line in enumerate(lines):
            cv2.putText(
                img,
                line,
                (x, y + i * line_height),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    def make_text_image(
        self,
        title: str,
        lines: List[str],
        width: int = 760,
        height: int = 420,
    ) -> np.ndarray:
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:] = (20, 20, 20)

        cv2.putText(
            img,
            title,
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        y = 72
        for line in lines:
            self.draw_text_block(
                img,
                line,
                18,
                y,
                line_height=24,
                scale=0.58,
                wrap=58,
            )
            y += 48

        return img

    def publish_xai_image_from_lines(self, title: str, lines: List[str]):
        try:
            img = self.make_text_image(title, lines)
            msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            self.xai_image_pub.publish(msg)
        except Exception as e:
            self.get_logger().warn(f"Failed to publish XAI image: {e}")

    def make_public_result(
        self,
        waypoint_name: str,
        expected_region: str,
        predicted_region: str,
        confidence: float,
        reason: str,
        xai_note: str,
        xai_status: str,
        analysis_done: bool,
        top_k: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "waypoint_name": waypoint_name,
            "expected_region": expected_region,
            "predicted_region": predicted_region,
            "predicted_class": predicted_region,
            "confidence": float(confidence),
            "reason": reason,
            "xai_note": xai_note,
            "xai_status": str(xai_status),
            "analysis_done": bool(analysis_done),
            "top_k": top_k[:3],
        }

    def publish_result(self, result: Dict[str, Any]):
        payload = {
            "waypoint_name": result.get("waypoint_name", ""),
            "waypoint_uid": result.get("waypoint_uid", ""),
            "bag_name": result.get("bag_name", ""),
            "expected_region": result.get("expected_region", ""),
            "predicted_region": result.get("predicted_region", result.get("predicted_class", "")),
            "predicted_class": result.get("predicted_class", result.get("predicted_region", "")),
            "confidence": float(result.get("confidence", 0.0)),
            "xai_status": str(result.get("xai_status", "disabled")),
            "analysis_done": bool(result.get("analysis_done", False)),
        }

        if "reason" in result:
            payload["reason"] = result["reason"]
        if "xai_note" in result:
            payload["xai_note"] = result["xai_note"]
        if "top_k" in result:
            payload["top_k"] = result["top_k"]

        for key in [
            "match_ok",
            "raw_match_ok",
            "expected_probability",
            "predicted_probability",
            "prob_margin_vs_expected",
            "shap_overlap",
            "same_column_confusion",
            "adjacent_row_confusion",
            "nav_recommendation",
            "raw_predicted_region",
            "observed_diameter_m",
            "expected_diameter_m",
            "predicted_diameter_m",
            "observed_x_length_m",
            "expected_x_length_m",
            "predicted_x_length_m",
            "diameter_score_expected",
            "diameter_score_predicted",
            "length_score_expected",
            "length_score_predicted",
            "combined_score_expected",
            "combined_score_predicted",
            "geometry_prefers_expected",
            "saved_samples_this_waypoint",
            "min_saved_samples_required",
            "rescan_hint",
            "rescan_reason",
            "shap_direction_scores",
        ]:
            if key in result:
                payload[key] = result[key]

        msg = String()
        msg.data = json.dumps(payload)
        self.result_pub.publish(msg)

    def publish_xai_status_image(
        self,
        waypoint_name: str,
        expected_region: str,
        predicted_region: str,
        confidence: float,
        reason: str,
        xai_note: str,
        xai_status: str,
    ):
        self.publish_xai_image_from_lines(
            "XAI / SHAP",
            [
                f"Expected: {expected_region}",
                f"Predicted: {predicted_region}",
                f"Confidence: {confidence:.3f}",
                f"Reason: {reason}",
                f"SHAP status: {xai_status}",
                f"XAI note: {xai_note}",
            ],
        )

    def explain_shap_exception(self, e: Exception) -> str:
        txt = str(e)
        lowered = txt.lower()

        if "coverage" in lowered and "tracer" in lowered:
            return (
                "SHAP import failed because numba and coverage are incompatible in this "
                "environment (coverage.types.Tracer / coverage.types issue)."
            )
        if "coverage" in lowered and "types" in lowered:
            return (
                "SHAP import failed because numba and coverage are incompatible in this "
                "environment."
            )
        return f"SHAP failed: {txt}"

    def launch_xai_job(
        self,
        waypoint_name: str,
        expected_region: str,
        internal_result: Dict[str, Any],
        public_result: Dict[str, Any],
        inference: Dict[str, Any],
    ):
        with self.xai_state_lock:
            if self.xai_busy:
                self.get_logger().info(
                    f"Skipping XAI for {waypoint_name}: previous XAI job still running",
                    throttle_duration_sec=2.0,
                )
                return
            self.xai_busy = True

        payload = {
            "waypoint_name": waypoint_name,
            "waypoint_uid": str(internal_result.get("waypoint_uid", "")),
            "bag_name": str(internal_result.get("bag_name", "")),
            "expected_region": expected_region,
            "predicted_class": str(internal_result["predicted_region"]),
            "raw_predicted_region": str(internal_result.get("raw_predicted_region", internal_result["predicted_region"])),
            "override_to_expected": False,
            "predicted_index": int(internal_result["predicted_index"]),
            "confidence": float(internal_result["confidence"]),
            "cloud_stamp_sec": int(internal_result["cloud_stamp_sec"]),
            "cloud_stamp_nanosec": int(internal_result["cloud_stamp_nanosec"]),
            "base_public_payload": dict(public_result),
            "debug": {
                "xyz_norm": inference["debug"]["xyz_norm"].copy(),
                "centroid_model": inference["debug"]["centroid_model"].copy(),
                "scale_model": np.float32(inference["debug"]["scale_model"]),
                "probs": inference["debug"]["probs"].copy(),
            },
        }

        t = Thread(target=self.run_xai_job, args=(payload,), daemon=True)
        t.start()

    def run_xai_job(self, payload: Dict[str, Any]):
        waypoint_name = payload.get("waypoint_name", "unknown")
        expected_region = payload.get("expected_region", "unknown")
        predicted_class = payload.get("predicted_class", "unknown")
        raw_predicted_region = str(payload.get("raw_predicted_region", predicted_class))
        confidence = float(payload.get("confidence", 0.0))
        base_public_payload = dict(payload.get("base_public_payload", {}))

        try:
            shap = import_shap_safe()

            if self.xai_model is None:
                raise RuntimeError("XAI model not initialised")

            predicted_index = int(payload["predicted_index"])

            debug = payload["debug"]
            x = self.build_xai_input_vector(debug)
            bg = self.build_xai_background(x)

            test_x = torch.from_numpy(x[None, :]).to(self.device)
            bg_x = torch.from_numpy(bg).to(self.device)

            wrapped_pred = WrappedSingleClassModel(
                self.xai_model, predicted_index, self.num_points
            ).to(self.device)

            explainer_pred = shap.GradientExplainer(wrapped_pred, bg_x)
            shap_pred = explainer_pred.shap_values(test_x, nsamples=self.xai_nsamples)
            shap_pred = np.array(shap_pred)

            if shap_pred.ndim == 3:
                shap_pred_flat = shap_pred[0, :, 0].astype(np.float32)
            elif shap_pred.ndim == 2:
                shap_pred_flat = shap_pred[0].astype(np.float32)
            else:
                raise RuntimeError(f"Unexpected predicted-class SHAP shape: {shap_pred.shape}")

            pts_shap_pred, point_signed_pred, point_abs_pred = self.summarize_point_shap(shap_pred_flat)

            expected_idx = None
            shap_exp_flat = None
            pts_shap_exp = None
            point_signed_exp = None
            point_abs_exp = None

            if expected_region in self.label_to_id:
                expected_idx = int(self.label_to_id[expected_region])

                wrapped_exp = WrappedSingleClassModel(
                    self.xai_model, expected_idx, self.num_points
                ).to(self.device)

                explainer_exp = shap.GradientExplainer(wrapped_exp, bg_x)
                shap_exp = explainer_exp.shap_values(test_x, nsamples=self.xai_nsamples)
                shap_exp = np.array(shap_exp)

                if shap_exp.ndim == 3:
                    shap_exp_flat = shap_exp[0, :, 0].astype(np.float32)
                elif shap_exp.ndim == 2:
                    shap_exp_flat = shap_exp[0].astype(np.float32)
                else:
                    raise RuntimeError(f"Unexpected expected-class SHAP shape: {shap_exp.shape}")

                pts_shap_exp, point_signed_exp, point_abs_exp = self.summarize_point_shap(shap_exp_flat)

            expected_prob = None
            predicted_prob = float(debug["probs"][predicted_index])
            prob_margin_vs_expected = None
            shap_overlap = 0.0
            same_column_confusion = False
            adjacent_row_confusion = False

            if expected_idx is not None:
                expected_prob = float(debug["probs"][expected_idx])
                prob_margin_vs_expected = float(predicted_prob - expected_prob)
                shap_overlap = self.topk_overlap_score(
                    point_abs_pred,
                    point_abs_exp,
                    self.shap_overlap_topk,
                )

            same_column_confusion, adjacent_row_confusion = self.hole_relation_flags(
                expected_region,
                predicted_class,
            )

            raw_match_ok = (raw_predicted_region == expected_region)
            final_match_ok = (predicted_class == expected_region)

            shap_scores = self.compute_shap_direction_scores(
                debug["xyz_norm"],
                point_abs_pred,
            )
            rescan_hint, rescan_reason = self.choose_rescan_hint_from_shap(
                expected_region=expected_region,
                predicted_region=predicted_class,
                confidence=confidence,
                shap_scores=shap_scores,
            )

            safe_waypoint = waypoint_name.replace("/", "_").replace(" ", "_")
            base = f"{safe_waypoint}_{payload['cloud_stamp_sec']}_{payload['cloud_stamp_nanosec']}_xai"
            out_path = os.path.join(self.xai_output_dir, base + ".npz")

            save_dict = {
                "waypoint_name": np.array(waypoint_name),
                "expected_region": np.array(expected_region),
                "predicted_class": np.array(predicted_class),
                "predicted_index": np.int32(predicted_index),
                "confidence": np.float32(confidence),
                "xyz_norm": debug["xyz_norm"].astype(np.float32),
                "centroid_model": debug["centroid_model"].astype(np.float32),
                "scale_model": np.array([debug["scale_model"]], dtype=np.float32),
                "probs": debug["probs"].astype(np.float32),
                "shap_pred_flat": shap_pred_flat,
                "pts_shap_pred": pts_shap_pred,
                "point_signed_pred": point_signed_pred,
                "point_abs_pred": point_abs_pred,
                "rescan_hint": np.array(rescan_hint),
                "rescan_reason": np.array(rescan_reason),
                "shap_weighted_x": np.float32(shap_scores["weighted_x"]),
                "shap_weighted_y": np.float32(shap_scores["weighted_y"]),
                "shap_front": np.float32(shap_scores["front"]),
                "shap_back": np.float32(shap_scores["back"]),
                "shap_left": np.float32(shap_scores["left"]),
                "shap_right": np.float32(shap_scores["right"]),
                "shap_centre": np.float32(shap_scores["centre"]),
            }

            if expected_idx is not None and shap_exp_flat is not None:
                save_dict.update(
                    {
                        "expected_index": np.int32(expected_idx),
                        "shap_exp_flat": shap_exp_flat,
                        "pts_shap_exp": pts_shap_exp,
                        "point_signed_exp": point_signed_exp,
                        "point_abs_exp": point_abs_exp,
                    }
                )

            np.savez_compressed(out_path, **save_dict)

            top_idx = np.argsort(point_abs_pred)[::-1][:5]
            top_points_text = ", ".join(str(int(i)) for i in top_idx.tolist())

            xai_note = (
                f"SHAP saved. Strongest sampled points: {top_points_text}. "
                f"Suggested rescan: {rescan_hint}."
            )

            completed_public = dict(base_public_payload)
            completed_public["match_ok"] = bool(final_match_ok)
            completed_public["raw_match_ok"] = bool(raw_match_ok)
            completed_public["raw_predicted_region"] = raw_predicted_region
            completed_public["expected_probability"] = expected_prob
            completed_public["predicted_probability"] = predicted_prob
            completed_public["prob_margin_vs_expected"] = prob_margin_vs_expected
            completed_public["shap_overlap"] = float(shap_overlap)
            completed_public["same_column_confusion"] = bool(same_column_confusion)
            completed_public["adjacent_row_confusion"] = bool(adjacent_row_confusion)
            completed_public["nav_recommendation"] = base_public_payload.get("nav_recommendation", "hold")
            completed_public["rescan_hint"] = rescan_hint
            completed_public["rescan_reason"] = rescan_reason
            completed_public["shap_direction_scores"] = shap_scores
            completed_public["xai_note"] = xai_note
            completed_public["xai_status"] = "completed"
            completed_public["analysis_done"] = True
            self.publish_result(completed_public)

            self.publish_xai_status_image(
                waypoint_name=waypoint_name,
                expected_region=expected_region,
                predicted_region=completed_public["predicted_region"],
                confidence=float(completed_public["confidence"]),
                reason=completed_public["reason"],
                xai_note=xai_note,
                xai_status="completed",
            )

            self.get_logger().info(
                f"[XAI] saved={out_path} pred={predicted_class} expected={expected_region} "
                f"top_points={top_idx.tolist()} rescan_hint={rescan_hint}"
            )

        except Exception as e:
            err_text = self.explain_shap_exception(e)

            failed_public = dict(base_public_payload)
            failed_public["xai_note"] = err_text
            failed_public["xai_status"] = "failed"
            failed_public["analysis_done"] = True
            self.publish_result(failed_public)

            self.publish_xai_status_image(
                waypoint_name=waypoint_name,
                expected_region=expected_region,
                predicted_region=failed_public["predicted_region"],
                confidence=float(failed_public["confidence"]),
                reason=failed_public["reason"],
                xai_note=err_text,
                xai_status="failed",
            )

            self.get_logger().warn(f"XAI failed for {waypoint_name}: {e}")
        finally:
            with self.xai_state_lock:
                self.xai_busy = False

    def run_real_inference(
        self,
        cloud_msg: PointCloud2,
        expected_region: str,
    ) -> Dict[str, Any]:
        with self.pose_lock:
            pose_msg = copy.deepcopy(self.latest_pose_msg)
            pose_stamp = self.latest_pose_stamp

        if pose_msg is None or pose_stamp is None:
            raise NeedRetryError("No live pose received yet")

        cloud_t = stamp_to_float(cloud_msg.header.stamp)
        pose_t = stamp_to_float(pose_stamp)
        pose_age = abs(cloud_t - pose_t)
        if self.max_pose_age_sec >= 0.0 and pose_age > self.max_pose_age_sec:
            raise NeedRetryError(f"Pose too old for inference: age={pose_age:.3f}s")

        xyz_raw = read_points_fast(cloud_msg)
        if xyz_raw.shape[0] == 0:
            raise NeedRetryError("Empty cloud after reading points")

        self.log_cloud_bounds(xyz_raw, f"RAW {expected_region}")

        T = posemsg_to_T(pose_msg)
        pts = transform_pts(xyz_raw, T)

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

        xyz_aligned = np.asarray(pcd_full.points)
        if xyz_aligned.shape[0] == 0:
            raise NeedRetryError("No points left after voxel downsample")

        self.log_cloud_bounds(xyz_aligned, f"ALIGNED {expected_region}")

        xyz_cropped, crop_region_used = self.crop_expected_region(xyz_aligned, pcd_full, expected_region)
        xyz_clustered = self.keep_largest_cluster(xyz_cropped)

        min_needed = self.crop_min_points_for_region(expected_region)
        if xyz_clustered.shape[0] < min_needed:
            raise NeedRetryError(
                f"Clustered crop too small for {expected_region} "
                f"({xyz_clustered.shape[0]} pts < {min_needed})"
            )

        cropped_extents = self.compute_extents(xyz_cropped)
        clustered_extents = self.compute_extents(xyz_clustered)

        pts_t, centroid_t, scale_t, prep_debug = self.preprocess_points(xyz_clustered)

        sampled_extents = self.compute_extents(prep_debug["xyz_sampled"])
        norm_extents = self.compute_extents(prep_debug["xyz_norm"])

        with torch.no_grad():
            logits = self.model(pts_t, centroid_t, scale_t)
            logits_np = logits[0].detach().cpu().numpy().astype(np.float32)
            probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)

        global_pred_idx = int(np.argmax(probs))
        global_pred_label = self.labels[global_pred_idx]
        global_confidence = float(probs[global_pred_idx])

        pred_idx = global_pred_idx
        pred_label = global_pred_label
        confidence = global_confidence

        top3_idx = np.argsort(probs)[::-1][:3].tolist()
        top5_idx = np.argsort(probs)[::-1][:5].tolist()

        top3 = [
            {"label": self.labels[int(i)], "score": float(probs[int(i)]), "index": int(i)}
            for i in top3_idx
        ]
        top5 = [
            {"label": self.labels[int(i)], "score": float(probs[int(i)]), "index": int(i)}
            for i in top5_idx
        ]

        observed_x_length_m, observed_diameter_m = self.estimate_observed_hole_geometry(
            xyz_clustered=xyz_clustered,
            region_name=expected_region,
        )

        expected_diameter_m = self.expected_hole_diameter(expected_region)
        predicted_diameter_m = self.expected_hole_diameter(pred_label)

        expected_x_length_m = self.expected_hole_x_length(expected_region)
        predicted_x_length_m = self.expected_hole_x_length(pred_label)

        expected_prob_raw = (
            float(probs[self.label_to_id[expected_region]])
            if expected_region in self.label_to_id else None
        )
        predicted_prob_raw = float(probs[pred_idx]) if 0 <= pred_idx < len(probs) else None

        diameter_score_expected = self.diameter_score(
            observed_diameter_m=observed_diameter_m,
            region_name=expected_region,
        )
        diameter_score_predicted = self.diameter_score(
            observed_diameter_m=observed_diameter_m,
            region_name=pred_label,
        )

        length_score_expected = self.length_score(
            observed_length_m=observed_x_length_m,
            region_name=expected_region,
        )
        length_score_predicted = self.length_score(
            observed_length_m=observed_x_length_m,
            region_name=pred_label,
        )

        combined_score_expected = self.combined_region_score(
            raw_model_prob=expected_prob_raw,
            observed_length_m=observed_x_length_m,
            observed_diameter_m=observed_diameter_m,
            region_name=expected_region,
        )
        combined_score_predicted = self.combined_region_score(
            raw_model_prob=predicted_prob_raw,
            observed_length_m=observed_x_length_m,
            observed_diameter_m=observed_diameter_m,
            region_name=pred_label,
        )

        geometry_prefers_expected = bool(
            expected_region.startswith("Hole_")
            and pred_label.startswith("Hole_")
            and expected_region != pred_label
            and combined_score_expected > (combined_score_predicted + 0.03)
        )

        debug = {
            "xyz_raw": xyz_raw.astype(np.float32),
            "xyz_aligned": xyz_aligned.astype(np.float32),
            "xyz_cropped": xyz_cropped.astype(np.float32),
            "xyz_clustered": xyz_clustered.astype(np.float32),
            "xyz_sampled": prep_debug["xyz_sampled"],
            "xyz_norm": prep_debug["xyz_norm"],
            "cropped_extents": cropped_extents,
            "clustered_extents": clustered_extents,
            "sampled_extents": sampled_extents,
            "norm_extents": norm_extents,
            "centroid_raw": prep_debug["centroid_raw"],
            "centroid_model": prep_debug["centroid_model"],
            "scale_raw": prep_debug["scale_raw"],
            "scale_model": prep_debug["scale_model"],
            "logits": logits_np,
            "probs": probs,
            "pred_idx": pred_idx,
            "pred_label": pred_label,
            "global_pred_idx": global_pred_idx,
            "global_pred_label": global_pred_label,
            "global_confidence": global_confidence,
            "family_confidence": global_confidence,
            "override_to_expected": False,
            "width_guard_info": {},
            "y_guard_info": {},
            "observed_diameter_m": observed_diameter_m,
            "expected_diameter_m": expected_diameter_m,
            "predicted_diameter_m": predicted_diameter_m,
            "observed_x_length_m": observed_x_length_m,
            "expected_x_length_m": expected_x_length_m,
            "predicted_x_length_m": predicted_x_length_m,
            "expected_prob_raw": expected_prob_raw,
            "predicted_prob_raw": predicted_prob_raw,
            "diameter_score_expected": diameter_score_expected,
            "diameter_score_predicted": diameter_score_predicted,
            "length_score_expected": length_score_expected,
            "length_score_predicted": length_score_predicted,
            "combined_score_expected": combined_score_expected,
            "combined_score_predicted": combined_score_predicted,
            "geometry_prefers_expected": geometry_prefers_expected,
        }

        return {
            "predicted_class": pred_label,
            "predicted_index": pred_idx,
            "confidence": confidence,
            "top3": top3,
            "top5": top5,
            "crop_region_used": crop_region_used,
            "debug": debug,
        }

    def timer_callback(self):
        if not self.should_infer():
            return

        status = self.current_status
        cloud = self.latest_cloud
        now_sec = self.now_sec()

        waypoint_name = status.get("waypoint_name", "Unknown")
        expected_region = self.extract_expected_region()
        waypoint_uid = str(status.get("waypoint_uid", f"{waypoint_name}:{expected_region}"))
        waypoint_bag = str(status.get("bag_name", ""))

        try:
            inference = self.run_real_inference(
                cloud_msg=cloud,
                expected_region=expected_region,
            )
        except NeedRetryError as e:
            self.get_logger().warn(
                f"Waiting to classify at {waypoint_name}: {e}",
                throttle_duration_sec=1.0,
            )
            return
        except Exception as e:
            self.get_logger().error(f"Inference failed at {waypoint_name}: {e}")
            return

        saved_ok = self.save_debug_artifacts(
            waypoint_name=waypoint_name,
            expected_region=expected_region,
            inference=inference,
            debug=inference["debug"],
            cloud_msg=cloud,
        )

        if saved_ok:
            if self.saved_samples_waypoint_uid != waypoint_uid:
                self.saved_samples_waypoint_uid = waypoint_uid
                self.saved_samples_this_waypoint = 0

            if self.saved_samples_this_waypoint < self.max_saved_samples_per_waypoint:
                self.saved_samples_this_waypoint += 1

        predicted_region = inference["predicted_class"]
        confidence = float(inference["confidence"])

        self._last_inferred_waypoint = waypoint_uid
        self.last_inferred_time_sec = now_sec
        self._first_waypoint_done = True

        raw_predicted_region = str(inference["debug"]["global_pred_label"])

        reason = self.build_reason_text(
            expected_region=expected_region,
            predicted_region=predicted_region,
            confidence=confidence,
            override_to_expected=False,
        )

        xai_note = self.build_xai_note(
            expected_region=expected_region,
            predicted_region=predicted_region,
            confidence=confidence,
            override_to_expected=False,
            raw_predicted_region=raw_predicted_region,
        )

        top_k = [
            {
                "region": item["label"],
                "confidence": float(item["score"]),
            }
            for item in inference["top5"]
        ]

        internal_result = {
            "waypoint_name": waypoint_name,
            "waypoint_uid": waypoint_uid,
            "bag_name": waypoint_bag,
            "expected_region": expected_region,
            "predicted_region": predicted_region,
            "confidence": confidence,
            "predicted_index": inference["predicted_index"],
            "raw_predicted_region": raw_predicted_region,
            "override_to_expected": False,
            "cloud_stamp_sec": int(cloud.header.stamp.sec),
            "cloud_stamp_nanosec": int(cloud.header.stamp.nanosec),
        }

        xai_needed = self.should_run_xai(internal_result)

        if xai_needed:
            initial_xai_status = "running"
            initial_xai_note = "SHAP running..."
            initial_analysis_done = False
        else:
            initial_xai_status = "disabled" if not self.enable_xai else "completed"
            initial_xai_note = xai_note
            initial_analysis_done = True

        public_result = self.make_public_result(
            waypoint_name=waypoint_name,
            expected_region=expected_region,
            predicted_region=predicted_region,
            confidence=confidence,
            reason=reason,
            xai_note=initial_xai_note,
            xai_status=initial_xai_status,
            analysis_done=initial_analysis_done,
            top_k=top_k,
        )

        public_result["waypoint_uid"] = waypoint_uid
        public_result["bag_name"] = waypoint_bag

        raw_match_ok = bool(raw_predicted_region == expected_region)
        final_match_ok = bool(predicted_region == expected_region)

        expected_prob_raw = inference["debug"].get("expected_prob_raw", None)
        predicted_prob_raw = inference["debug"].get("predicted_prob_raw", None)

        observed_diameter_m = inference["debug"].get("observed_diameter_m", None)
        expected_diameter_m = inference["debug"].get("expected_diameter_m", None)
        predicted_diameter_m = inference["debug"].get("predicted_diameter_m", None)

        observed_x_length_m = inference["debug"].get("observed_x_length_m", None)
        expected_x_length_m = inference["debug"].get("expected_x_length_m", None)
        predicted_x_length_m = inference["debug"].get("predicted_x_length_m", None)

        diameter_score_expected = inference["debug"].get("diameter_score_expected", 0.0)
        diameter_score_predicted = inference["debug"].get("diameter_score_predicted", 0.0)
        length_score_expected = inference["debug"].get("length_score_expected", 0.0)
        length_score_predicted = inference["debug"].get("length_score_predicted", 0.0)

        combined_score_expected = inference["debug"].get("combined_score_expected", 0.0)
        combined_score_predicted = inference["debug"].get("combined_score_predicted", 0.0)
        geometry_prefers_expected = bool(inference["debug"].get("geometry_prefers_expected", False))

        public_result["match_ok"] = final_match_ok
        public_result["raw_match_ok"] = raw_match_ok
        public_result["raw_predicted_region"] = raw_predicted_region

        public_result["expected_probability"] = expected_prob_raw
        public_result["predicted_probability"] = predicted_prob_raw
        public_result["prob_margin_vs_expected"] = (
            None if expected_prob_raw is None or predicted_prob_raw is None
            else float(predicted_prob_raw - expected_prob_raw)
        )

        public_result["shap_overlap"] = None
        public_result["same_column_confusion"] = False
        public_result["adjacent_row_confusion"] = False

        public_result["observed_diameter_m"] = observed_diameter_m
        public_result["expected_diameter_m"] = expected_diameter_m
        public_result["predicted_diameter_m"] = predicted_diameter_m

        public_result["observed_x_length_m"] = observed_x_length_m
        public_result["expected_x_length_m"] = expected_x_length_m
        public_result["predicted_x_length_m"] = predicted_x_length_m

        public_result["diameter_score_expected"] = float(diameter_score_expected)
        public_result["diameter_score_predicted"] = float(diameter_score_predicted)
        public_result["length_score_expected"] = float(length_score_expected)
        public_result["length_score_predicted"] = float(length_score_predicted)

        public_result["combined_score_expected"] = float(combined_score_expected)
        public_result["combined_score_predicted"] = float(combined_score_predicted)
        public_result["geometry_prefers_expected"] = bool(geometry_prefers_expected)
        public_result["saved_samples_this_waypoint"] = int(self.saved_samples_this_waypoint)
        public_result["min_saved_samples_required"] = 0
        public_result["rescan_hint"] = "none"
        public_result["rescan_reason"] = ""
        public_result["shap_direction_scores"] = {}

        if final_match_ok and predicted_prob_raw is not None and float(predicted_prob_raw) >= self.min_accept_confidence:
            public_result["nav_recommendation"] = "accept"
        elif expected_region.startswith("Hole_") and not final_match_ok:
            public_result["nav_recommendation"] = "rescan"
        else:
            public_result["nav_recommendation"] = "hold"

        self.publish_result(public_result)
        self.publish_xai_status_image(
            waypoint_name=waypoint_name,
            expected_region=expected_region,
            predicted_region=predicted_region,
            confidence=confidence,
            reason=reason,
            xai_note=public_result["xai_note"],
            xai_status=public_result["xai_status"],
        )

        self.get_logger().info(
            f"[INSPECTION] waypoint={waypoint_name} uid={waypoint_uid} "
            f"expected={expected_region} "
            f"predicted={predicted_region} (raw={raw_predicted_region}) "
            f"confidence={confidence:.3f} raw_pred_prob={predicted_prob_raw} "
            f"xai_status={public_result['xai_status']} "
            f"analysis_done={public_result['analysis_done']}"
        )

        if xai_needed:
            self.launch_xai_job(
                waypoint_name=waypoint_name,
                expected_region=expected_region,
                internal_result=internal_result,
                public_result=public_result,
                inference=inference,
            )


def main(args=None):
    rclpy.init(args=args)
    node = InspectionClassifierNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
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

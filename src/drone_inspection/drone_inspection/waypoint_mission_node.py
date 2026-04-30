#!/usr/bin/env python3
import ast
import math
import random
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from cv_bridge import CvBridge

try:
    from gazebo_msgs.srv import SetEntityState
    from gazebo_msgs.msg import EntityState
    GAZEBO_AVAILABLE = True
except Exception:
    GAZEBO_AVAILABLE = False


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    half = yaw * 0.5
    z = math.sin(half)
    w = math.cos(half)
    return 0.0, 0.0, z, w


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


@dataclass
class Waypoint:
    bag: str
    name: str
    kind: str
    expected_region: str
    x: float
    y: float
    z: float
    yaw_deg: float

    @property
    def yaw_rad(self) -> float:
        return math.radians(self.yaw_deg)

    @property
    def uid(self) -> str:
        return f"{self.bag}:{self.name}:{self.expected_region}"


def make_prefixed_waypoints(bag_name: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for item in items:
        new_item = dict(item)
        new_item["bag"] = bag_name
        out.append(new_item)
    return out


bag1 = make_prefixed_waypoints("BAG1", [
    {"name": "WP_HOLE_17",   "x": -0.05,     "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_17"},
    {"name": "WP_SECTION_4", "x": -1.93089,  "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Section_4"},
    {"name": "WP_HOLE_13",   "x": -6.93089,  "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_13"},
    {"name": "WP_SECTION_3", "x": -7.93089,  "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Section_3"},
    {"name": "WP_HOLE_9",    "x": -12.93089, "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_9"},
    {"name": "WP_SECTION_2", "x": -13.93089, "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Section_2"},
    {"name": "WP_HOLE_5",    "x": -18.93089, "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_5"},
    {"name": "WP_SECTION_1", "x": -19.93089, "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Section_1"},
    {"name": "WP_HOLE_1",    "x": -24.93089, "y": -9.35, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_1"},
])

bag2 = make_prefixed_waypoints("BAG2", [
    {"name": "WP_HOLE_18",   "x": -0.05,     "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_18"},
    {"name": "WP_SECTION_4", "x": -1.93089,  "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Section_4"},
    {"name": "WP_HOLE_14",   "x": -6.93089,  "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_14"},
    {"name": "WP_SECTION_3", "x": -7.93089,  "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Section_3"},
    {"name": "WP_HOLE_10",   "x": -12.93089, "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_10"},
    {"name": "WP_SECTION_2", "x": -13.93089, "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Section_2"},
    {"name": "WP_HOLE_6",    "x": -18.93089, "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_6"},
    {"name": "WP_SECTION_1", "x": -19.93089, "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Section_1"},
    {"name": "WP_HOLE_2",    "x": -24.93089, "y": -6.90, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_2"},
])

bag3 = make_prefixed_waypoints("BAG3", [
    {"name": "WP_HOLE_19",   "x": -0.05,     "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_19"},
    {"name": "WP_SECTION_4", "x": -1.93089,  "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Section_4"},
    {"name": "WP_HOLE_15",   "x": -6.93089,  "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_15"},
    {"name": "WP_SECTION_3", "x": -7.93089,  "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Section_3"},
    {"name": "WP_HOLE_11",   "x": -12.93089, "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_11"},
    {"name": "WP_SECTION_2", "x": -13.93089, "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Section_2"},
    {"name": "WP_HOLE_7",    "x": -18.93089, "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_7"},
    {"name": "WP_SECTION_1", "x": -19.93089, "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Section_1"},
    {"name": "WP_HOLE_3",    "x": -24.93089, "y": -4.15, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_3"},
])

bag4 = make_prefixed_waypoints("BAG4", [
    {"name": "WP_HOLE_20",   "x": -0.05,     "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_20"},
    {"name": "WP_SECTION_4", "x": -1.93089,  "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Section_4"},
    {"name": "WP_HOLE_16",   "x": -6.93089,  "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_16"},
    {"name": "WP_SECTION_3", "x": -7.93089,  "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Section_3"},
    {"name": "WP_HOLE_12",   "x": -12.93089, "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_12"},
    {"name": "WP_SECTION_2", "x": -13.93089, "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Section_2"},
    {"name": "WP_HOLE_8",    "x": -18.93089, "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_8"},
    {"name": "WP_SECTION_1", "x": -19.93089, "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Section_1"},
    {"name": "WP_HOLE_4",    "x": -24.93089, "y": -1.75, "z": 4.0, "yaw": 0.0, "expected_region": "Hole_4"},
])

DEFAULT_MISSION_LIBRARY = {
    "BAG1": bag1,
    "BAG2": bag2,
    "BAG3": bag3,
    "BAG4": bag4,
}


class WaypointMissionNode(Node):
    def __init__(self):
        super().__init__("waypoint_mission_node")

        self.declare_parameter("odom_topic", "/drone/odom")
        self.declare_parameter("target_pose_topic", "/mission/target_pose")
        self.declare_parameter("camera_topic", "/drone/inspection_camera/image_raw")
        self.declare_parameter("camera_info_topic", "/drone/inspection_camera/camera_info")
        self.declare_parameter("prediction_topic", "/inspection/prediction")
        self.declare_parameter("xai_image_topic", "/inspection/xai_image")

        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("target_republish_period_sec", 0.5)
        self.declare_parameter("arrival_pos_tolerance", 0.18)
        self.declare_parameter("arrival_yaw_tolerance_deg", 10.0)
        self.declare_parameter("hole_hover_time_sec", 4.0)
        self.declare_parameter("section_hover_time_sec", 3.0)

        self.declare_parameter("require_fresh_prediction", True)
        self.declare_parameter("require_fresh_xai", True)
        self.declare_parameter("min_fresh_xai_age_sec", 0.25)
        self.declare_parameter("max_wait_for_fresh_outputs_sec", 12.0)
        self.declare_parameter("collection_mode", False)
        self.declare_parameter("min_saved_samples_hole", 5)
        self.declare_parameter("min_saved_samples_section", 3)
        self.declare_parameter("max_collection_wait_sec", 20.0)

        self.declare_parameter("require_prediction_match", True)
        self.declare_parameter("require_xai_completed_for_accept", True)
        self.declare_parameter("min_accept_confidence", 0.90)
        self.declare_parameter("max_allowed_shap_overlap", 0.40)
        self.declare_parameter("advance_on_unresolved_timeout", True)

        self.declare_parameter("required_consecutive_accepts", 2)
        self.declare_parameter("max_prediction_history", 10)

        self.declare_parameter("enable_rescan_recovery", True)
        self.declare_parameter("force_rescan_on_mismatch", True)
        self.declare_parameter("rescan_radius_m", 0.30)
        self.declare_parameter("rescan_hover_time_sec", 1.2)
        self.declare_parameter("rescan_required_votes", 3)
        self.declare_parameter("max_rescan_views", 9)
        self.declare_parameter("max_rescan_cycles_per_waypoint", 1)
        self.declare_parameter("rescan_score_margin", 0.03)
        self.declare_parameter("rescan_diameter_tolerance_m", 0.12)
        self.declare_parameter("rescan_length_tolerance_m", 0.25)

        self.declare_parameter("mission_set", "all")
        self.declare_parameter("randomize_mission", False)
        self.declare_parameter("use_fixed_bag_order", True)
        self.declare_parameter("bag_execution_order", ["BAG2", "BAG4", "BAG3", "BAG1"])

        self.declare_parameter("teleport_to_first_waypoint", True)
        self.declare_parameter("teleport_entity_name", "drone")
        self.declare_parameter("teleport_service_name", "/gazebo/set_entity_state")
        self.declare_parameter("teleport_reference_frame", "world")
        self.declare_parameter("teleport_settle_sec", 1.0)

        self.declare_parameter("overlay_enabled", True)
        self.declare_parameter("display_window_enabled", True)
        self.declare_parameter("display_window_name", "Mission + XAI View")
        self.declare_parameter("render_width", 1900)
        self.declare_parameter("render_height", 1050)

        self.odom_topic = str(self.get_parameter("odom_topic").value)
        self.target_pose_topic = str(self.get_parameter("target_pose_topic").value)
        self.camera_topic = str(self.get_parameter("camera_topic").value)
        self.camera_info_topic = str(self.get_parameter("camera_info_topic").value)
        self.prediction_topic = str(self.get_parameter("prediction_topic").value)
        self.xai_image_topic = str(self.get_parameter("xai_image_topic").value)

        self.control_rate_hz = float(self.get_parameter("control_rate_hz").value)
        self.target_republish_period_sec = float(self.get_parameter("target_republish_period_sec").value)
        self.arrival_pos_tolerance = float(self.get_parameter("arrival_pos_tolerance").value)
        self.arrival_yaw_tolerance_deg = float(self.get_parameter("arrival_yaw_tolerance_deg").value)
        self.hole_hover_time_sec = float(self.get_parameter("hole_hover_time_sec").value)
        self.section_hover_time_sec = float(self.get_parameter("section_hover_time_sec").value)

        self.require_fresh_prediction = bool(self.get_parameter("require_fresh_prediction").value)
        self.require_fresh_xai = bool(self.get_parameter("require_fresh_xai").value)
        self.min_fresh_xai_age_sec = float(self.get_parameter("min_fresh_xai_age_sec").value)
        self.max_wait_for_fresh_outputs_sec = float(self.get_parameter("max_wait_for_fresh_outputs_sec").value)
        self.collection_mode = bool(self.get_parameter("collection_mode").value)
        self.min_saved_samples_hole = int(self.get_parameter("min_saved_samples_hole").value)
        self.min_saved_samples_section = int(self.get_parameter("min_saved_samples_section").value)
        self.max_collection_wait_sec = float(self.get_parameter("max_collection_wait_sec").value)

        self.require_prediction_match = bool(self.get_parameter("require_prediction_match").value)
        self.require_xai_completed_for_accept = bool(
            self.get_parameter("require_xai_completed_for_accept").value
        )
        self.min_accept_confidence = float(self.get_parameter("min_accept_confidence").value)
        self.max_allowed_shap_overlap = float(self.get_parameter("max_allowed_shap_overlap").value)
        self.advance_on_unresolved_timeout = bool(
            self.get_parameter("advance_on_unresolved_timeout").value
        )

        self.required_consecutive_accepts = int(
            self.get_parameter("required_consecutive_accepts").value
        )
        self.max_prediction_history = int(
            self.get_parameter("max_prediction_history").value
        )

        self.enable_rescan_recovery = bool(
            self.get_parameter("enable_rescan_recovery").value
        )
        self.force_rescan_on_mismatch = bool(
            self.get_parameter("force_rescan_on_mismatch").value
        )
        self.rescan_radius_m = float(self.get_parameter("rescan_radius_m").value)
        self.rescan_hover_time_sec = float(
            self.get_parameter("rescan_hover_time_sec").value
        )
        self.rescan_required_votes = int(
            self.get_parameter("rescan_required_votes").value
        )
        self.max_rescan_views = int(
            self.get_parameter("max_rescan_views").value
        )
        self.max_rescan_cycles_per_waypoint = int(
            self.get_parameter("max_rescan_cycles_per_waypoint").value
        )
        self.rescan_score_margin = float(
            self.get_parameter("rescan_score_margin").value
        )
        self.rescan_diameter_tolerance_m = float(
            self.get_parameter("rescan_diameter_tolerance_m").value
        )
        self.rescan_length_tolerance_m = float(
            self.get_parameter("rescan_length_tolerance_m").value
        )

        self.mission_set = self.get_parameter("mission_set").value
        self.randomize_mission = bool(self.get_parameter("randomize_mission").value)
        self.use_fixed_bag_order = bool(self.get_parameter("use_fixed_bag_order").value)

        raw_bag_execution_order = self.get_parameter("bag_execution_order").value
        if isinstance(raw_bag_execution_order, (list, tuple)):
            self.bag_execution_order = [str(x) for x in raw_bag_execution_order]
        else:
            self.bag_execution_order = self.parse_name_list_param(raw_bag_execution_order)

        self.teleport_to_first_waypoint = bool(self.get_parameter("teleport_to_first_waypoint").value)
        self.teleport_entity_name = str(self.get_parameter("teleport_entity_name").value)
        self.teleport_service_name = str(self.get_parameter("teleport_service_name").value)
        self.teleport_reference_frame = str(self.get_parameter("teleport_reference_frame").value)
        self.teleport_settle_sec = float(self.get_parameter("teleport_settle_sec").value)

        self.overlay_enabled = bool(self.get_parameter("overlay_enabled").value)
        self.display_window_enabled = bool(self.get_parameter("display_window_enabled").value)
        self.display_window_name = str(self.get_parameter("display_window_name").value)
        self.render_width = int(self.get_parameter("render_width").value)
        self.render_height = int(self.get_parameter("render_height").value)

        self.bridge = CvBridge()

        self.current_odom: Optional[Odometry] = None
        self.latest_camera_image: Optional[np.ndarray] = None
        self.latest_xai_image: Optional[np.ndarray] = None
        self.latest_prediction_text: Optional[str] = None
        self.latest_prediction_data: Optional[Dict[str, Any]] = None
        self.latest_completed_prediction_data: Optional[Dict[str, Any]] = None
        self.prediction_history: List[Dict[str, Any]] = []

        self.latest_camera_rx_sec: float = 0.0
        self.latest_xai_rx_sec: float = 0.0
        self.latest_prediction_rx_sec: float = 0.0
        self.latest_completed_prediction_rx_sec: float = 0.0

        self.current_waypoint_index: int = -1
        self.current_waypoint: Optional[Waypoint] = None
        self.current_waypoint_start_sec: float = 0.0
        self.active_target_start_sec: float = 0.0
        self.entered_tolerance_since_sec: Optional[float] = None
        self.last_target_publish_sec: float = 0.0

        self.mission_started = False
        self.mission_finished = False
        self.teleport_done = False
        self.teleport_settle_until_sec = 0.0

        self.in_rescan_mode: bool = False
        self.rescan_plan: List[Tuple[float, float, float, float]] = []
        self.rescan_view_index: int = 0
        self.rescan_results: List[Dict[str, Any]] = []
        self.rescan_cycle_count: int = 0

        self.last_log_times: Dict[str, float] = {}

        self.target_pub = self.create_publisher(PoseStamped, self.target_pose_topic, 10)
        self.status_pub = self.create_publisher(String, "/mission/status", 10)

        self.create_subscription(Odometry, self.odom_topic, self.odom_callback, 10)
        self.create_subscription(Image, self.camera_topic, self.camera_callback, 10)
        self.create_subscription(CameraInfo, self.camera_info_topic, self.camera_info_callback, 10)
        self.create_subscription(String, self.prediction_topic, self.prediction_callback, 10)
        self.create_subscription(Image, self.xai_image_topic, self.xai_image_callback, 10)

        self.teleport_client = None
        if self.teleport_to_first_waypoint and GAZEBO_AVAILABLE:
            self.teleport_client = self.create_client(SetEntityState, self.teleport_service_name)

        self.mission_library = self.load_mission_library()
        self.sequence = self.build_sequence(self.mission_library)

        if not self.sequence:
            raise RuntimeError("Mission sequence is empty.")

        self.timer = self.create_timer(1.0 / self.control_rate_hz, self.control_loop)

        self.get_logger().info("Waypoint mission node started")
        self.get_logger().info(f"Mission length: {len(self.sequence)} waypoints")
        self.get_logger().info(
            f"Stability gate: required_consecutive_accepts={self.required_consecutive_accepts}, "
            f"max_prediction_history={self.max_prediction_history}"
        )
        self.get_logger().info(
            f"Rescan recovery: enabled={self.enable_rescan_recovery}, "
            f"force_on_mismatch={self.force_rescan_on_mismatch}, "
            f"radius={self.rescan_radius_m:.2f} m, hover={self.rescan_hover_time_sec:.2f} s, "
            f"votes={self.rescan_required_votes}, max_views={self.max_rescan_views}, "
            f"max_cycles={self.max_rescan_cycles_per_waypoint}"
        )
        self.get_logger().info(f"Bag execution order: {self.bag_execution_order}")

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def log_throttled(self, key: str, msg: str, period_sec: float = 1.0):
        now = self.now_sec()
        last = self.last_log_times.get(key, -1e18)
        if now - last >= period_sec:
            self.get_logger().info(msg)
            self.last_log_times[key] = now

    def parse_name_list_param(self, value: Any) -> List[str]:
        if isinstance(value, (list, tuple)):
            return [str(v).strip() for v in value if str(v).strip()]

        text = str(value).strip()
        if not text:
            return []

        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except Exception:
            pass

        text = text.strip("[]")
        if not text:
            return []

        out = []
        for part in text.split(","):
            part = part.strip().strip("'").strip('"')
            if part:
                out.append(part)
        return out

    def prediction_matches_current_waypoint(self) -> bool:
        if self.latest_prediction_data is None or self.current_waypoint is None:
            return False

        msg_wp = str(self.latest_prediction_data.get("waypoint_name", ""))
        msg_expected = str(self.latest_prediction_data.get("expected_region", ""))

        return (
            msg_wp == self.current_waypoint.name and
            msg_expected == self.current_waypoint.expected_region
        )

    def latest_nav_recommendation(self) -> str:
        if self.latest_prediction_data is None:
            return ""
        return str(self.latest_prediction_data.get("nav_recommendation", ""))

    def latest_rescan_hint(self) -> str:
        d = self.get_current_decision_data()
        if d is None:
            return ""
        return str(d.get("rescan_hint", "")).strip().lower()

    def current_completed_prediction_is_mismatch(self) -> bool:
        if self.current_waypoint is None:
            return False

        d = self.get_current_decision_data()
        if d is None:
            return False

        predicted = str(d.get("predicted_region", "")).strip()
        expected = str(self.current_waypoint.expected_region).strip()
        return bool(predicted) and predicted != expected

    def get_live_prediction_for_current_waypoint(self) -> Optional[Dict[str, Any]]:
        if self.current_waypoint is None:
            return None

        d = self.latest_prediction_data
        if d is None:
            return None

        if str(d.get("waypoint_name", "")) != self.current_waypoint.name:
            return None
        if str(d.get("expected_region", "")) != self.current_waypoint.expected_region:
            return None
        if self.latest_prediction_rx_sec < self.active_target_start_sec:
            return None

        return d

    def should_trigger_rescan(self) -> Tuple[bool, str]:
        if not self.enable_rescan_recovery:
            return False, "rescan disabled"

        if self.current_waypoint is None:
            return False, "no active waypoint"

        if self.in_rescan_mode:
            return False, "already in rescan mode"

        if self.rescan_cycle_count >= self.max_rescan_cycles_per_waypoint:
            return False, "rescan limit reached"

        expected = str(self.current_waypoint.expected_region).strip()

        completed = self.get_current_decision_data()
        live = self.get_live_prediction_for_current_waypoint()

        d = completed if completed is not None else live
        if d is None:
            return False, "no decision yet"

        nav = str(d.get("nav_recommendation", "")).strip()
        predicted = str(d.get("predicted_region", "")).strip()

        if nav == "rescan":
            src = "completed" if completed is not None else "live"
            return True, f"{src} nav_recommendation=rescan"

        if self.force_rescan_on_mismatch and predicted and predicted != expected:
            src = "completed" if completed is not None else "live"
            return True, f"{src} prediction mismatch ({predicted} != {expected})"

        return False, "no rescan trigger"

    def finish_rescan_success(self, decision: Optional[Dict[str, Any]] = None):
        if self.current_waypoint is None:
            return

        predicted = ""
        confidence_value = 0.0
        if decision is not None:
            predicted = str(decision.get("predicted_region", "")).strip()
            confidence_value = float(
                decision.get("predicted_probability", decision.get("confidence", 0.0)) or 0.0
            )

        expected = self.current_waypoint.expected_region
        view_num = self.rescan_view_index + 1
        total_views = len(self.rescan_plan)

        self.get_logger().info(
            f"Rescan succeeded early at {expected}: predicted={predicted} "
            f"confidence={confidence_value:.3f} on view {view_num}/{total_views}. "
            f"Advancing mission immediately."
        )

        self.in_rescan_mode = False
        self.rescan_plan = []
        self.rescan_view_index = 0
        self.rescan_results = []
        self.entered_tolerance_since_sec = None

        self.start_waypoint(self.current_waypoint_index + 1)

    def required_saved_samples(self, wp: Optional[Waypoint] = None) -> int:
        if wp is None:
            wp = self.current_waypoint
        if wp is None:
            return 0
        return self.min_saved_samples_section if wp.kind == "section" else self.min_saved_samples_hole

    def latest_saved_samples_count(self) -> int:
        if self.latest_prediction_data is None or self.current_waypoint is None:
            return 0

        msg_wp = str(self.latest_prediction_data.get("waypoint_name", ""))
        msg_expected = str(self.latest_prediction_data.get("expected_region", ""))

        if msg_wp != self.current_waypoint.name:
            return 0
        if msg_expected != self.current_waypoint.expected_region:
            return 0

        try:
            return int(self.latest_prediction_data.get("saved_samples_this_waypoint", 0))
        except Exception:
            return 0

    def current_target_values(self) -> Tuple[float, float, float, float]:
        if (
            self.in_rescan_mode and
            self.rescan_plan and
            0 <= self.rescan_view_index < len(self.rescan_plan)
        ):
            return self.rescan_plan[self.rescan_view_index]

        if self.current_waypoint is None:
            return 0.0, 0.0, 0.0, 0.0

        return (
            self.current_waypoint.x,
            self.current_waypoint.y,
            self.current_waypoint.z,
            self.current_waypoint.yaw_rad,
        )

    def build_rescan_plan(self, wp: Waypoint) -> List[Tuple[float, float, float, float]]:
        r = max(0.60, self.rescan_radius_m)
        yaw = wp.yaw_rad

        forward = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float32)
        left = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float32)
        right = -left
        backward = -forward

        dirs = {
            "forward": forward,
            "backward": backward,
            "left": left,
            "right": right,
        }

        hint = self.latest_rescan_hint()

        order_map = {
            "forward": ["forward", "left", "right", "backward"],
            "backward": ["backward", "left", "right", "forward"],
            "left": ["left", "forward", "backward", "right"],
            "right": ["right", "forward", "backward", "left"],
        }

        default_order = ["forward", "backward", "left", "right"]
        order = order_map.get(hint, default_order)
        order = order[:max(1, min(4, self.max_rescan_views))]

        poses: List[Tuple[float, float, float, float]] = []
        for name in order:
            v = dirs[name]
            px = wp.x + r * float(v[0])
            py = wp.y + r * float(v[1])
            poses.append((px, py, wp.z, yaw))

        self.get_logger().info(
            f"SHAP-guided rescan plan for {wp.expected_region}: "
            f"hint={hint or 'none'} order={order}"
        )
        return poses

    def start_rescan_cycle(self) -> bool:
        if not self.enable_rescan_recovery or self.current_waypoint is None:
            return False

        if self.in_rescan_mode:
            return True

        if self.rescan_cycle_count >= self.max_rescan_cycles_per_waypoint:
            self.get_logger().warn(
                f"Rescan limit reached at {self.current_waypoint.expected_region}"
            )
            return False

        self.in_rescan_mode = True
        self.rescan_cycle_count += 1
        self.rescan_plan = self.build_rescan_plan(self.current_waypoint)
        self.rescan_view_index = 0
        self.rescan_results = []
        self.entered_tolerance_since_sec = None
        self.clear_live_outputs_for_new_waypoint()
        self.active_target_start_sec = self.now_sec()
        self.publish_current_target()

        self.get_logger().info(
            f"Starting rescan cycle {self.rescan_cycle_count}/"
            f"{self.max_rescan_cycles_per_waypoint} at "
            f"{self.current_waypoint.expected_region} with {len(self.rescan_plan)} views"
        )
        return True

    def advance_rescan_view(self):
        self.rescan_view_index += 1
        self.entered_tolerance_since_sec = None
        self.clear_live_outputs_for_new_waypoint()
        self.active_target_start_sec = self.now_sec()
        self.publish_current_target()

        self.get_logger().info(
            f"Advancing to rescan view {self.rescan_view_index + 1}/{len(self.rescan_plan)} "
            f"for {self.current_waypoint.expected_region}"
        )

    def capture_rescan_observation(self):
        d = self.get_current_decision_data()
        if d is None:
            return

        obs = {
            "predicted_region": str(d.get("predicted_region", "")),
            "confidence": float(d.get("confidence", 0.0)),
            "expected_probability": d.get("expected_probability", None),
            "predicted_probability": d.get("predicted_probability", None),
            "combined_score_expected": float(d.get("combined_score_expected", 0.0) or 0.0),
            "combined_score_predicted": float(d.get("combined_score_predicted", 0.0) or 0.0),
            "observed_diameter_m": d.get("observed_diameter_m", d.get("observed_y_diameter_m", None)),
            "expected_diameter_m": d.get("expected_diameter_m", None),
            "predicted_diameter_m": d.get("predicted_diameter_m", None),
            "observed_x_length_m": d.get("observed_x_length_m", None),
            "expected_x_length_m": d.get("expected_x_length_m", None),
            "predicted_x_length_m": d.get("predicted_x_length_m", None),
            "diameter_score_expected": float(d.get("diameter_score_expected", 0.0) or 0.0),
            "diameter_score_predicted": float(d.get("diameter_score_predicted", 0.0) or 0.0),
            "length_score_expected": float(d.get("length_score_expected", 0.0) or 0.0),
            "length_score_predicted": float(d.get("length_score_predicted", 0.0) or 0.0),
            "geometry_prefers_expected": bool(d.get("geometry_prefers_expected", False)),
            "nav_recommendation": str(d.get("nav_recommendation", "")),
            "rescan_hint": str(d.get("rescan_hint", "")),
        }
        self.rescan_results.append(obs)

    def evaluate_rescan_results(self):
        if self.current_waypoint is None:
            return

        expected = self.current_waypoint.expected_region
        valid = list(self.rescan_results)

        if not valid:
            self.get_logger().warn(f"No valid rescan results collected at {expected}")
            self.in_rescan_mode = False
            self.rescan_plan = []
            self.rescan_view_index = 0
            self.entered_tolerance_since_sec = None
            self.clear_live_outputs_for_new_waypoint()
            self.active_target_start_sec = self.now_sec()
            self.publish_current_target()
            return

        expected_votes = sum(
            1 for r in valid if str(r.get("predicted_region", "")) == expected
        )

        avg_expected_score = float(np.mean([
            float(r.get("combined_score_expected", 0.0)) for r in valid
        ]))
        avg_predicted_score = float(np.mean([
            float(r.get("combined_score_predicted", 0.0)) for r in valid
        ]))

        diameters = [
            float(r["observed_diameter_m"])
            for r in valid
            if r.get("observed_diameter_m", None) is not None
        ]
        expected_diameters = [
            float(r["expected_diameter_m"])
            for r in valid
            if r.get("expected_diameter_m", None) is not None
        ]

        lengths = [
            float(r["observed_x_length_m"])
            for r in valid
            if r.get("observed_x_length_m", None) is not None
        ]
        expected_lengths = [
            float(r["expected_x_length_m"])
            for r in valid
            if r.get("expected_x_length_m", None) is not None
        ]

        median_observed_d = float(np.median(diameters)) if diameters else None
        expected_d = float(np.median(expected_diameters)) if expected_diameters else None

        median_observed_x = float(np.median(lengths)) if lengths else None
        expected_x = float(np.median(expected_lengths)) if expected_lengths else None

        diameter_ok = True
        if median_observed_d is not None and expected_d is not None:
            diameter_ok = abs(median_observed_d - expected_d) <= self.rescan_diameter_tolerance_m

        length_ok = True
        if median_observed_x is not None and expected_x is not None:
            length_ok = abs(median_observed_x - expected_x) <= self.rescan_length_tolerance_m

        score_ok = avg_expected_score >= (avg_predicted_score + self.rescan_score_margin)

        accepted = (
            expected_votes >= self.rescan_required_votes and
            diameter_ok and
            length_ok and
            score_ok
        )

        self.get_logger().info(
            f"Rescan summary at {expected}: "
            f"expected_votes={expected_votes}/{len(valid)} "
            f"avg_expected_score={avg_expected_score:.3f} "
            f"avg_predicted_score={avg_predicted_score:.3f} "
            f"median_observed_d={median_observed_d} expected_d={expected_d} diameter_ok={diameter_ok} "
            f"median_observed_x={median_observed_x} expected_x={expected_x} length_ok={length_ok} "
            f"accepted={accepted}"
        )

        self.in_rescan_mode = False
        self.rescan_plan = []
        self.rescan_view_index = 0
        self.rescan_results = []
        self.entered_tolerance_since_sec = None

        if accepted:
            self.get_logger().info(
                f"Rescan validation succeeded at {expected}; advancing mission"
            )
            self.start_waypoint(self.current_waypoint_index + 1)
            return

        self.get_logger().warn(
            f"Rescan validation did not resolve {expected}; returning to base waypoint pose"
        )
        self.clear_live_outputs_for_new_waypoint()
        self.active_target_start_sec = self.now_sec()
        self.publish_current_target()

    def load_mission_library(self) -> Dict[str, List[Waypoint]]:
        library: Dict[str, List[Waypoint]] = {}
        for bag_name, items in DEFAULT_MISSION_LIBRARY.items():
            library[bag_name] = self.normalize_waypoints(bag_name, items)
        return library

    def normalize_waypoints(self, bag_name: str, items: List[Dict[str, Any]]) -> List[Waypoint]:
        out: List[Waypoint] = []
        for item in items:
            name = str(item.get("name", "WP"))
            expected_region = str(item.get("expected_region", name))
            lowered = expected_region.lower()
            kind = "section" if "section" in lowered else "hole"
            out.append(
                Waypoint(
                    bag=bag_name,
                    name=name,
                    kind=kind,
                    expected_region=expected_region,
                    x=safe_float(item.get("x", 0.0)),
                    y=safe_float(item.get("y", 0.0)),
                    z=safe_float(item.get("z", 0.0)),
                    yaw_deg=safe_float(item.get("yaw", item.get("yaw_deg", 0.0))),
                )
            )
        return out

    def build_sequence(self, library: Dict[str, List[Waypoint]]) -> List[Waypoint]:
        all_bags = list(library.keys())
        if str(self.mission_set).lower() == "all":
            selected_bags = [b for b in all_bags if library.get(b)]
        else:
            requested = self.parse_name_list_param(self.mission_set)
            selected_bags = [b for b in requested if b in library and library.get(b)]
        if not selected_bags:
            selected_bags = [b for b in all_bags if library.get(b)]

        if self.use_fixed_bag_order:
            ordered = list(self.bag_execution_order)
            bag_order = [b for b in ordered if b in selected_bags]
            for b in selected_bags:
                if b not in bag_order:
                    bag_order.append(b)
        else:
            bag_order = list(selected_bags)
            if self.randomize_mission:
                random.shuffle(bag_order)

        sequence: List[Waypoint] = []
        for bag in bag_order:
            bag_items = list(library.get(bag, []))
            if self.randomize_mission:
                random.shuffle(bag_items)
            sequence.extend(bag_items)
        return sequence

    def odom_callback(self, msg: Odometry):
        self.current_odom = msg

    def camera_callback(self, msg: Image):
        try:
            self.latest_camera_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.latest_camera_rx_sec = self.now_sec()
        except Exception as e:
            self.log_throttled("camera_decode", f"Camera decode failed: {e}", 2.0)

    def camera_info_callback(self, _msg: CameraInfo):
        return

    def prediction_callback(self, msg: String):
        self.latest_prediction_text = str(msg.data)
        self.latest_prediction_rx_sec = self.now_sec()
        try:
            data = json.loads(msg.data)
            self.latest_prediction_data = data
            if self.current_waypoint is None:
                return

            msg_wp = str(data.get("waypoint_name", ""))
            msg_expected = str(data.get("expected_region", ""))
            if not (
                msg_wp == self.current_waypoint.name and
                msg_expected == self.current_waypoint.expected_region
            ):
                return

            self.prediction_history.append(data)
            if len(self.prediction_history) > self.max_prediction_history:
                self.prediction_history = self.prediction_history[-self.max_prediction_history:]

            xai_status = str(data.get("xai_status", ""))
            analysis_done = bool(data.get("analysis_done", False))
            if analysis_done and xai_status in ("completed", "disabled", "failed"):
                self.latest_completed_prediction_data = data
                self.latest_completed_prediction_rx_sec = self.now_sec()
        except Exception:
            self.latest_prediction_data = None

    def xai_image_callback(self, msg: Image):
        try:
            self.latest_xai_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.latest_xai_rx_sec = self.now_sec()
        except Exception as e:
            self.log_throttled("xai_decode", f"XAI decode failed: {e}", 2.0)

    def try_teleport_to_waypoint(self, wp: Waypoint):
        if not self.teleport_to_first_waypoint or self.teleport_done:
            return

        if not GAZEBO_AVAILABLE:
            self.get_logger().warn("Teleport requested but gazebo_msgs unavailable")
            self.teleport_done = True
            return

        if self.teleport_client is None:
            self.get_logger().warn("Teleport client unavailable")
            self.teleport_done = True
            return

        if not self.teleport_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn(f"Teleport service unavailable: {self.teleport_service_name}")
            self.teleport_done = True
            return

        req = SetEntityState.Request()
        req.state = EntityState()
        req.state.name = self.teleport_entity_name
        req.state.reference_frame = self.teleport_reference_frame

        req.state.pose.position.x = wp.x
        req.state.pose.position.y = wp.y
        req.state.pose.position.z = wp.z

        qx, qy, qz, qw = yaw_to_quaternion(wp.yaw_rad)
        req.state.pose.orientation.x = qx
        req.state.pose.orientation.y = qy
        req.state.pose.orientation.z = qz
        req.state.pose.orientation.w = qw

        self.teleport_client.call_async(req)
        self.get_logger().info(
            f"Teleported {self.teleport_entity_name} to first waypoint "
            f"({wp.x:.2f}, {wp.y:.2f}, {wp.z:.2f})"
        )

        self.teleport_done = True
        self.teleport_settle_until_sec = self.now_sec() + max(0.0, self.teleport_settle_sec)

    def has_stable_accept_sequence(self) -> Tuple[bool, str]:
        if self.current_waypoint is None:
            return False, "no active waypoint"

        n = self.required_consecutive_accepts
        if len(self.prediction_history) < n:
            return False, f"need {n} consecutive valid predictions"

        recent = self.prediction_history[-n:]
        expected = self.current_waypoint.expected_region
        wp_name = self.current_waypoint.name

        for i, d in enumerate(recent):
            msg_wp = str(d.get("waypoint_name", ""))
            msg_expected = str(d.get("expected_region", ""))
            predicted = str(d.get("predicted_region", ""))
            confidence_value = float(d.get("predicted_probability", d.get("confidence", 0.0)) or 0.0)
            xai_status = str(d.get("xai_status", ""))
            analysis_done = bool(d.get("analysis_done", False))
            shap_overlap = d.get("shap_overlap", None)
            nav_recommendation = str(d.get("nav_recommendation", ""))

            if msg_wp != wp_name:
                return False, f"history[{i}] belongs to different waypoint"
            if msg_expected != expected:
                return False, f"history[{i}] expected mismatch"
            if self.require_prediction_match and predicted != expected:
                return False, f"history[{i}] region mismatch ({predicted} != {expected})"
            if confidence_value < self.min_accept_confidence:
                return False, f"history[{i}] low raw probability ({confidence_value:.3f})"
            if self.require_xai_completed_for_accept and (xai_status == "running" or not analysis_done):
                return False, f"history[{i}] waiting for completed XAI"

            if shap_overlap is not None:
                try:
                    if float(shap_overlap) > self.max_allowed_shap_overlap:
                        return False, f"history[{i}] high SHAP overlap ({float(shap_overlap):.3f})"
                except Exception:
                    pass

            if nav_recommendation in ("hold", "rescan", "waiting_xai"):
                return False, f"history[{i}] nav recommendation = {nav_recommendation}"

        return True, f"{n} consecutive valid predictions"

    def make_pose_stamped(self) -> PoseStamped:
        x, y, z, yaw_rad = self.current_target_values()
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z
        qx, qy, qz, qw = yaw_to_quaternion(yaw_rad)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        return msg

    def publish_current_target(self):
        self.target_pub.publish(self.make_pose_stamped())
        self.last_target_publish_sec = self.now_sec()

    def clear_live_outputs_for_new_waypoint(self):
        self.latest_prediction_text = None
        self.latest_prediction_data = None
        self.latest_prediction_rx_sec = 0.0
        self.latest_completed_prediction_data = None
        self.latest_completed_prediction_rx_sec = 0.0
        self.latest_xai_image = None
        self.latest_xai_rx_sec = 0.0
        self.prediction_history = []

    def start_waypoint(self, index: int):
        if index < 0 or index >= len(self.sequence):
            self.finish_mission()
            return

        self.current_waypoint_index = index
        self.current_waypoint = self.sequence[index]
        self.current_waypoint_start_sec = self.now_sec()
        self.entered_tolerance_since_sec = None

        self.active_target_start_sec = self.current_waypoint_start_sec
        self.in_rescan_mode = False
        self.rescan_plan = []
        self.rescan_view_index = 0
        self.rescan_results = []
        self.rescan_cycle_count = 0

        self.clear_live_outputs_for_new_waypoint()
        self.publish_current_target()

        wp = self.current_waypoint
        self.get_logger().info(
            f"Starting waypoint {index + 1}/{len(self.sequence)} | "
            f"{wp.bag} | {wp.name} | expected={wp.expected_region} | kind={wp.kind}"
        )

    def start_mission(self):
        if self.mission_started:
            return
        self.mission_started = True

        if self.sequence:
            if self.teleport_to_first_waypoint:
                self.try_teleport_to_waypoint(self.sequence[0])
            self.start_waypoint(0)
        else:
            self.finish_mission()

    def finish_mission(self):
        if self.mission_finished:
            return
        self.mission_finished = True
        self.publish_status_json("STOPPED")
        self.get_logger().info("Mission completed")
        self.get_logger().info("mission has stopped")

    def publish_status_json(self, state_text: str):
        wp = self.current_waypoint
        payload = {
            "state": state_text,
            "waypoint_name": wp.name if wp else "",
            "expected_region": wp.expected_region if wp else "",
            "waypoint_uid": wp.uid if wp else "",
            "bag_name": wp.bag if wp else "",
        }
        msg = String()
        msg.data = json.dumps(payload)
        self.status_pub.publish(msg)

    def required_hover_sec(self, wp: Optional[Waypoint] = None) -> float:
        if self.in_rescan_mode:
            return self.rescan_hover_time_sec
        if wp is None:
            wp = self.current_waypoint
        if wp is None:
            return self.hole_hover_time_sec
        return self.section_hover_time_sec if wp.kind == "section" else self.hole_hover_time_sec

    def current_error(self) -> Tuple[float, float]:
        if self.current_odom is None:
            return 1e9, 1e9

        tx, ty, tz, tyaw = self.current_target_values()
        p = self.current_odom.pose.pose.position
        q = self.current_odom.pose.pose.orientation
        current_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)

        dx = tx - p.x
        dy = ty - p.y
        dz = tz - p.z
        pos_err = math.sqrt(dx * dx + dy * dy + dz * dz)

        yaw_err = abs(math.degrees(wrap_angle(tyaw - current_yaw)))
        return pos_err, yaw_err

    def has_fresh_prediction(self) -> bool:
        if not self.require_fresh_prediction:
            return True
        if self.latest_prediction_text is None:
            return False
        if self.latest_prediction_rx_sec < self.active_target_start_sec:
            return False
        return self.prediction_matches_current_waypoint()

    def get_current_decision_data(self) -> Optional[Dict[str, Any]]:
        if self.current_waypoint is None:
            return None
        d = self.latest_completed_prediction_data
        if d is None:
            return None
        if str(d.get("waypoint_name", "")) != self.current_waypoint.name:
            return None
        if str(d.get("expected_region", "")) != self.current_waypoint.expected_region:
            return None
        if self.latest_completed_prediction_rx_sec < self.active_target_start_sec:
            return None
        return d

    def has_fresh_xai(self) -> bool:
        if not self.require_fresh_xai:
            return True

        d = self.get_current_decision_data()
        if d is None:
            return False

        xai_status = str(d.get("xai_status", ""))
        analysis_done = bool(d.get("analysis_done", False))
        if not (analysis_done and xai_status in ("completed", "disabled", "failed")):
            return False

        if xai_status in ("disabled", "failed"):
            return True

        if self.latest_xai_image is None:
            return False
        if self.latest_xai_rx_sec < self.active_target_start_sec:
            return False

        xai_age_sec = self.now_sec() - self.latest_xai_rx_sec
        return xai_age_sec >= max(0.0, self.min_fresh_xai_age_sec)

    def resize_to_fit(self, img: np.ndarray, w: int, h: int) -> np.ndarray:
        ih, iw = img.shape[:2]
        scale = min(w / max(1, iw), h / max(1, ih))
        nw = max(1, int(iw * scale))
        nh = max(1, int(ih * scale))

        resized = cv2.resize(img, (nw, nh))
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (20, 20, 20)
        x0 = (w - nw) // 2
        y0 = (h - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = resized
        return canvas

    def wrap_text_lines(
        self,
        text: str,
        font: int,
        font_scale: float,
        thickness: int,
        max_width: int,
    ) -> List[str]:
        text = "" if text is None else str(text)
        words = text.split()
        if not words:
            return []

        lines = []
        current = words[0]

        for word in words[1:]:
            trial = current + " " + word
            (w, _), _ = cv2.getTextSize(trial, font, font_scale, thickness)
            if w <= max_width:
                current = trial
            else:
                lines.append(current)
                current = word

        lines.append(current)
        return lines

    def draw_wrapped_text(
        self,
        img: np.ndarray,
        text: str,
        x: int,
        y: int,
        max_width: int,
        font: int,
        font_scale: float,
        color: Tuple[int, int, int],
        thickness: int,
        line_height: int,
    ) -> int:
        lines = self.wrap_text_lines(text, font, font_scale, thickness, max_width)
        for line in lines:
            cv2.putText(img, line, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
            y += line_height
        return y

    def get_overlay_prediction_data(self) -> Optional[Dict[str, Any]]:
        d = self.get_current_decision_data()
        if d is not None:
            return d

        if self.latest_prediction_data is not None and self.current_waypoint is not None:
            msg_wp = str(self.latest_prediction_data.get("waypoint_name", ""))
            msg_expected = str(self.latest_prediction_data.get("expected_region", ""))
            if (
                msg_wp == self.current_waypoint.name and
                msg_expected == self.current_waypoint.expected_region
            ):
                return self.latest_prediction_data

        return None

    def draw_info_panel(self, w: int, h: int) -> np.ndarray:
        panel = np.zeros((h, w, 3), dtype=np.uint8)
        panel[:] = (10, 10, 10)

        font = cv2.FONT_HERSHEY_SIMPLEX
        white = (255, 255, 255)
        green = (120, 255, 120)
        yellow = (0, 255, 255)
        cyan = (255, 255, 0)

        margin = 18
        title_scale = 1.0
        body_scale = 0.76
        small_scale = 0.66
        title_thickness = 2
        body_thickness = 2
        small_thickness = 1
        body_line_h = 30
        small_line_h = 24

        d = self.get_overlay_prediction_data()

        expected = self.current_waypoint.expected_region if self.current_waypoint else "n/a"
        predicted = "n/a"
        confidence = None
        xai_status = "waiting"
        nav = "n/a"
        rescan_hint = "none"
        shap_overlap = None
        analysis_done = False
        reason_text = "Waiting for prediction / XAI output."

        if d is not None:
            predicted = str(
                d.get("predicted_region", d.get("predicted_class", "n/a"))
            )
            confidence = d.get("predicted_probability", d.get("confidence", None))
            xai_status = str(d.get("xai_status", "unknown"))
            nav = str(d.get("nav_recommendation", "n/a"))
            rescan_hint = str(d.get("rescan_hint", "none"))
            shap_overlap = d.get("shap_overlap", None)
            analysis_done = bool(d.get("analysis_done", False))

            reason_text = (
                d.get("reason_text")
                or d.get("reason")
                or d.get("xai_note")
                or d.get("explanation")
                or ""
            )
            if not reason_text:
                if str(predicted).strip() == str(expected).strip():
                    reason_text = "Prediction matches the expected region."
                else:
                    reason_text = "Prediction does not match the expected region."

        y = 40
        cv2.putText(panel, "XAI / SHAP", (margin, y), font, title_scale, white, title_thickness, cv2.LINE_AA)
        y += 38

        y = self.draw_wrapped_text(
            panel, f"Expected: {expected}", margin, y, w - 2 * margin,
            font, body_scale, white, body_thickness, body_line_h
        )
        y = self.draw_wrapped_text(
            panel, f"Predicted: {predicted}", margin, y, w - 2 * margin,
            font, body_scale, white, body_thickness, body_line_h
        )

        conf_text = "Confidence: n/a"
        if confidence is not None:
            try:
                conf_text = f"Confidence: {float(confidence):.3f}"
            except Exception:
                pass

        y = self.draw_wrapped_text(
            panel, conf_text, margin, y, w - 2 * margin,
            font, body_scale, white, body_thickness, body_line_h
        )

        y += 8
        y = self.draw_wrapped_text(
            panel, f"Reason: {reason_text}", margin, y, w - 2 * margin,
            font, small_scale, white, small_thickness, small_line_h
        )

        y += 8
        y = self.draw_wrapped_text(
            panel, f"SHAP status: {xai_status} | analysis_done={analysis_done}",
            margin, y, w - 2 * margin,
            font, small_scale, green, small_thickness, small_line_h
        )

        y = self.draw_wrapped_text(
            panel, f"Nav: {nav} | Rescan hint: {rescan_hint}",
            margin, y, w - 2 * margin,
            font, small_scale, cyan, small_thickness, small_line_h
        )

        if shap_overlap is not None:
            try:
                y = self.draw_wrapped_text(
                    panel, f"SHAP overlap: {float(shap_overlap):.3f}",
                    margin, y, w - 2 * margin,
                    font, small_scale, yellow, small_thickness, small_line_h
                )
            except Exception:
                pass

        return panel

    def make_placeholder_panel(self, w: int, h: int, title: str, lines: List[str]) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (20, 20, 20)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, title, (20, 42), font, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        y = 90
        for line in lines:
            y = self.draw_wrapped_text(
                img, line, 20, y, w - 40,
                font, 0.75, (220, 220, 220), 2, 30
            )
        return img

    def draw_overlay(self):
        if not self.display_window_enabled:
            return

        W = max(self.render_width, 1900)
        H = max(self.render_height, 1050)

        top_h = 145
        bottom_h = 95
        content_h = H - top_h - bottom_h

        cam_w = int(W * 0.58)
        xai_w = int(W * 0.20)
        info_w = W - cam_w - xai_w

        font = cv2.FONT_HERSHEY_SIMPLEX

        if self.latest_camera_image is not None:
            cam = self.resize_to_fit(self.latest_camera_image, cam_w, content_h)
        else:
            cam = self.make_placeholder_panel(cam_w, content_h, "Camera", ["Waiting for camera image..."])

        if self.latest_xai_image is not None:
            xai = self.resize_to_fit(self.latest_xai_image, xai_w, content_h)
        else:
            lines = ["Waiting for XAI image..."]
            if self.current_waypoint is not None:
                lines.append(f"Target: {self.current_waypoint.expected_region}")
            xai = self.make_placeholder_panel(xai_w, content_h, "XAI", lines)

        info_panel = self.draw_info_panel(info_w, content_h)

        main_row = np.hstack([cam, xai, info_panel])

        top_banner = np.zeros((top_h, W, 3), dtype=np.uint8)
        top_banner[:] = (0, 0, 0)

        self.draw_wrapped_text(
            top_banner,
            f"Mission status: {'FINISHED' if self.mission_finished else ('RUNNING' if self.mission_started else 'WAITING')}",
            20, 38, W - 40,
            font, 1.05, (0, 255, 255), 2, 30
        )

        if self.current_waypoint is not None:
            pos_err, yaw_err = self.current_error()
            hover_req = self.required_hover_sec(self.current_waypoint)
            hover_held = 0.0
            if self.entered_tolerance_since_sec is not None:
                hover_held = max(0.0, self.now_sec() - self.entered_tolerance_since_sec)

            xai_state = "ok" if self.has_fresh_xai() else "waiting"
            mode_text = "RESCAN" if self.in_rescan_mode else "MAIN"
            saved_have = self.latest_saved_samples_count()
            saved_need = self.required_saved_samples(self.current_waypoint)
            rescan_hint = self.latest_rescan_hint()
            latest_nav = self.latest_nav_recommendation()

            header_lines = [
                f"{self.current_waypoint.bag} | WP {self.current_waypoint_index + 1}/{len(self.sequence)} | "
                f"name={self.current_waypoint.name} | expected={self.current_waypoint.expected_region}",
                f"mode={mode_text} | rescan_view={self.rescan_view_index + 1 if self.in_rescan_mode else 0} | "
                f"hint={rescan_hint or 'none'} | kind={self.current_waypoint.kind} | "
                f"pos_err={pos_err:.3f} m | yaw_err={yaw_err:.2f} deg | "
                f"hover={hover_held:.2f}/{hover_req:.2f} s | XAI={xai_state} | "
                f"hist={len(self.prediction_history)} | saved={saved_have}/{saved_need}",
                f"nav={latest_nav} | active_target_start={self.active_target_start_sec:.2f}",
            ]

            y = 66
            for line, color in zip(
                header_lines,
                [(255, 255, 255), (180, 255, 180), (180, 220, 255)]
            ):
                y = self.draw_wrapped_text(
                    top_banner, line, 20, y, W - 40,
                    font, 0.64, color, 2, 26
                )

        footer = np.zeros((bottom_h, W, 3), dtype=np.uint8)
        footer[:] = (0, 0, 0)

        pred_text = self.latest_prediction_text if self.latest_prediction_text is not None else "Waiting prediction..."
        self.draw_wrapped_text(
            footer,
            f"Prediction: {pred_text}",
            20, 34, W - 40,
            font, 0.60, (255, 255, 255), 1, 22
        )

        canvas = np.vstack([top_banner, main_row, footer])

        try:
            cv2.namedWindow(self.display_window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.display_window_name, W, H)
            cv2.imshow(self.display_window_name, canvas)
            cv2.waitKey(1)
        except Exception as e:
            self.log_throttled("imshow_fail", f"Display window failed: {e}", 5.0)

    def control_loop(self):
        if self.mission_finished:
            self.draw_overlay()
            return

        if self.now_sec() < self.teleport_settle_until_sec:
            self.draw_overlay()
            return

        if self.current_odom is None:
            self.log_throttled("wait_odom", "Waiting for odometry before starting mission...", 2.0)
            self.draw_overlay()
            return

        if not self.mission_started:
            self.start_mission()
            self.draw_overlay()
            return

        if self.current_waypoint is None:
            self.finish_mission()
            self.draw_overlay()
            return

        now = self.now_sec()

        if now - self.last_target_publish_sec >= self.target_republish_period_sec:
            self.publish_current_target()

        pos_err, yaw_err = self.current_error()
        inside = (
            pos_err <= self.arrival_pos_tolerance and
            yaw_err <= self.arrival_yaw_tolerance_deg
        )

        self.publish_status_json("HOVERING_AT_WAYPOINT" if inside else "MOVING_TO_WAYPOINT")

        if inside:
            if self.entered_tolerance_since_sec is None:
                self.entered_tolerance_since_sec = now
                mode_text = "rescan pose" if self.in_rescan_mode else self.current_waypoint.expected_region
                self.log_throttled(
                    "entered_tol",
                    f"Entered tolerance at {mode_text}, waiting for hover + valid outputs...",
                    0.5
                )

            hover_held = now - self.entered_tolerance_since_sec
            hover_required = self.required_hover_sec(self.current_waypoint)

            fresh_pred = self.has_fresh_prediction()
            fresh_xai = self.has_fresh_xai()
            xai_ready_for_accept = fresh_xai or (not self.require_xai_completed_for_accept)
            total_wait_this_wp = now - self.current_waypoint_start_sec
            latest_nav = self.latest_nav_recommendation()

            if self.in_rescan_mode:
                if hover_held < hover_required:
                    self.log_throttled(
                        "rescan_hover_wait",
                        f"Rescan hold at {self.current_waypoint.expected_region}: "
                        f"{hover_held:.2f}/{hover_required:.2f}s",
                        0.7
                    )
                    self.draw_overlay()
                    return

                d = self.get_current_decision_data()
                if d is None:
                    self.log_throttled(
                        "rescan_wait",
                        f"Rescan pose ready at {self.current_waypoint.expected_region}, "
                        f"waiting for completed prediction/XAI",
                        0.7
                    )
                    self.draw_overlay()
                    return

                predicted = str(d.get("predicted_region", "")).strip()
                expected = str(self.current_waypoint.expected_region).strip()
                confidence_value = float(
                    d.get("predicted_probability", d.get("confidence", 0.0)) or 0.0
                )

                if predicted == expected and confidence_value >= self.min_accept_confidence:
                    self.finish_rescan_success(d)
                    self.draw_overlay()
                    return

                self.capture_rescan_observation()

                if self.rescan_view_index + 1 < len(self.rescan_plan):
                    self.advance_rescan_view()
                else:
                    self.evaluate_rescan_results()

                self.draw_overlay()
                return

            if hover_held >= hover_required and fresh_pred and xai_ready_for_accept:
                accept_ok, accept_reason = self.has_stable_accept_sequence()
                saved_have = self.latest_saved_samples_count()
                saved_need = self.required_saved_samples(self.current_waypoint)
                collection_ok = (not self.collection_mode) or (saved_have >= saved_need)

                if accept_ok and collection_ok:
                    self.get_logger().info(
                        f"Waypoint complete: {self.current_waypoint.expected_region} "
                        f"(hover={hover_held:.2f}s, reason={accept_reason}, saved={saved_have}/{saved_need})"
                    )
                    self.start_waypoint(self.current_waypoint_index + 1)
                elif accept_ok and not collection_ok:
                    self.log_throttled(
                        "collect_more",
                        f"Accepted prediction at {self.current_waypoint.expected_region}, but still collecting samples {saved_have}/{saved_need}",
                        0.7
                    )

                    if total_wait_this_wp >= hover_required + self.max_collection_wait_sec:
                        self.get_logger().info(
                            f"Collection wait limit reached at {self.current_waypoint.expected_region}; advancing with saved={saved_have}/{saved_need}"
                        )
                        self.start_waypoint(self.current_waypoint_index + 1)
                else:
                    should_rescan, rescan_reason = self.should_trigger_rescan()
                    if should_rescan:
                        self.get_logger().info(
                            f"Starting rescan at {self.current_waypoint.expected_region}: {rescan_reason}"
                        )
                        if self.start_rescan_cycle():
                            self.draw_overlay()
                            return

                    self.log_throttled(
                        "accept_blocked",
                        f"Holding at {self.current_waypoint.expected_region}: "
                        f"{accept_reason} (nav={latest_nav})",
                        0.7
                    )

                    if total_wait_this_wp >= hover_required + self.max_wait_for_fresh_outputs_sec:
                        if self.advance_on_unresolved_timeout:
                            self.get_logger().warn(
                                f"Timeout at {self.current_waypoint.expected_region}; "
                                f"advancing despite unresolved decision ({accept_reason})."
                            )
                            self.start_waypoint(self.current_waypoint_index + 1)
                        else:
                            self.get_logger().warn(
                                f"Timeout at {self.current_waypoint.expected_region}; "
                                f"remaining at waypoint because decision is unresolved ({accept_reason})."
                            )
            else:
                if hover_held < hover_required:
                    self.log_throttled(
                        "hover_wait",
                        f"Holding at {self.current_waypoint.expected_region}: "
                        f"{hover_held:.2f}/{hover_required:.2f}s",
                        0.7
                    )
                else:
                    should_rescan, rescan_reason = self.should_trigger_rescan()
                    if should_rescan:
                        self.get_logger().info(
                            f"Starting rescan at {self.current_waypoint.expected_region}: {rescan_reason}"
                        )
                        if self.start_rescan_cycle():
                            self.draw_overlay()
                            return

                    wait_msgs = []
                    if not fresh_pred:
                        wait_msgs.append("valid prediction for current waypoint")
                    if self.require_xai_completed_for_accept and not fresh_xai:
                        wait_msgs.append("completed XAI for current waypoint")

                    wait_text = ", ".join(wait_msgs) if wait_msgs else "stability gate"
                    self.log_throttled(
                        "fresh_wait",
                        f"Hover complete at {self.current_waypoint.expected_region}, still waiting for: {wait_text}",
                        0.7
                    )

                    if total_wait_this_wp >= hover_required + self.max_wait_for_fresh_outputs_sec:
                        if self.advance_on_unresolved_timeout:
                            self.get_logger().warn(
                                f"Timeout waiting for valid outputs at {self.current_waypoint.expected_region}. "
                                f"Advancing because advance_on_unresolved_timeout is enabled."
                            )
                            self.start_waypoint(self.current_waypoint_index + 1)
                        else:
                            self.get_logger().warn(
                                f"Timeout waiting for valid outputs at {self.current_waypoint.expected_region}. "
                                f"Remaining at waypoint because outputs are unresolved."
                            )
        else:
            if self.entered_tolerance_since_sec is not None:
                mode_text = "rescan pose" if self.in_rescan_mode else self.current_waypoint.expected_region
                self.log_throttled(
                    "tol_reset",
                    f"Drifted outside tolerance at {mode_text}, resetting hover timer",
                    0.5
                )
            self.entered_tolerance_since_sec = None

            target_name = self.current_waypoint.expected_region
            self.log_throttled(
                "moving",
                f"Moving to {target_name}: pos_err={pos_err:.3f} yaw_err={yaw_err:.2f}",
                0.8
            )

        self.draw_overlay()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = WaypointMissionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                if node.display_window_enabled:
                    cv2.destroyAllWindows()
            except Exception:
                pass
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

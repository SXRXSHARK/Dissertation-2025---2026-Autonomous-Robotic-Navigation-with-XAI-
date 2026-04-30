#!/usr/bin/env python3
import math
import json
from typing import List, Dict, Optional

import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String, Int32


def yaw_to_quaternion(yaw: float):
    half = yaw * 0.5
    z = math.sin(half)
    w = math.cos(half)
    return 0.0, 0.0, z, w


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class WaypointMissionNode(Node):
    def __init__(self):
        super().__init__("waypoint_mission_node")

        self.declare_parameter("odom_topic", "/drone/odom")
        self.declare_parameter("target_pose_topic", "/mission/target_pose")
        self.declare_parameter("status_topic", "/mission/status")
        self.declare_parameter("waypoint_index_topic", "/mission/waypoint_index")
        self.declare_parameter("waypoint_name_topic", "/mission/waypoint_name")
        self.declare_parameter("world_frame", "map")

        self.declare_parameter("arrival_pos_tolerance", 0.35)
        self.declare_parameter("arrival_yaw_tolerance_deg", 15.0)
        self.declare_parameter("hover_time_sec", 3.0)
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("auto_start", True)
        self.declare_parameter("loop_mission", False)

        self.declare_parameter("waypoints_json", json.dumps([
            {
                "name": "TAKEOFF",
                "x": 0.0,
                "y": 0.0,
                "z": 2.0,
                "yaw": 0.0,
                "expected_region": "None"
            },
            {
                "name": "WP_HOLE_1",
                "x": 3.0,
                "y": 0.0,
                "z": 2.2,
                "yaw": 0.0,
                "expected_region": "Hole_1"
            },
            {
                "name": "WP_HOLE_7",
                "x": 6.0,
                "y": 0.0,
                "z": 2.2,
                "yaw": 0.0,
                "expected_region": "Hole_7"
            },
            {
                "name": "WP_SECTION_1",
                "x": 9.0,
                "y": 0.0,
                "z": 2.2,
                "yaw": 0.0,
                "expected_region": "Section_1"
            }
        ]))

        self.odom_topic = self.get_parameter("odom_topic").value
        self.target_pose_topic = self.get_parameter("target_pose_topic").value
        self.status_topic = self.get_parameter("status_topic").value
        self.waypoint_index_topic = self.get_parameter("waypoint_index_topic").value
        self.waypoint_name_topic = self.get_parameter("waypoint_name_topic").value
        self.world_frame = self.get_parameter("world_frame").value

        self.arrival_pos_tolerance = float(self.get_parameter("arrival_pos_tolerance").value)
        self.arrival_yaw_tolerance_deg = float(self.get_parameter("arrival_yaw_tolerance_deg").value)
        self.hover_time_sec = float(self.get_parameter("hover_time_sec").value)
        self.publish_rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self.auto_start = bool(self.get_parameter("auto_start").value)
        self.loop_mission = bool(self.get_parameter("loop_mission").value)

        waypoints_json = self.get_parameter("waypoints_json").value
        self.waypoints: List[Dict] = json.loads(waypoints_json)

        if not self.waypoints:
            raise RuntimeError("No waypoints provided in waypoints_json.")

        self.current_pose: Optional[PoseStamped] = None
        self.current_waypoint_idx = 0
        self.hover_start_time = None
        self.mission_started = self.auto_start
        self.mission_completed = False

        self.odom_sub = self.create_subscription(
            Odometry,
            self.odom_topic,
            self.odom_callback,
            10
        )

        self.target_pose_pub = self.create_publisher(PoseStamped, self.target_pose_topic, 10)
        self.status_pub = self.create_publisher(String, self.status_topic, 10)
        self.waypoint_index_pub = self.create_publisher(Int32, self.waypoint_index_topic, 10)
        self.waypoint_name_pub = self.create_publisher(String, self.waypoint_name_topic, 10)

        self.timer = self.create_timer(1.0 / self.publish_rate_hz, self.timer_callback)

        self.get_logger().info("Waypoint mission node started")
        self.get_logger().info(f"Odometry topic: {self.odom_topic}")
        self.get_logger().info(f"Target pose topic: {self.target_pose_topic}")
        self.get_logger().info(f"Loaded {len(self.waypoints)} waypoints")

    def odom_callback(self, msg: Odometry):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose.pose
        self.current_pose = pose

    def current_waypoint(self) -> Dict:
        return self.waypoints[self.current_waypoint_idx]

    def publish_status(self, state: str, extra: Optional[Dict] = None):
        wp = self.current_waypoint() if self.current_waypoint_idx < len(self.waypoints) else None

        payload = {
            "state": state,
            "waypoint_index": self.current_waypoint_idx,
            "waypoint_name": wp["name"] if wp else "NONE",
            "expected_region": wp.get("expected_region", "None") if wp else "None",
        }

        if self.current_pose is not None:
            p = self.current_pose.pose.position
            q = self.current_pose.pose.orientation
            payload["drone_pose"] = {
                "x": round(p.x, 3),
                "y": round(p.y, 3),
                "z": round(p.z, 3),
                "yaw_rad": round(quaternion_to_yaw(q.x, q.y, q.z, q.w), 3),
            }

        if extra:
            payload.update(extra)

        msg = String()
        msg.data = json.dumps(payload)
        self.status_pub.publish(msg)

        idx_msg = Int32()
        idx_msg.data = int(self.current_waypoint_idx)
        self.waypoint_index_pub.publish(idx_msg)

        name_msg = String()
        name_msg.data = payload["waypoint_name"]
        self.waypoint_name_pub.publish(name_msg)

    def make_target_pose_msg(self, wp: Dict) -> PoseStamped:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.world_frame

        msg.pose.position.x = float(wp["x"])
        msg.pose.position.y = float(wp["y"])
        msg.pose.position.z = float(wp["z"])

        yaw = float(wp.get("yaw", 0.0))
        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        return msg

    def distance_to_waypoint(self, wp: Dict) -> float:
        if self.current_pose is None:
            return float("inf")
        p = self.current_pose.pose.position
        dx = float(wp["x"]) - p.x
        dy = float(wp["y"]) - p.y
        dz = float(wp["z"]) - p.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def yaw_error_deg(self, wp: Dict) -> float:
        if self.current_pose is None:
            return 999.0
        desired_yaw = float(wp.get("yaw", 0.0))
        q = self.current_pose.pose.orientation
        current_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)

        err = desired_yaw - current_yaw
        while err > math.pi:
            err -= 2.0 * math.pi
        while err < -math.pi:
            err += 2.0 * math.pi
        return abs(math.degrees(err))

    def advance_waypoint(self):
        self.current_waypoint_idx += 1
        self.hover_start_time = None

        if self.current_waypoint_idx >= len(self.waypoints):
            if self.loop_mission:
                self.get_logger().info("Mission complete. Restarting.")
                self.current_waypoint_idx = 0
            else:
                self.mission_completed = True
                self.get_logger().info("Mission complete.")

    def timer_callback(self):
        if not self.mission_started:
            self.publish_status("WAITING_TO_START")
            return

        if self.mission_completed:
            self.publish_status("MISSION_COMPLETE")
            return

        if self.current_pose is None:
            self.publish_status("WAITING_FOR_ODOMETRY")
            return

        wp = self.current_waypoint()
        target_msg = self.make_target_pose_msg(wp)
        self.target_pose_pub.publish(target_msg)

        dist = self.distance_to_waypoint(wp)
        yaw_err_deg = self.yaw_error_deg(wp)

        arrived = (
            dist <= self.arrival_pos_tolerance and
            yaw_err_deg <= self.arrival_yaw_tolerance_deg
        )

        if not arrived:
            self.hover_start_time = None
            self.publish_status("MOVING_TO_WAYPOINT", {
                "distance_to_waypoint": round(dist, 3),
                "yaw_error_deg": round(yaw_err_deg, 2),
                "target_pose": {
                    "x": wp["x"],
                    "y": wp["y"],
                    "z": wp["z"],
                    "yaw": wp.get("yaw", 0.0),
                }
            })
            return

        now = self.get_clock().now()
        if self.hover_start_time is None:
            self.hover_start_time = now
            self.get_logger().info(
                f"Reached waypoint {self.current_waypoint_idx}: "
                f"{wp['name']} expected_region={wp.get('expected_region', 'None')}"
            )

        hover_elapsed = (now - self.hover_start_time).nanoseconds / 1e9

        if hover_elapsed < self.hover_time_sec:
            self.publish_status("HOVERING_AT_WAYPOINT", {
                "hover_elapsed_sec": round(hover_elapsed, 2),
                "hover_required_sec": self.hover_time_sec,
                "distance_to_waypoint": round(dist, 3),
                "yaw_error_deg": round(yaw_err_deg, 2),
            })
            return

        self.publish_status("WAYPOINT_COMPLETE", {
            "hover_elapsed_sec": round(hover_elapsed, 2),
        })
        self.advance_waypoint()


def main(args=None):
    rclpy.init(args=args)
    node = WaypointMissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

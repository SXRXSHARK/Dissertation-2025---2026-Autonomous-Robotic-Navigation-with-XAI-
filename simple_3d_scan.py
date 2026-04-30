
#!/usr/bin/env python3
import os
import time
import math
import json
import signal
import datetime
import subprocess

import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, Image

from gazebo_msgs.srv import SetEntityState, GetEntityState
from gazebo_msgs.msg import EntityState

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class Scanner(Node):
    """
    Automatic 3D inside-wing scan with live camera view.

    - Teleport drone to a start pose in Gazebo world
    - Wait for PointCloud2, odom, and camera image
    - Show live camera window using OpenCV
    - Optionally launch RViz and rosbag
    - Save a frame anchor JSON BEFORE motion starts
    - Move through wing with forward + lateral + vertical sweep
    """

    def __init__(self):
        super().__init__("inside_wing_3d_scan")

        # Topics
        self.cloud_topic = "/drone/points"
        self.cmd_topic = "/drone/cmd_vel"
        self.odom_topic = "/drone/odom"
        self.camera_topic = "/drone/inspection_camera/image_raw"

        # Duration
        self.duration = 240.0  # seconds

        # Motion config
        self.forward_axis = "x"
        self.forward_speed = -0.15

        # Sweep config
        self.sweep_lat_amp = 0.04
        self.sweep_lat_period = 3.0
        self.sweep_z_amp = 0.12
        self.sweep_z_period = 5.0

        # Start pose in Gazebo world
        self.start_x = -0.05
        self.start_y = -1.75
        self.start_z = 4.00
        self.start_yaw = 0.0

        # Optional features
        self.enable_rviz = True
        self.enable_rosbag = True
        self.enable_camera_view = True

        # GUI state
        self.camera_window_name = "Drone Camera View"
        self.camera_frame = None
        self.camera_window_opened = False

        # ROS pub/sub
        self.pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.create_subscription(PointCloud2, self.cloud_topic, self.cloud_cb, 10)
        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, 10)
        self.create_subscription(Image, self.camera_topic, self.camera_cb, 10)

        self.got_cloud = False
        self.got_camera = False
        self.last_odom = None

        # Gazebo services
        self.set_state = self.create_client(SetEntityState, "/gazebo/set_entity_state")
        self.get_state = self.create_client(GetEntityState, "/gazebo/get_entity_state")

        self.bag_proc = None
        self.rviz_proc = None

    # ------------------------------------------------------------------
    # Callbacks / waits
    # ------------------------------------------------------------------

    def cloud_cb(self, _msg: PointCloud2):
        self.got_cloud = True

    def odom_cb(self, msg: Odometry):
        self.last_odom = msg

    def camera_cb(self, msg: Image):
        self.got_camera = True

        if not self.enable_camera_view or not CV2_AVAILABLE:
            return

        try:
            frame = self.ros_image_to_cv(msg)
            if frame is not None:
                self.camera_frame = frame
        except Exception as e:
            self.get_logger().warning(f"Camera frame conversion failed: {e}")

    def wait_for_cloud(self, timeout=10.0) -> bool:
        t0 = time.time()
        while (time.time() - t0) < timeout and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            self.update_camera_window()
            if self.got_cloud:
                return True
        return False

    def wait_for_odom(self, timeout=10.0) -> bool:
        t0 = time.time()
        while (time.time() - t0) < timeout and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            self.update_camera_window()
            if self.last_odom is not None:
                return True
        return False

    def wait_for_camera(self, timeout=10.0) -> bool:
        t0 = time.time()
        while (time.time() - t0) < timeout and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            self.update_camera_window()
            if self.got_camera:
                return True
        return False

    # ------------------------------------------------------------------
    # Camera display helpers
    # ------------------------------------------------------------------

    def ros_image_to_cv(self, msg: Image):
        h = int(msg.height)
        w = int(msg.width)
        enc = msg.encoding.lower()

        if h <= 0 or w <= 0:
            return None

        data = np.frombuffer(msg.data, dtype=np.uint8)

        if enc in ("rgb8",):
            frame = data.reshape((h, w, 3))
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            return frame

        if enc in ("bgr8",):
            frame = data.reshape((h, w, 3))
            return frame

        if enc in ("mono8", "8uc1"):
            frame = data.reshape((h, w))
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            return frame

        if enc in ("rgba8",):
            frame = data.reshape((h, w, 4))
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
            return frame

        if enc in ("bgra8",):
            frame = data.reshape((h, w, 4))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            return frame

        self.get_logger().warning(f"Unsupported camera encoding: {msg.encoding}")
        return None

    def update_camera_window(self):
        if not self.enable_camera_view or not CV2_AVAILABLE:
            return

        if self.camera_frame is None:
            return

        display_ok = bool(os.environ.get("DISPLAY")) or bool(os.environ.get("WAYLAND_DISPLAY"))
        if not display_ok:
            return

        try:
            if not self.camera_window_opened:
                cv2.namedWindow(self.camera_window_name, cv2.WINDOW_NORMAL)
                self.camera_window_opened = True
                self.get_logger().info("Camera window opened.")

            cv2.imshow(self.camera_window_name, self.camera_frame)
            cv2.waitKey(1)
        except Exception as e:
            self.get_logger().warning(f"Could not update camera window: {e}")

    def close_camera_window(self):
        if not CV2_AVAILABLE:
            return

        try:
            if self.camera_window_opened:
                cv2.destroyWindow(self.camera_window_name)
                cv2.waitKey(1)
                self.camera_window_opened = False
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Math helpers
    # ------------------------------------------------------------------

    @staticmethod
    def yaw_to_quat(yaw: float):
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        return 0.0, 0.0, sy, cy

    @staticmethod
    def quat_to_rot(qx, qy, qz, qw):
        n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if n < 1e-12:
            return np.eye(3, dtype=np.float64)

        qx /= n
        qy /= n
        qz /= n
        qw /= n

        xx = qx * qx
        yy = qy * qy
        zz = qz * qz
        xy = qx * qy
        xz = qx * qz
        yz = qy * qz
        wx = qw * qx
        wy = qw * qy
        wz = qw * qz

        R = np.array([
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
            [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
        ], dtype=np.float64)
        return R

    @classmethod
    def pose_to_matrix(cls, px, py, pz, qx, qy, qz, qw):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = cls.quat_to_rot(qx, qy, qz, qw)
        T[:3, 3] = [px, py, pz]
        return T

    def odom_pose_matrix(self):
        if self.last_odom is None:
            raise RuntimeError("No /drone/odom received yet")

        p = self.last_odom.pose.pose.position
        q = self.last_odom.pose.pose.orientation
        return self.pose_to_matrix(p.x, p.y, p.z, q.x, q.y, q.z, q.w)

    # ------------------------------------------------------------------
    # Gazebo helpers
    # ------------------------------------------------------------------

    def teleport(self) -> bool:
        if not self.set_state.wait_for_service(timeout_sec=3.0):
            self.get_logger().error("Gazebo service /gazebo/set_entity_state not available")
            return False

        st = EntityState()
        st.name = "drone"
        st.reference_frame = "world"
        st.pose.position.x = float(self.start_x)
        st.pose.position.y = float(self.start_y)
        st.pose.position.z = float(self.start_z)

        qx, qy, qz, qw = self.yaw_to_quat(float(self.start_yaw))
        st.pose.orientation.x = qx
        st.pose.orientation.y = qy
        st.pose.orientation.z = qz
        st.pose.orientation.w = qw

        req = SetEntityState.Request()
        req.state = st

        fut = self.set_state.call_async(req)
        rclpy.spin_until_future_complete(self, fut)

        res = fut.result()
        if res is None:
            self.get_logger().error("SetEntityState returned no response")
            return False

        if hasattr(res, "success") and not res.success:
            status = getattr(res, "status_message", "no status message")
            self.get_logger().error(f"Teleport failed: {status}")
            return False

        self.get_logger().info(
            f"Drone teleported to x={self.start_x:.2f}, y={self.start_y:.2f}, "
            f"z={self.start_z:.2f}, yaw={self.start_yaw:.3f}"
        )
        return True

    def get_entity_world_pose(self, name: str):
        if not self.get_state.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("/gazebo/get_entity_state not available")

        req = GetEntityState.Request()
        req.name = name
        req.reference_frame = "world"

        fut = self.get_state.call_async(req)
        rclpy.spin_until_future_complete(self, fut)

        res = fut.result()
        if res is None:
            raise RuntimeError(f"GetEntityState returned no response for {name}")
        if not res.success:
            raise RuntimeError(f"GetEntityState failed for {name}")

        return res.state.pose

    # ------------------------------------------------------------------
    # RViz / bag
    # ------------------------------------------------------------------

    def start_rviz(self):
        rviz_cfg = os.path.expanduser("~/slam_ws/rviz/scan_view.rviz")
        env = os.environ.copy()
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"

        self.get_logger().info("Starting RViz...")
        self.rviz_proc = subprocess.Popen(["rviz2", "-d", rviz_cfg], env=env)

    def start_bag(self) -> str:
        ts = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        out = os.path.expanduser(f"~/slam_ws/wing_3d_scan_{ts}")

        cmd = [
            "ros2", "bag", "record",
            "/drone/points", "/drone/odom", "/tf", "/tf_static",
            "-o", out
        ]

        self.get_logger().info("Starting rosbag...")
        self.bag_proc = subprocess.Popen(cmd, preexec_fn=os.setsid)
        return out

    def stop_bag(self):
        if self.bag_proc:
            try:
                os.killpg(os.getpgid(self.bag_proc.pid), signal.SIGINT)
                self.bag_proc.wait()
            finally:
                self.bag_proc = None

    def stop_motion(self):
        self.pub.publish(Twist())

    # ------------------------------------------------------------------
    # Frame anchor save
    # ------------------------------------------------------------------

    def save_frame_anchor(self, bag_out: str):
        drone_world = self.get_entity_world_pose("drone")
        wing_world = self.get_entity_world_pose("wing")

        T_world_from_drone = self.pose_to_matrix(
            drone_world.position.x, drone_world.position.y, drone_world.position.z,
            drone_world.orientation.x, drone_world.orientation.y,
            drone_world.orientation.z, drone_world.orientation.w
        )
        T_odom_from_drone = self.odom_pose_matrix()

        T_world_from_odom = T_world_from_drone @ np.linalg.inv(T_odom_from_drone)

        out = {
            "bag_path": bag_out,
            "scanner_world_start": {
                "x": self.start_x,
                "y": self.start_y,
                "z": self.start_z,
                "yaw_rad": self.start_yaw,
            },
            "wing_world_pose": {
                "x": wing_world.position.x,
                "y": wing_world.position.y,
                "z": wing_world.position.z,
                "qx": wing_world.orientation.x,
                "qy": wing_world.orientation.y,
                "qz": wing_world.orientation.z,
                "qw": wing_world.orientation.w,
            },
            "drone_world_pose_at_anchor": {
                "x": drone_world.position.x,
                "y": drone_world.position.y,
                "z": drone_world.position.z,
                "qx": drone_world.orientation.x,
                "qy": drone_world.orientation.y,
                "qz": drone_world.orientation.z,
                "qw": drone_world.orientation.w,
            },
            "drone_odom_pose_at_anchor": {
                "x": self.last_odom.pose.pose.position.x,
                "y": self.last_odom.pose.pose.position.y,
                "z": self.last_odom.pose.pose.position.z,
                "qx": self.last_odom.pose.pose.orientation.x,
                "qy": self.last_odom.pose.pose.orientation.y,
                "qz": self.last_odom.pose.pose.orientation.z,
                "qw": self.last_odom.pose.pose.orientation.w,
            },
            "T_world_from_odom": T_world_from_odom.tolist(),
            "notes": {
                "regions_json_aligned_to_scan": True,
                "cad_in_scan_frame": True,
                "capture_time": "before_scan_motion_starts"
            }
        }

        json_path = os.path.join(bag_out, "frame_anchor.json")
        with open(json_path, "w") as f:
            json.dump(out, f, indent=2)

        tx = T_world_from_odom[0, 3]
        ty = T_world_from_odom[1, 3]
        tz = T_world_from_odom[2, 3]

        self.get_logger().info(f"Saved frame anchor: {json_path}")
        self.get_logger().info(
            f"T_world_from_odom translation ≈ ({tx:.4f}, {ty:.4f}, {tz:.4f})"
        )

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self):
        if not self.teleport():
            raise RuntimeError("Teleport failed")

        time.sleep(1.0)

        if not self.wait_for_cloud():
            raise RuntimeError("No PointCloud received on /drone/points")

        if not self.wait_for_odom():
            raise RuntimeError("No Odometry received on /drone/odom")

        if self.enable_camera_view:
            if not CV2_AVAILABLE:
                self.get_logger().warning(
                    "OpenCV not available. Install python3-opencv to open the camera window."
                )
            elif not self.wait_for_camera():
                self.get_logger().warning(f"No camera image received on {self.camera_topic}")
            else:
                self.get_logger().info(f"Camera feed detected on {self.camera_topic}")
                self.update_camera_window()

        if self.enable_rviz:
            self.start_rviz()
            time.sleep(2.0)

        bag_out = None
        if self.enable_rosbag:
            bag_out = self.start_bag()
            time.sleep(1.0)

            try:
                self.save_frame_anchor(bag_out)
            except Exception as e:
                self.get_logger().warning(f"Could not save frame anchor: {e}")

        self.get_logger().info(
            f"Scanning: forward_axis={self.forward_axis}, "
            f"forward_speed={self.forward_speed:.3f} m/s with lateral+Z sweep..."
        )

        t0 = time.time()
        rate = 20.0
        dt = 1.0 / rate

        try:
            while (time.time() - t0) < self.duration and rclpy.ok():
                t = time.time() - t0
                msg = Twist()

                lat = self.sweep_lat_amp * math.sin(2.0 * math.pi * t / self.sweep_lat_period)
                z = self.sweep_z_amp * math.sin(2.0 * math.pi * t / self.sweep_z_period)

                if self.forward_axis.lower() == "x":
                    msg.linear.x = float(self.forward_speed + lat)
                    msg.linear.y = 0.0
                elif self.forward_axis.lower() == "y":
                    msg.linear.y = float(self.forward_speed + lat)
                    msg.linear.x = 0.0
                else:
                    raise RuntimeError("forward_axis must be 'x' or 'y'")

                msg.linear.z = float(z)
                msg.angular.z = 0.0

                self.pub.publish(msg)
                rclpy.spin_once(self, timeout_sec=0.0)
                self.update_camera_window()
                time.sleep(dt)

        finally:
            self.stop_motion()

            if self.enable_rosbag:
                self.stop_bag()
                if bag_out:
                    self.get_logger().info(f"Rosbag saved to: {bag_out}")

            self.close_camera_window()

            if self.rviz_proc:
                self.rviz_proc.terminate()
                self.rviz_proc = None

        self.get_logger().info("Scan complete")


def main():
    rclpy.init()
    node = Scanner()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.close_camera_window()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
 




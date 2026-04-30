#!/usr/bin/env python3

import math

from typing import Optional



import rclpy

from rclpy.node import Node



from nav_msgs.msg import Odometry

from geometry_msgs.msg import PoseStamped, Twist





def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:

    siny_cosp = 2.0 * (w * z + x * y)

    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)

    return math.atan2(siny_cosp, cosy_cosp)





def clamp(value: float, min_v: float, max_v: float) -> float:

    return max(min(value, max_v), min_v)





class WaypointFollowerNode(Node):

    def __init__(self):

        super().__init__("waypoint_follower_node")



        self.declare_parameter("odom_topic", "/drone/odom")

        self.declare_parameter("target_pose_topic", "/mission/target_pose")

        self.declare_parameter("cmd_vel_topic", "/drone/cmd_vel")



        self.declare_parameter("control_rate_hz", 20.0)



        self.declare_parameter("kp_xy", 0.6)

        self.declare_parameter("kp_z", 0.8)

        self.declare_parameter("kp_yaw", 1.0)



        self.declare_parameter("max_lin_xy", 0.8)

        self.declare_parameter("max_lin_z", 0.6)

        self.declare_parameter("max_ang_z", 1.0)



        self.declare_parameter("stop_pos_tolerance", 0.15)

        self.declare_parameter("stop_yaw_tolerance_deg", 8.0)



        self.odom_topic = self.get_parameter("odom_topic").value

        self.target_pose_topic = self.get_parameter("target_pose_topic").value

        self.cmd_vel_topic = self.get_parameter("cmd_vel_topic").value



        self.control_rate_hz = float(self.get_parameter("control_rate_hz").value)



        self.kp_xy = float(self.get_parameter("kp_xy").value)

        self.kp_z = float(self.get_parameter("kp_z").value)

        self.kp_yaw = float(self.get_parameter("kp_yaw").value)



        self.max_lin_xy = float(self.get_parameter("max_lin_xy").value)

        self.max_lin_z = float(self.get_parameter("max_lin_z").value)

        self.max_ang_z = float(self.get_parameter("max_ang_z").value)



        self.stop_pos_tolerance = float(self.get_parameter("stop_pos_tolerance").value)

        self.stop_yaw_tolerance_deg = float(self.get_parameter("stop_yaw_tolerance_deg").value)



        self.current_odom: Optional[Odometry] = None

        self.target_pose: Optional[PoseStamped] = None



        self.create_subscription(Odometry, self.odom_topic, self.odom_callback, 10)

        self.create_subscription(PoseStamped, self.target_pose_topic, self.target_pose_callback, 10)

        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)



        self.timer = self.create_timer(1.0 / self.control_rate_hz, self.control_loop)



        self.get_logger().info("Waypoint follower node started")

        self.get_logger().info(f"Odometry topic: {self.odom_topic}")

        self.get_logger().info(f"Target pose topic: {self.target_pose_topic}")

        self.get_logger().info(f"Command velocity topic: {self.cmd_vel_topic}")



    def odom_callback(self, msg: Odometry):

        self.current_odom = msg



    def target_pose_callback(self, msg: PoseStamped):

        self.target_pose = msg



    def stop_drone(self):

        cmd = Twist()

        self.cmd_pub.publish(cmd)



    def control_loop(self):

        if self.current_odom is None or self.target_pose is None:

            self.stop_drone()

            self.get_logger().info(

                "Waiting for odom or target pose",

                throttle_duration_sec=2.0

            )

            return



        p = self.current_odom.pose.pose.position

        q = self.current_odom.pose.pose.orientation



        target_p = self.target_pose.pose.position

        target_q = self.target_pose.pose.orientation



        current_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)

        target_yaw = quaternion_to_yaw(target_q.x, target_q.y, target_q.z, target_q.w)



        ex_world = target_p.x - p.x

        ey_world = target_p.y - p.y

        ez = target_p.z - p.z



        # World frame -> body frame

        cos_yaw = math.cos(current_yaw)

        sin_yaw = math.sin(current_yaw)



        ex_body = cos_yaw * ex_world + sin_yaw * ey_world

        ey_body = -sin_yaw * ex_world + cos_yaw * ey_world



        yaw_error = target_yaw - current_yaw

        while yaw_error > math.pi:

            yaw_error -= 2.0 * math.pi

        while yaw_error < -math.pi:

            yaw_error += 2.0 * math.pi



        pos_error_norm = math.sqrt(ex_world**2 + ey_world**2 + ez**2)

        yaw_error_deg = abs(math.degrees(yaw_error))



        self.get_logger().info(

            f"target=({target_p.x:.2f}, {target_p.y:.2f}, {target_p.z:.2f}) "

            f"current=({p.x:.2f}, {p.y:.2f}, {p.z:.2f}) "

            f"err_world=({ex_world:.2f}, {ey_world:.2f}, {ez:.2f}) "

            f"err_body=({ex_body:.2f}, {ey_body:.2f}) "

            f"pos_err={pos_error_norm:.2f} yaw_err_deg={yaw_error_deg:.2f}",

            throttle_duration_sec=1.0

        )



        if pos_error_norm < self.stop_pos_tolerance and yaw_error_deg < self.stop_yaw_tolerance_deg:

            self.stop_drone()

            self.get_logger().info(

                "Target reached, publishing zero cmd",

                throttle_duration_sec=1.0

            )

            return



        cmd = Twist()

        cmd.linear.x = clamp(self.kp_xy * ex_body, -self.max_lin_xy, self.max_lin_xy)

        cmd.linear.y = clamp(self.kp_xy * ey_body, -self.max_lin_xy, self.max_lin_xy)

        cmd.linear.z = clamp(self.kp_z * ez, -self.max_lin_z, self.max_lin_z)

        cmd.angular.z = clamp(self.kp_yaw * yaw_error, -self.max_ang_z, self.max_ang_z)



        self.get_logger().info(

            f"Publishing cmd: x={cmd.linear.x:.2f}, y={cmd.linear.y:.2f}, "

            f"z={cmd.linear.z:.2f}, yaw={cmd.angular.z:.2f}",

            throttle_duration_sec=1.0

        )



        self.cmd_pub.publish(cmd)





def main(args=None):

    rclpy.init(args=args)

    node = WaypointFollowerNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.stop_drone()

        node.destroy_node()

        rclpy.shutdown()





if __name__ == "__main__":

    main() 

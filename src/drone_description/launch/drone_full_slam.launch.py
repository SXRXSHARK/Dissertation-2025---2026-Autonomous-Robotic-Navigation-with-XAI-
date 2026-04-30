import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable, TimerAction
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("drone_description")

    world_file_path = os.path.join(pkg_share, "worlds", "ballast_tank.world")
    drone_urdf = os.path.join(pkg_share, "urdf", "drone.urdf")
    wing_urdf = os.path.join(pkg_share, "urdf", "wing.urdf")
    carto_config = os.path.join(pkg_share, "config")

    ekf_yaml = os.path.join(pkg_share, "config", "ekf.yaml")

    with open(drone_urdf, "r") as f:
        drone_desc = f.read()

    robot_state_pub = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[{"robot_description": drone_desc, "use_sim_time": True}],
        output="screen",
    )

    ekf_node = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        output="screen",
        parameters=[ekf_yaml, {"use_sim_time": True}],
    )

    cartographer_node = Node(
        package="cartographer_ros",
        executable="cartographer_node",
        name="cartographer_node",
        parameters=[{"use_sim_time": True}],
        arguments=[
            "-configuration_directory",
            carto_config,
            "-configuration_basename",
            "drone_lds_3d.lua",
        ],
        remappings=[
            ("/points2", "/drone/points"),
            ("/imu", "/drone/imu"),
        ],
        output="screen",
    )

    spawn_drone = TimerAction(
        period=5.0,
        actions=[
            Node(
                package="gazebo_ros",
                executable="spawn_entity.py",
                arguments=[
                    "-entity",
                    "drone",
                    "-file",
                    drone_urdf,
                    "-x",
                    "-0.75",
                    "-y",
                    "1.0",
                    "-z",
                    "1.55",
                ],
                output="screen",
            )
        ],
    )

    spawn_wing = TimerAction(
        period=8.0,
        actions=[
            Node(
                package="gazebo_ros",
                executable="spawn_entity.py",
                arguments=[
                    "-entity",
                    "wing",
                    "-file",
                    wing_urdf,
                    "-x",
                    "0.0",
                    "-y",
                    "1.0",
                    "-z",
                    "1.5",
                    "-R",
                    "1.57",
                    "-P",
                    "0.0",
                    "-Y",
                    "-1.57",
                ],
                output="screen",
            )
        ],
    )

    # ✅ Start EKF + Cartographer AFTER spawn so TF/topics exist
    start_slam = TimerAction(
        period=12.0,
        actions=[ekf_node, cartographer_node],
    )

    return LaunchDescription(
        [
            SetEnvironmentVariable(name="LIBGL_ALWAYS_SOFTWARE", value="1"),
            SetEnvironmentVariable(
                name="GAZEBO_MODEL_PATH", value=os.path.dirname(pkg_share)
            ),

            ExecuteProcess(
                cmd=[
                    "gzserver",
                    "--verbose",
                    "-s", "libgazebo_ros_init.so",
                    "-s", "libgazebo_ros_factory.so",
                    world_file_path,
                ],
                output="screen",
            ),
            ExecuteProcess(cmd=["gzclient"], output="screen"),

            robot_state_pub,
            spawn_drone,
            spawn_wing,

            start_slam,
        ]
    )


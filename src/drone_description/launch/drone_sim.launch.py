import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():

    # 1. SET YOUR URDF PATH HERE
    urdf_file_path = os.path.expanduser('~/slam_ws/src/drone_description/urdf/drone.urdf')

    # Read the URDF file content
    with open(urdf_file_path, 'r') as infp:
        robot_description_config = infp.read()

    # 2. Declare Launch Arguments
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation (Gazebo) clock if true'),

        # 3. Robot State Publisher (Broadcasts base_footprint -> base_link -> sensors)
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': robot_description_config,
                'use_sim_time': use_sim_time
            }]
        ),

        # 4. Static Transform Publisher (Connects world -> base_footprint)
        # This fixes the "No transform from base_footprint to world" error
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_tf_pub',
            arguments=['0', '0', '0', '0', '0', '0', 'world', 'base_footprint'],
            parameters=[{'use_sim_time': use_sim_time}]
        ),

        # 5. RViz2 (Visualizer)
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}]
        )
    ])

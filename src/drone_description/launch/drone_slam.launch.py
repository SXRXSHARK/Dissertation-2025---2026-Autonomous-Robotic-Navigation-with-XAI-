import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable
from launch_ros.actions import Node

def generate_launch_description():
    # Paths
    drone_urdf = os.path.expanduser('~/slam_ws/src/drone_description/urdf/drone.urdf')
    wing_urdf = os.path.expanduser('~/slam_ws/src/drone_description/urdf/wing.urdf')
    
    with open(drone_urdf, 'r') as infp:
        drone_desc = infp.read()

    return LaunchDescription([
        # Fix for WSL2/VM graphics crashes
        SetEnvironmentVariable(name='LIBGL_ALWAYS_SOFTWARE', value='1'),

        # 1. Gazebo Server & Client (Opens the window)
        ExecuteProcess(cmd=['gzserver', '--verbose', '-s', 'libgazebo_ros_factory.so'], output='screen'),
        ExecuteProcess(cmd=['gzclient'], output='screen'),

        # 2. Robot State Publisher (Drone)
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': drone_desc, 'use_sim_time': True}]
        ),

        # 3. Spawn Drone
        Node(
            package='gazebo_ros',
            executable='spawn_entity.py',
            arguments=['-entity', 'drone', '-file', drone_urdf, '-z', '1'],
            output='screen'
        ),

        # 4. Spawn Obstacle (Aircraft Wing)
        Node(
            package='gazebo_ros',
            executable='spawn_entity.py',
            arguments=['-entity', 'wing', '-file', wing_urdf, '-x', '3', '-y', '0', '-z', '0'],
            output='screen'
        ),

        # 5. Static Transform (world to footprint)
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['0', '0', '0', '0', '0', '0', 'world', 'base_footprint'],
            parameters=[{'use_sim_time': True}]
        ),

        # 6. Cartographer SLAM Node
        Node(
            package='cartographer_ros',
            executable='cartographer_node',
            name='cartographer_node',
            output='screen',
            parameters=[{'use_sim_time': True}],
            arguments=['-configuration_directory', os.path.expanduser('~/slam_ws/src/drone_description/config'),
                       '-configuration_basename', 'drone_lds_2d.lua']
        ),

        # 7. Occupancy Grid Node (Converts SLAM data to a Map)
        Node(
            package='cartographer_ros',
            executable='cartographer_occupancy_grid_node',
            output='screen',
            parameters=[{'use_sim_time': True, 'resolution': 0.05}]
        ),

        # 8. RViz2
        Node(
            package='rviz2',
            executable='rviz2',
            parameters=[{'use_sim_time': True}]
        )
    ])

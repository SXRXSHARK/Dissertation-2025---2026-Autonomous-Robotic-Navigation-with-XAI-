import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable, TimerAction
from launch_ros.actions import Node

def generate_launch_description():
    # 1. Paths and Files
    drone_urdf = os.path.expanduser('~/slam_ws/src/drone_description/urdf/drone.urdf')
    wing_urdf = os.path.expanduser('~/slam_ws/src/drone_description/urdf/wing.urdf')
    config_dir = os.path.expanduser('~/slam_ws/src/drone_description/config')
    
    with open(drone_urdf, 'r') as infp:
        drone_desc = infp.read()

    return LaunchDescription([
        # 2. Environment Variables (Fixes Graphics and Mesh Paths)
        SetEnvironmentVariable(name='LIBGL_ALWAYS_SOFTWARE', value='1'),
        SetEnvironmentVariable(name='GAZEBO_IP', value='127.0.0.1'),
        SetEnvironmentVariable(name='GAZEBO_MODEL_PATH', value=os.path.expanduser('~/slam_ws/src/')),

        # 3. Gazebo Server & Client (The Physics and Window)
        ExecuteProcess(cmd=['gzserver', '--verbose', '-s', 'libgazebo_ros_factory.so'], output='screen'),
        ExecuteProcess(cmd=['gzclient'], output='screen'),

        # 4. Robot State Publisher
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': drone_desc, 'use_sim_time': True}]
        ),

        # 5. Spawn Drone (Delayed by 5 seconds to let Gazebo load)
        TimerAction(
            period=5.0,
            actions=[Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                arguments=['-entity', 'drone', '-file', drone_urdf, '-z', '1'],
                output='screen'
            )]
        ),

        # 6. Spawn Wing Obstacle (Delayed by 7 seconds)
        TimerAction(
            period=7.0,
            actions=[Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                arguments=['-entity', 'wing', '-file', wing_urdf, '-x', '3', '-y', '0', '-z', '0'],
                output='screen'
            )]
        ),

        # 7. The Transform Bridge (world -> map)
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['0', '0', '0', '0', '0', '0', 'world', 'map'],
            parameters=[{'use_sim_time': True}]
        ),

        # 8. Cartographer SLAM & Occupancy Grid
        Node(
            package='cartographer_ros',
            executable='cartographer_node',
            parameters=[{'use_sim_time': True}],
            arguments=['-configuration_directory', config_dir, '-configuration_basename', 'drone_lds_2d.lua']
        ),
        Node(
            package='cartographer_ros',
            executable='cartographer_occupancy_grid_node',
            parameters=[{'use_sim_time': True}]
        ),

        # 9. RViz2
        Node(
            package='rviz2',
            executable='rviz2',
            parameters=[{'use_sim_time': True}]
        ),

        # 10. Teleop Twist Keyboard (Optional: Opens in the same terminal)
        Node(
            package='teleop_twist_keyboard',
            executable='teleop_twist_keyboard',
            prefix='xterm -e', # This opens a separate small window for keyboard input
            output='screen'
        )
    ])

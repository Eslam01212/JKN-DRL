#!/usr/bin/env python3
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.conditions import IfCondition


def generate_launch_description():
    # Launch configurations (values provided by DeclareLaunchArgument)
    use_sim_time = LaunchConfiguration('use_sim_time')
    gui = LaunchConfiguration('gui')

    ugv1_x = LaunchConfiguration('ugv1_x')
    ugv1_y = LaunchConfiguration('ugv1_y')
    ugv1_z = LaunchConfiguration('ugv1_z')
    ugv1_yaw = LaunchConfiguration('ugv1_yaw')

    ugv1_roll = LaunchConfiguration('ugv1_roll')
    ugv1_pitch = LaunchConfiguration('ugv1_pitch')

    pkg_share = get_package_share_directory('ugv_gazebo')
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')

    ekf_yaml = os.path.join(pkg_share, 'config', 'ekf.yaml')
    world = os.path.join(pkg_share, 'worlds_neg', 'ugv_world.world')
    urdf = os.path.join(pkg_share, 'urdf', 'my_ugv_rover.urdf')

    sdf1 = os.path.join(pkg_share, 'models', 'ugv_rover', 'my_model.sdf')

    # Gazebo server
    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gzserver.launch.py')
        ),
        launch_arguments={'world': world}.items(),
    )

    # Gazebo client (GUI) - only if gui:=true
    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gzclient.launch.py')
        ),
        condition=IfCondition(gui),
    )

    # Robot State Publisher
    rsp1 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch/bringup', 'robot_state_publisher.launch.py')
        ),
        launch_arguments={
            'namespace': 'ugv1',
            'frame_prefix': 'ugv1/',
            'urdf': urdf,
            'use_sim_time': use_sim_time,
        }.items(),
    )

    # Spawn robot
    spawn1 = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-entity', 'ugv1',
            '-file', sdf1,
            '-x', ugv1_x,
            '-y', ugv1_y,
            '-z', ugv1_z,
            '-Y', ugv1_yaw,
            '-R', ugv1_roll,
            '-P', ugv1_pitch,
        ],
        output='screen',
    )

    # EKF launch (from your separate ekf_localization.launch.py)
    ekf_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch/bringup', 'ekf_localization.launch.py')
        )
    )

    ld = LaunchDescription(
        [
            # Arguments
            DeclareLaunchArgument('use_sim_time', default_value='true'),
            DeclareLaunchArgument('gui', default_value='true'),

            DeclareLaunchArgument('ugv1_x', default_value='0.0'),
            DeclareLaunchArgument('ugv1_y', default_value='0.0'),
            DeclareLaunchArgument('ugv1_z', default_value='0.0'),

            DeclareLaunchArgument('ugv1_roll', default_value='0.0'),
            DeclareLaunchArgument('ugv1_pitch', default_value='0.0'),
            DeclareLaunchArgument('ugv1_yaw', default_value='0.0'),

            # Nodes / includes
            gzserver,
            gzclient,
            rsp1,
            spawn1,
            ekf_launch,
        ]
    )
    return ld

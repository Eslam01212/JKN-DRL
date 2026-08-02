# launch/robot_state_publisher.launch.py
#!/usr/bin/env python3
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def _make_rsp_nodes(context):
    ns          = LaunchConfiguration('namespace').perform(context)
    frame_pref  = LaunchConfiguration('frame_prefix').perform(context)
    use_sim     = LaunchConfiguration('use_sim_time').perform(context)
    urdf_arg    = LaunchConfiguration('urdf').perform(context)

    # Resolve the URDF path (allow override via 'urdf' arg; else default)
    if urdf_arg and os.path.isfile(urdf_arg):
        urdf_path = urdf_arg
    else:
        pkg_share = get_package_share_directory('ugv_gazebo')
        urdf_path = os.path.join(pkg_share, 'urdf', 'my_ugv_rover.urdf')

    with open(urdf_path, 'r') as f:
        robot_desc = f.read()

    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': (use_sim.lower() in ['1','true','yes']),
            'frame_prefix': '',
            'robot_description': robot_desc
        }]
    )
    return [rsp]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('namespace',   default_value='ugv1'),
        DeclareLaunchArgument('frame_prefix', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('urdf',         default_value=''),  # absolute path or leave blank
        OpaqueFunction(function=_make_rsp_nodes),
    ])

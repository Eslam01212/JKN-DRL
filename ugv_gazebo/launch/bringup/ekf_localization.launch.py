from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():

    ekf_params = {
        # run in sim or real, tune as you like
        'use_sim_time': True,          # set False on the real robot
        'frequency': 30.0,
        'sensor_timeout': 0.1,
        'two_d_mode': True,

        # frames
        'world_frame': 'odom',
        'odom_frame':  'odom',
        'base_link_frame': 'base_link',
        'publish_tf': True,

        # wheel odom input (nav_msgs/Odometry)
        'odom0': '/odom',
        'odom0_config': [
            True,  True,  False,   # x, y, z
            False, False, True,    # roll, pitch, yaw
            True,  True,  False,   # vx, vy, vz
            False, False, True,    # vroll, vpitch, vyaw
            False, False, False    # ax, ay, az
        ],
        'odom0_differential': False,
        'odom0_relative': False,

        # IMU input (sensor_msgs/Imu)
        'imu0': '/imu',
        'imu0_config': [
            False, False, False,   # x, y, z  (IMU doesn't give position)
            True,  True,  True,    # roll, pitch, yaw (orientation)
            False, False, False,   # vx, vy, vz
            True,  True,  True,    # vroll, vpitch, vyaw (angular vel)
            True,  True,  True     # ax, ay, az (linear accel)
        ],
        'imu0_differential': False,
        'imu0_relative': False,
        'imu0_remove_gravitational_acceleration': True,
    }

    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[ekf_params],
        # We expose the fused output on /odom_fused so we don't fight the raw /odom
        remappings=[('/odometry/filtered', '/odom_fused')]
    )

    return LaunchDescription([ekf_node])

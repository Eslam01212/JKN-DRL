# env_core.py

import os
import time
import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan, Image, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseStamped
from std_srvs.srv import Empty
from gazebo_msgs.srv import SpawnEntity, DeleteEntity

from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory

from env_utils import *


def _san(x, lo=-1.0, hi=1.0):
    x = np.nan_to_num(x, nan=0.0, posinf=hi, neginf=lo)
    return np.clip(x, lo, hi).astype(np.float32)

class RosNavCore:
    """
    Core environment logic (ROS + obs).
    Used by RosNavEnv in env_teacher.py.
    """

    def __init__(self, use_corruption=True):
        if not rclpy.ok():
            rclpy.init()

        self.node: Node = rclpy.create_node(f"rl_nav_env_{os.getpid()}_{time.time_ns()}")
        self.node.set_parameters([
            rclpy.parameter.Parameter(
                "use_sim_time",
                rclpy.Parameter.Type.BOOL,
                True,
            )
        ])

        #self.node: Node = rclpy.create_node("rl_nav_env")

        # ROS I/O
        self.cmd_pub = self.node.create_publisher(Twist, "/cmd_vel", 10)
        self.node.create_subscription(LaserScan, "/scan", self.cb_scan, 10)

        self.node.create_subscription(Image, "/camera/depth/image_raw", self.cb_depth, 10)
        self.node.create_subscription(Odometry, "/odom_fused", self.cb_odom, 10)
        self.node.create_subscription(Imu, "/imu", self.cb_imu, 10)
        #self.node.create_subscription(Image, "/oak/stereo/image_raw", self.cb_depth, 10)
        #self.node.create_subscription(PoseStamped, "/robot_pose", self.cb_robot_pose, 10)
        #self.node.create_subscription(Imu, "/imu/data", self.cb_imu, 10)

        self.reset_cli = self.node.create_client(Empty, "/reset_world")
        self.spawn_cli = self.node.create_client(SpawnEntity, "/spawn_entity")
        self.delete_cli = self.node.create_client(DeleteEntity, "/delete_entity")
        self.goal_spawned = False

        # state
        self.scan = None
        self.scan_range_min = 0.0
        self.scan_range_max = 3.5
        self.depth_m = None
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        self.roll = 0.0
        self.pitch = 0.0
        self.yaw_imu = 0.0

        self.v_meas = 0.0
        self.ang_vel = 0.0

        self.goal_x = 0.0
        self.goal_y = 0.0

        # RL-related state
        self.hdiff = 0.0

        self.prev_min_scan = self.scan_range_max

        self.depth_h = 120
        self.depth_w = 160
        self.lidar_size = 180
        self.prop_size = 6

        self.dt = 0.1
        self.step_i = 0
        self.safe = 0.3
        self.prev_dist = 999.0

        self.dist_norm = 10.0
        self.v_max = 0.2
        self.w_max = 1.8

        # --- depth domain randomization (episode-wise) ---
        self.rng = np.random.RandomState()
        self.use_corruption = use_corruption
        self.depth_aug = None
        self.max_steps = 1000

    # ---------- ROS callbacks ----------

    def cb_scan(self, msg: LaserScan):
        arr = np.array(msg.ranges, dtype=np.float32)
        arr[~np.isfinite(arr)] = msg.range_max
        arr = np.clip(arr, msg.range_min, msg.range_max)
        self.scan = arr
        self.scan_range_min = msg.range_min
        self.scan_range_max = msg.range_max

    def cb_depth(self, msg: Image):
        raw = CvBridge().imgmsg_to_cv2(msg, "passthrough")

        if msg.encoding == "16UC1":      # real OAK: mm
            d = raw.astype(np.float32) * 0.001
        else:                            # Gazebo: 32FC1 meters
            d = raw.astype(np.float32)

        d[~np.isfinite(d)] = np.nan
        d[d <= 0.0] = np.nan
        self.depth_m = d


    """
    def cb_robot_pose(self, msg: PoseStamped):
        self.x = msg.pose.position.x
        self.y = msg.pose.position.y
        q = msg.pose.orientation
        _, _, self.yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
    
        # /robot_pose has no twist. If you still need v_meas and ang_vel, estimate from wheels:
        v = self.wheel_radius * 0.5 * (self.omega_l + self.omega_r)
        w = 0.0
        if abs(self.track_width) > 1e-6:
            w = self.wheel_radius * (self.omega_r - self.omega_l) / self.track_width
    
        self.v_meas = float(abs(v))
        self.ang_vel = float(w)
        """
    def cb_odom(self, msg: Odometry):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, self.yaw = quat_to_rpy(q.x, q.y, q.z, q.w)

        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        self.v_meas = float(np.hypot(vx, vy))
        if self.v_meas < 1e-4:
            self.v_meas = 0.0
        self.ang_vel = msg.twist.twist.angular.z


    def cb_imu(self, msg: Imu):
        q = msg.orientation
        self.roll, self.pitch, self.yaw_imu = quat_to_rpy(q.x, q.y, q.z, q.w)

    # ---------- helpers ----------
    def new_episode_randomization(self):
        if self.use_corruption:
            self.depth_aug = sample_depth_aug(self.rng)
        else:
            self.depth_aug = None

    """def _spin(self, t: float):
        t0 = time.time()
        while time.time() - t0 < t:
            rclpy.spin_once(self.node, timeout_sec=0.001)"""

    def _spin(self, sim_dt: float):
        start = self.node.get_clock().now().nanoseconds
        target = start + int(sim_dt * 1e9)

        while rclpy.ok() and self.node.get_clock().now().nanoseconds < target:
            rclpy.spin_once(self.node, timeout_sec=0.0005)

    def _obs(self):
        """
        Build observation:
        - clean mode:      clean depth + clean lidar + clean prop
        - corrupted mode:  corrupted depth + corrupted lidar + corrupted prop

        self.depth_aug is used as the full multimodal corruption profile.
        If self.depth_aug is None -> no corruption.
        """

        use_corruption = self.depth_aug is not None

        # --------------------------------------------------
        # 1) Depth observation
        # --------------------------------------------------
        depth_clean = depth_image_norm(self.depth_m, self.depth_h, self.depth_w)

        if use_corruption:
            depth_obs = augment_depth_norm(depth_clean, self.depth_aug, self.rng)
        else:
            depth_obs = depth_clean

        # Debug only. Comment this during long training because it slows training.
        #show_depth_pair(depth_clean, depth_obs)

        # --------------------------------------------------
        # 2) Raw LiDAR sectors
        # --------------------------------------------------
        if self.scan is None:
            front_180 = None
            min_scan = self.scan_range_max
        else:
            scan = np.asarray(self.scan, dtype=np.float32)

            # Observation LiDAR: front 180 degrees
            front_180 = np.concatenate((scan[:90], scan[-90:]))

            # Safety/reward LiDAR: front 90 degrees
            front_90 = np.concatenate((scan[:45], scan[-45:]))
            min_scan = float(np.min(front_90))

        # Normalize LiDAR observation
        lidar_obs = lidar_full_norm(
            front_180,
            self.lidar_size,
            self.scan_range_min,
            self.scan_range_max,
        )

        if use_corruption:
            lidar_obs = augment_lidar_norm(lidar_obs, self.depth_aug, self.rng)

        # --------------------------------------------------
        # 3) Proprioceptive / navigation features
        # --------------------------------------------------
        hdiff, dist = goal_feats(
            self.x,
            self.y,
            self.yaw,
            self.goal_x,
            self.goal_y,
        )

        prop6 = locomotion_feats(
            dist,
            hdiff,
            self.roll,
            self.pitch,
            self.v_meas,
            self.ang_vel,
            self.dist_norm,
            self.v_max,
            self.w_max,
        )

        self.hdiff = hdiff

        if use_corruption:
            prop6 = augment_prop_norm(prop6, self.depth_aug, self.rng)

        # --------------------------------------------------
        # 4) Final safety cleaning
        # --------------------------------------------------
        depth_obs = _san(depth_obs, -1.0, 1.0)
        lidar_obs = _san(lidar_obs, -1.0, 1.0)
        prop6 = _san(prop6, -1.0, 1.0)

        obs_dict = {
            "depth": depth_obs,
            "lidar": lidar_obs,
            "prop": prop6,
        }

        return obs_dict, dist, hdiff, min_scan

    def _spawn_goal(self):
        if self.goal_spawned and self.delete_cli.wait_for_service(timeout_sec=1.0):
            req = DeleteEntity.Request()
            req.name = "goal_marker"
            self.delete_cli.call_async(req)
            self.goal_spawned = False
        self._spin(1)
        pkg_share = get_package_share_directory("ugv_gazebo")
        sdf_path = pkg_share + "/models/goal/model.sdf"
        with open(sdf_path, "r") as f:
            xml = f.read()

        if self.spawn_cli.wait_for_service(timeout_sec=1.0):
            req = SpawnEntity.Request()
            req.name = "goal_marker"
            req.xml = xml
            req.initial_pose.position.x = float(self.goal_x)
            req.initial_pose.position.y = float(self.goal_y)
            req.initial_pose.position.z = 2.0
            self.spawn_cli.call_async(req)
            self.goal_spawned = True

    def close(self):
        try:
            t = Twist()
            t.linear.x = 0.0
            t.angular.z = 0.0
            self.cmd_pub.publish(t)
            self._spin(0.05)
        except Exception:
            pass

        try:
            if hasattr(self, "node") and self.node is not None:
                self.node.destroy_node()
                self.node = None
        except Exception:
            pass

    def _stop_robot(self, n=10):
        t = Twist()
        t.linear.x = 0.0
        t.angular.z = 0.0

        for _ in range(n):
            self.cmd_pub.publish(t)
            rclpy.spin_once(self.node, timeout_sec=0.01)
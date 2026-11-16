# env_teacher.py

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import rclpy
from geometry_msgs.msg import Twist
from std_srvs.srv import Empty

from env_core import RosNavCore
from env_utils import compute_reward

def load_safe_goals(path, clearance=0.5, limit=14.0, n_outer=2000, seed=0):
    V = np.array([list(map(float, l.split()[1:4]))
                  for l in open(path) if l.startswith("v ")], np.float32)

    # inside harsh mesh safe goals
    G = V[(np.abs(V[:, 0]) <= limit) & (np.abs(V[:, 1]) <= limit) & (V[:, 2] <= 0.2)]
    O = V[V[:, 2] > 0.4]

    if len(O):
        G = G[np.min(((G[:, None, :2] - O[None, :, :2]) ** 2).sum(2), axis=1) > clearance**2]

    # outside harsh region goals
    rng = np.random.default_rng(seed)
    P = rng.uniform(-limit, limit, size=(n_outer, 2)).astype(np.float32)

    hx = np.max(np.abs(V[:, 0]))
    hy = np.max(np.abs(V[:, 1]))

    P = P[(np.abs(P[:, 0]) > hx) | (np.abs(P[:, 1]) > hy)]

    if len(O):
        P = P[np.min(((P[:, None, :] - O[None, :, :2]) ** 2).sum(2), axis=1) > clearance**2]

    G2 = np.column_stack([P, np.zeros(len(P), dtype=np.float32)])

    # balance inside and outside
    if len(G2) > 0 and len(G) > len(G2):
        G = G[rng.choice(len(G), size=len(G2), replace=False)]

    G = np.vstack([G, G2])

    print("inside goals:", len(G) - len(G2))
    print("outside goals:", len(G2))
    print("total goals:", len(G))

    if len(G) == 0:
        raise RuntimeError("No safe goals found.")

    return G[:, :2]

class RosNavEnv(gym.Env):
    """
    Thin Gym wrapper around RosNavCore.

    - Defines observation_space and action_space for SB3.
    - Implements reset/step logic here, using RosNavCore for ROS I/O.
    """
    metadata = {"render_modes": []}

    def __init__(self, use_corruption=True):
        super().__init__()
        self.core = RosNavCore(use_corruption=use_corruption)

        self.safe_goals = load_safe_goals(
            "/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models/harsh_thin/meshes/harsh_collision.obj")
        # mirror shapes from core
        self.depth_h = self.core.depth_h
        self.depth_w = self.core.depth_w
        self.lidar_size = self.core.lidar_size
        self.prop_size = self.core.prop_size

        self.observation_space = spaces.Dict(
            { 
                "depth": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(1, self.depth_h, self.depth_w),
                    dtype=np.float32,
                ),
                "lidar": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.lidar_size,),
                    dtype=np.float32,
                ),
                "prop": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.prop_size,),
                    dtype=np.float32,
                ),
            }
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        core = self.core
        if seed is not None:
            core.rng.seed(seed)

        # stop old RL action before reset
        core._stop_robot()

        # reset Gazebo world
        if core.reset_cli.wait_for_service(timeout_sec=1.0):
            fut = core.reset_cli.call_async(Empty.Request())
            rclpy.spin_until_future_complete(core.node, fut, timeout_sec=2.0)

        # stop again after reset
        core._stop_robot()

        # only short settling time, not 20 seconds
        core._spin(1.0)

        # random goal

        #core.goal_x, core.goal_y = self.safe_goals[core.rng.randint(len(self.safe_goals))]

        # fixed goal from eval script, otherwise random goal
        if options is not None and "goal" in options:
            core.goal_x, core.goal_y = np.asarray(options["goal"], dtype=np.float32)
        else:
            core.goal_x, core.goal_y = self.safe_goals[core.rng.randint(len(self.safe_goals))]

       
        core._spawn_goal()
        core._spin(0.2)

        # reset RL-related state
        core.step_i = 0
        core.prev_dist = 20.0
        core.new_episode_randomization()
        obs, dist, hdiff, min_scan = core._obs()
        core.prev_min_scan = float(min_scan)

        return obs, {}

    def step(self, action):
        """
        Standard Gymnasium step:
          returns (obs, reward, terminated, truncated, info)
        """
        core = self.core
        core.step_i += 1

        twist = Twist()
        norm_lin = float(action[0])
        norm_ang = float(action[1])

        """norm_lin = 0.1
        norm_ang = 0.1"""

        twist.linear.x = (-0.0) + (core.v_max - (-0.0)) * (norm_lin + 1.0) / 2.0
        twist.angular.z = core.w_max * norm_ang
        core.cmd_pub.publish(twist)

        core._spin(core.dt)

        obs, dist, hdiff, min_scan = core._obs()
        prev_min_scan = float(core.prev_min_scan)

        r, done, trunc = compute_reward(
            core.hdiff,
            core.prev_dist,
            dist,
            core.roll,
            core.pitch,
            min_scan,
            prev_min_scan,          # <-- NEW
            core.step_i,
            max_steps=core.max_steps,
            max_safe=core.safe,
            )

        core.prev_dist = dist
        core.prev_min_scan = float(min_scan)   # <-- NEW

        
        info = {
            "dist": float(dist),
            "min_scan": float(min_scan),
            "roll": float(core.roll),
            "pitch": float(core.pitch),
            # success definition matches compute_reward: dist < 0.5 triggers success termination
            "is_success": bool(dist < 0.5) and bool(done),
        }

        return obs, r, done, trunc, info

    def close(self):
        self.core.close()
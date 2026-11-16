"""Teacher-only simulator collision-mesh features (never exposed to student)."""
import numpy as np
from scipy.spatial import cKDTree
from gymnasium import spaces
from env_teacher import RosNavEnv

MESH = "/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models/harsh/meshes/harsh_collision.obj"


class PrivNavEnv(RosNavEnv):
    def __init__(self, use_corruption=False):
        super().__init__(use_corruption=use_corruption)
        # The original environment uses this same mesh for valid goal locations.
        with open(MESH) as f:
            v = np.asarray([list(map(float, line.split()[1:4]))
                            for line in f if line.startswith("v ")], dtype=np.float32)
        if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
            raise ValueError("No 3-D vertices in Gazebo collision mesh: " + MESH)
        elevated = v[v[:, 2] > 0.4]  # Same obstacle-height threshold as env_teacher.py
        self.obstacles = cKDTree(elevated[:, :2]) if len(elevated) else None
        self.terrain = cKDTree(v[:, :2])
        self.heights = v[:, 2]
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            "priv": spaces.Box(-1., 1., shape=(2,), dtype=np.float32),
        })

    def _priv(self):
        # Extra privileged SOURCE: mesh geometry, not LiDAR or camera measurements.
        x, y, yaw = self.core.x, self.core.y, self.core.yaw
        pos = np.array([x, y], dtype=np.float32)
        dist = self.obstacles.query(pos)[0] if self.obstacles is not None else 3.5
        lookahead = pos + np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
        indices = self.terrain.query_ball_point(lookahead, r=1.0)
        roughness = float(np.std(self.heights[indices])) if indices else 0.0
        # Fixed, documented bounds; 0.25 m is a heuristic normalization scale.
        return np.array([2. * np.clip(dist / 3.5, 0., 1.) - 1.,
                         2. * np.clip(roughness / 0.25, 0., 1.) - 1.],
                        dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        obs["priv"] = self._priv()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        obs["priv"] = self._priv()
        return obs, reward, terminated, truncated, info

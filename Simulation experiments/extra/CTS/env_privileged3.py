"""UGV teacher-only summaries; the student and deployed model retain 3 inputs."""
import numpy as np
from gymnasium import spaces
from env_teacher import RosNavEnv


def privilege(obs, min_scan, rmax):
    """[front obstacle clearance, depth pixel variability], bounded for PPO."""
    distance = 2.0 * np.clip(float(min_scan) / max(float(rmax), 1e-6), 0., 1.) - 1.
    variability = float(np.std(obs['depth']))  # clean normalized image, [0,1]
    return np.array([distance, variability], dtype=np.float32)


class PrivNavEnv(RosNavEnv):
    def __init__(self, use_corruption=False):
        super().__init__(use_corruption=use_corruption)
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            'priv': spaces.Box(-1., 1., shape=(2,), dtype=np.float32),
        })

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        obs['priv'] = privilege(obs, self.core.prev_min_scan, self.core.scan_range_max)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        obs['priv'] = privilege(obs, info['min_scan'], self.core.scan_range_max)
        return obs, reward, terminated, truncated, info

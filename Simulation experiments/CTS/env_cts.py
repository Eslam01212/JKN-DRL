"""Alternate teacher and student episodes on one Gazebo robot (no ROS conflicts)."""
import numpy as np
from gymnasium import spaces
from env_privileged import PrivNavEnv


class CTSEnv(PrivNavEnv):
    def __init__(self):
        super().__init__(use_corruption=False)
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            'role': spaces.Box(0., 1., shape=(1,), dtype=np.float32),
        })
        self.next_teacher = True
        self.teacher_episode = True
        self.force_student = False

    def _role(self, obs):
        obs['role'] = np.array([float(self.teacher_episode)], dtype=np.float32)
        return obs

    def reset(self, **kwargs):
        if self.force_student:
            self.teacher_episode = False
        else:
            self.teacher_episode = self.next_teacher
            self.next_teacher = not self.next_teacher
        obs, info = super().reset(**kwargs)
        return self._role(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return self._role(obs), reward, terminated, truncated, info

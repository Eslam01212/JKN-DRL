"""CTS: teacher and student have JKN teacher-sized three-modality encoders.
Both share the SB3 PPO policy and critic heads; teacher additionally gets priv.
"""
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from nets_teacher import MultiModalExtractor
from nets_privileged import PrivilegedExtractor


class CTSExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        common = spaces.Dict({k: observation_space[k] for k in ('depth', 'lidar', 'prop')})
        privileged = spaces.Dict({**common.spaces, 'priv': observation_space['priv']})
        self.student = MultiModalExtractor(common, features_dim=features_dim)
        self.teacher = PrivilegedExtractor(privileged, features_dim=features_dim)

    def forward(self, obs):
        # Teacher and student PPO episodes are interleaved in ONE Gazebo instance.
        # A shared actor/critic processes whichever latent corresponds to the role.
        t = self.teacher(obs)
        s = self.student(obs)
        return torch.where(obs['role'][:, :1] > 0.5, t, s)

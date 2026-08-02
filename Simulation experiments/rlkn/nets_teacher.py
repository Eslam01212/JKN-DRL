import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MLPFusion(nn.Module):
    """
    Stable teacher fusion block used during PPO training.

    Important:
      - No GNN is used inside the PPO teacher.
      - The teacher learns with a simple MLP latent z.
      - The student can still use a GNN later during offline distillation.
    """

    def __init__(self, feat_dim: int = 32, z_dim: int = 64):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.z_dim = int(z_dim)

        self.net = nn.Sequential(
            nn.LayerNorm(3 * self.feat_dim),
            nn.Linear(3 * self.feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.z_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, fd: torch.Tensor, fl: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
        x = torch.cat([fd, fl, fp], dim=1)
        return self.net(x)


class MultiModalExtractor(BaseFeaturesExtractor):
    """
    Stable PPO teacher extractor with MLP-only fusion.

    Observation:
      depth : (B, C, H, W)
      lidar : (B, N)
      prop  : (B, P)

    Intermediate features:
      depth_encoder -> f_depth : (B, 32)
      lidar_encoder -> f_lidar : (B, 32)
      prop_encoder  -> f_prop  : (B, 32)

    PPO teacher latent:
      concat(f_depth, f_lidar, f_prop) -> MLP fusion -> z : (B, 64)

    This file intentionally removes GNN fusion from the PPO teacher.
    The GNN is used later only in the student/offline distillation stage.
    """

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 64):
        super().__init__(observation_space, features_dim)

        depth_space = observation_space["depth"]
        lidar_space = observation_space["lidar"]
        prop_space = observation_space["prop"]

        self.depth_c = int(depth_space.shape[0])
        self.depth_h = int(depth_space.shape[1])
        self.depth_w = int(depth_space.shape[2])
        self.lidar_n = int(lidar_space.shape[0])
        self.prop_n = int(prop_space.shape[0])

        self.feat_dim = 32
        self._features_dim = int(features_dim)

        # Depth branch: depth image -> 32 features.
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(self.depth_c, 16, kernel_size=5, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, self.feat_dim),
            nn.ReLU(inplace=True),
        )

        # LiDAR branch: lidar scan -> 32 features.
        self.lidar_encoder = nn.Sequential(
            nn.Linear(self.lidar_n, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, self.feat_dim),
            nn.ReLU(inplace=True),
        )

        # Proprioception branch: robot state -> 32 features.
        self.prop_encoder = nn.Sequential(
            nn.Linear(self.prop_n, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, self.feat_dim),
            nn.ReLU(inplace=True),
        )

        # Stable MLP fusion for PPO teacher training.
        # No graph, no adjacency, no message passing.
        self.fuse = MLPFusion(
            feat_dim=self.feat_dim,
            z_dim=self._features_dim,
        )

    def encode_modalities(self, obs):
        depth = obs["depth"]
        lidar = obs["lidar"]
        prop = obs["prop"]

        if depth.dim() != 4:
            raise ValueError(f"Expected depth tensor (B,C,H,W), got {tuple(depth.shape)}")
        if lidar.dim() != 2:
            raise ValueError(f"Expected lidar tensor (B,N), got {tuple(lidar.shape)}")
        if prop.dim() != 2:
            raise ValueError(f"Expected prop tensor (B,P), got {tuple(prop.shape)}")

        f_depth = self.depth_encoder(depth)      # (B,32)
        f_lidar = self.lidar_encoder(lidar)      # (B,32)
        f_prop = self.prop_encoder(prop)         # (B,32)
        return f_depth, f_lidar, f_prop

    def forward_all(self, obs):
        f_depth, f_lidar, f_prop = self.encode_modalities(obs)
        z = self.fuse(f_depth, f_lidar, f_prop)

        # Return only PPO-teacher targets. No H/A/alpha because this teacher has no GNN.
        return z, f_depth, f_lidar, f_prop

    def forward(self, obs):
        return self.forward_all(obs)[0]

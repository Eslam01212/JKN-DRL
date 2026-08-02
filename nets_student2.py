import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class SmallMLPFusion(nn.Module):
    def __init__(self, feat_dim: int = 32, z_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.last_H = None
        self.last_A = None
        self.last_alpha = None

        self.net = nn.Sequential(
            nn.LayerNorm(3 * feat_dim),
            nn.Linear(3 * feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, z_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, fd, fl, fp):
        x = torch.cat([fd, fl, fp], dim=1)
        return self.net(x)
    
class StudentFusion(nn.Module):
    """
    Very lightweight student fusion network.

    Observation:
      depth : (B, 1, H, W)
      lidar : (B, N)
      prop  : (B, 6)

    Outputs:
      z  : (B, 64)
      fd : (B, 32)
      fl : (B, 32)
      fp : (B, 32)

    GNN:
      96 scalar nodes = 32 depth + 32 lidar + 32 proprioceptive
    """

    def __init__(
        self,
        z_dim: int = 64,
        feat_dim: int = 32,
        pool_hw=(8, 10),
        lidar_size: int = 180,
        prop_size: int = 6,
    ):
        super().__init__()

        self.z_dim = int(z_dim)
        self.feat_dim = int(feat_dim)
        self.depth_c = 1
        self.lidar_size = int(lidar_size)
        self.prop_size = int(prop_size)

        ph, pw = int(pool_hw[0]), int(pool_hw[1])
        self.depth_pool = nn.AdaptiveAvgPool2d((ph, pw))

        # More lightweight than the teacher: pool depth directly -> 32.
        self.depth_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.depth_c * ph * pw, self.feat_dim),
            nn.ReLU(inplace=True),
        )

        # More lightweight student LiDAR encoder: single layer -> 32.
        self.lidar_mlp = nn.Sequential(
            nn.Linear(self.lidar_size, self.feat_dim),
            nn.ReLU(inplace=True),
        )

        # More lightweight student proprioceptive encoder: single layer -> 32.
        self.prop_mlp = nn.Sequential(
            nn.Linear(self.prop_size, self.feat_dim),
            nn.ReLU(inplace=True),
        )

        
        self.fuse = SmallMLPFusion(
            z_dim=self.z_dim,
            feat_dim=self.feat_dim,
            hidden_dim=64,
        )

    def forward(self, depth: torch.Tensor, lidar: torch.Tensor, prop: torch.Tensor):
        if depth.dim() != 4:
            raise ValueError(f"Expected depth tensor (B,1,H,W), got {tuple(depth.shape)}")
        if depth.size(1) != 1:
            raise ValueError(f"StudentFusion expects one depth channel, got {depth.size(1)}")
        if lidar.dim() != 2:
            raise ValueError(f"Expected lidar tensor (B,N), got {tuple(lidar.shape)}")
        if prop.dim() != 2:
            raise ValueError(f"Expected prop tensor (B,P), got {tuple(prop.shape)}")

        fd = self.depth_mlp(self.depth_pool(depth))  # (B,32)
        fl = self.lidar_mlp(lidar)                   # (B,32)
        fp = self.prop_mlp(prop)                     # (B,32)

        z = self.fuse(fd, fl, fp)                    # (B,64)

        return (
            z,
            fd,
            fl,
            fp,
            self.fuse.last_H,
            self.fuse.last_A,
            self.fuse.last_alpha,
        )


class StudentExtractor(BaseFeaturesExtractor):
    """
    SB3-compatible extractor that returns only z.
    """

    def __init__(self, observation_space: spaces.Dict, student_ckpt: str, features_dim: int = 64):
        super().__init__(observation_space, features_dim)

        lidar_space = observation_space["lidar"]
        prop_space = observation_space["prop"]

        ckpt = torch.load(student_ckpt, map_location="cpu")

        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            z_dim = int(ckpt.get("z_dim", features_dim))
            feat_dim = int(ckpt.get("feat_dim", 32))
            pool_hw = tuple(ckpt.get("pool_hw", (8, 10)))
            state_dict = ckpt["state_dict"]
        else:
            z_dim = int(features_dim)
            feat_dim = 32
            pool_hw = (8, 10)
            state_dict = ckpt

        lidar_size = int(lidar_space.shape[0])
        prop_size = int(prop_space.shape[0])

        self.student = StudentFusion(
            z_dim=z_dim,
            feat_dim=feat_dim,
            pool_hw=pool_hw,
            lidar_size=lidar_size,
            prop_size=prop_size,
        )

        self.student.load_state_dict(state_dict, strict=True)
        self.student.eval()

        self._features_dim = z_dim

        for p in self.student.parameters():
            p.requires_grad = False

    def forward(self, obs):
        depth = obs["depth"]

        if depth.dim() != 4:
            raise ValueError(f"Expected depth tensor (B,C,H,W), got {tuple(depth.shape)}")

        # Student uses one depth channel only.
        if depth.size(1) > 1:
            depth = depth[:, :1, :, :]

        out = self.student(depth, obs["lidar"], obs["prop"])
        return out[0]


class MultiModalExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict, features_dim: int = 64):
        super().__init__(observation_space, features_dim)

        self.student = StudentFusion(
            z_dim=features_dim,
            feat_dim=32,
            lidar_size=observation_space["lidar"].shape[0],
            prop_size=observation_space["prop"].shape[0],
        )

    def forward(self, obs):
        return self.student(obs["depth"], obs["lidar"], obs["prop"])[0]
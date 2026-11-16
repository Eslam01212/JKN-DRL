"""Original JKN teacher branches plus a teacher-only scalar-summary branch."""
import torch
from torch import nn
from nets_teacher import MultiModalExtractor


class PrivilegedExtractor(MultiModalExtractor):
    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        # Same two-layer structure as the existing proprioception encoder.
        self.priv_encoder = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(inplace=True),
            nn.Linear(32, self.feat_dim), nn.ReLU(inplace=True),
        )
        self.fuse.net[0] = nn.LayerNorm(4 * self.feat_dim)
        self.fuse.net[1] = nn.Linear(4 * self.feat_dim, 128)

    def forward_all(self, obs):
        fd, fl, fp = self.encode_modalities(obs)
        fpriv = self.priv_encoder(obs['priv'])
        z = self.fuse.net(torch.cat((fd, fl, fp, fpriv), dim=1))
        return z, fd, fl, fp

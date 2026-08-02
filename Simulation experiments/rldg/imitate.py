#!/usr/bin/env python3
import os, glob, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from nets_student2 import StudentFusion

DATA = "./_sup_action"
OUT = "./bc_action_student.pt"
SEED = 42
EPOCHS = 200
BATCH = 512
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class ActionStudent(nn.Module):
    def __init__(self, lidar_size=180, prop_size=6):
        super().__init__()
        self.fusion = StudentFusion(z_dim=64, feat_dim=32, lidar_size=lidar_size, prop_size=prop_size)
        self.head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 2), nn.Tanh(),
        )

    def forward(self, depth, lidar, prop):
        z = self.fusion(depth, lidar, prop)[0]
        return self.head(z)


def chunks():
    files = sorted(glob.glob(f"{DATA}/d_*.npy"))
    if not files:
        raise FileNotFoundError(f"No dataset chunks found in {DATA}")
    ids = [os.path.basename(f)[2:7] for f in files]
    return ids


def main():
    seed_all(SEED)
    ids = chunks()
    l0 = np.load(f"{DATA}/l_{ids[0]}.npy", mmap_mode="r")
    p0 = np.load(f"{DATA}/p_{ids[0]}.npy", mmap_mode="r")

    model = ActionStudent(lidar_size=l0.shape[1], prop_size=p0.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    for ep in range(1, EPOCHS + 1):
        random.shuffle(ids)
        losses = []
        model.train()

        for cid in ids:
            d = torch.from_numpy(np.load(f"{DATA}/d_{cid}.npy")).float()
            l = torch.from_numpy(np.load(f"{DATA}/l_{cid}.npy")).float()
            p = torch.from_numpy(np.load(f"{DATA}/p_{cid}.npy")).float()
            a = torch.from_numpy(np.load(f"{DATA}/a_{cid}.npy")).float()

            loader = DataLoader(TensorDataset(d, l, p, a), batch_size=BATCH, shuffle=True, drop_last=False)
            for bd, bl, bp, ba in loader:
                bd, bl, bp, ba = bd.to(DEVICE), bl.to(DEVICE), bp.to(DEVICE), ba.to(DEVICE)
                pred = model(bd, bl, bp)
                loss = loss_fn(pred, ba)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))

        print(f"[epoch {ep:03d}/{EPOCHS}] loss={np.mean(losses):.6f}")

    torch.save({
        "state_dict": model.state_dict(),
        "lidar_size": int(l0.shape[1]),
        "prop_size": int(p0.shape[1]),
        "epochs": EPOCHS,
        "batch": BATCH,
        "lr": LR,
    }, OUT)
    print("[saved]", OUT)


if __name__ == "__main__":
    main()

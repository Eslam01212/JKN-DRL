#!/usr/bin/env python3
import glob, numpy as np, torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from nets_student2 import StudentFusion

DATA = "./_sup_latent"
OUT = "./student_fusion.pt"
EPOCHS = 200
SAVE_EVERY = 10
BATCH = 512
LR = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_chunk(i):
    L = lambda k: np.load(f"{DATA}/{k}_{i:05d}.npy")
    return [L(k) for k in ["d", "l", "p", "z"]]


def main():
    chunks = len(glob.glob(f"{DATA}/d_*.npy"))
    assert chunks > 0, f"No dataset chunks found in {DATA}"

    d, l, p, z = load_chunk(0)
    student = StudentFusion(z_dim=z.shape[1], feat_dim=32, lidar_size=l.shape[1], prop_size=p.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best = 1e18

    for ep in range(1, EPOCHS + 1):
        total = num = 0
        for ci in range(chunks):
            d, l, p, z = [torch.from_numpy(x).float() for x in load_chunk(ci)]
            dl = DataLoader(TensorDataset(d, l, p, z), BATCH, shuffle=True, drop_last=False)
            for d, l, p, z in dl:
                d, l, p, z = d.to(DEVICE), l.to(DEVICE), p.to(DEVICE), z.to(DEVICE)
                pred = student(d, l, p)[0]
                loss = loss_fn(pred, z)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                total += float(loss.item()) * len(d); num += len(d)

        mse = total / max(1, num)
        print(f"[student supervised {ep:03d}] mse={mse:.6f}")
        if ep % SAVE_EVERY == 0 and  mse < best:
            best = mse
            torch.save({
                "z_dim": int(z.shape[1]),
                "feat_dim": 32,
                "pool_hw": (8, 10),
                "state_dict": student.state_dict(),
                "mse": float(mse),
                "epoch": ep,
            }, OUT)
            print("[best student saved]", OUT)

    print("[done]", OUT)


if __name__ == "__main__":
    main()

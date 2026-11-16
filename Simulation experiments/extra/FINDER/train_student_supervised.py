#!/usr/bin/env python3
import glob, argparse, os, numpy as np, torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from gymnasium import spaces
from nets_teacher import MultiModalExtractor

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
SEED = parser.parse_args().seed
DATA = f"./_sup_latent/seed_{SEED}"
OUT = f"./models/seed_{SEED}/teacher_arch/student_fusion.pt"
EPOCHS = 100
SAVE_EVERY = 10
BATCH = 512
LR = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_chunk(i):
    L = lambda k: np.load(f"{DATA}/{k}_{i:05d}.npy")
    return [L(k) for k in ["d", "l", "p", "z"]]


def main():
    np.random.seed(SEED); torch.manual_seed(SEED)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    chunks = len(glob.glob(f"{DATA}/d_*.npy"))
    assert chunks > 0, f"No dataset chunks found in {DATA}"

    d, l, p, z = load_chunk(0)
    obs_space = spaces.Dict({
        "depth": spaces.Box(-1.0, 1.0, shape=d.shape[1:], dtype=np.float32),
        "lidar": spaces.Box(-1.0, 1.0, shape=l.shape[1:], dtype=np.float32),
        "prop": spaces.Box(-1.0, 1.0, shape=p.shape[1:], dtype=np.float32),
    })
    student = MultiModalExtractor(obs_space, features_dim=z.shape[1]).to(DEVICE)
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
                pred = student({"depth": d, "lidar": l, "prop": p})
                loss = loss_fn(pred, z)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                total += float(loss.item()) * len(d); num += len(d)

        mse = total / max(1, num)
        print(f"[student supervised {ep:03d}] mse={mse:.6f}")
        if ep % SAVE_EVERY == 0 and  mse < best:
            best = mse
            torch.save({
                "features_dim": int(z.shape[1]),
                "feat_dim": int(student.feat_dim),
                "state_dict": student.state_dict(),
                "mse": float(mse),
                "epoch": ep,
            }, OUT)
            print("[best student saved]", OUT)

    print("[done]", OUT)


if __name__ == "__main__":
    main()

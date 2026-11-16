#!/usr/bin/env python3
import glob, argparse, numpy as np, torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from nets_student2 import StudentFusion

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--mode", choices=("modality", "fused", "both"), default="both")
parser.add_argument("--epochs", type=int, default=100)
args = parser.parse_args()
SEED, MODE = args.seed, args.mode
DATA = f"./_sup_latent/seed_{SEED}"
OUT = f"./models/seed_{SEED}/student_fusion.pt"  # Existing swap/fine-tuning compatibility
OUT_MODE = f"./models/seed_{SEED}/student_fusion_{MODE}.pt"
EPOCHS = args.epochs  # Original code: 100; manuscript reports 200.
SAVE_EVERY = 10
BATCH = 512
LR = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_chunk(i):
    L = lambda k: np.load(f"{DATA}/{k}_{i:05d}.npy")
    keys = ["d", "l", "p", "z"] + (["fd", "fl", "fp"] if MODE != "fused" else [])
    return [L(k) for k in keys]


def main():
    np.random.seed(SEED); torch.manual_seed(SEED)
    chunks = len(glob.glob(f"{DATA}/d_*.npy"))
    assert chunks > 0, f"No dataset chunks found in {DATA}"

    d, l, p, z, *_ = load_chunk(0)
    student = StudentFusion(z_dim=z.shape[1], feat_dim=32, lidar_size=l.shape[1], prop_size=p.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best = 1e18

    for ep in range(1, EPOCHS + 1):
        total = num = 0
        for ci in range(chunks):
            arrays = [torch.from_numpy(x).float() for x in load_chunk(ci)]
            dl = DataLoader(TensorDataset(*arrays), BATCH, shuffle=True, drop_last=False)
            for batch in dl:
                d, l, p, z, *targets = [x.to(DEVICE) for x in batch]
                z_s, fd_s, fl_s, fp_s = student(d, l, p)[:4]
                # Paper Eq. (6): (lambda_z, lambda_D, lambda_l, lambda_p)
                #                    = (1.0, 0.5, 0.5, 0.5)
                fused_loss = loss_fn(z_s, z) if MODE != "modality" else 0.0
                modality_loss = (loss_fn(fd_s, targets[0]) +
                                 loss_fn(fl_s, targets[1]) +
                                 loss_fn(fp_s, targets[2])) if MODE != "fused" else 0.0
                loss = fused_loss + 0.5 * modality_loss if MODE == "both" else (
                    0.5 * modality_loss if MODE == "modality" else fused_loss)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                total += float(loss.item()) * len(d); num += len(d)

        mse = total / max(1, num)
        print(f"[student {MODE} {ep:03d}] loss={mse:.6f}")
        if ep % SAVE_EVERY == 0 and  mse < best:
            best = mse
            ckpt = {
                "z_dim": int(z.shape[1]),
                "feat_dim": 32,
                "pool_hw": (8, 10),
                "state_dict": student.state_dict(),
                "mse": float(mse),
                "epoch": ep,
            }
            torch.save(ckpt, OUT)
            torch.save(ckpt, OUT_MODE)
            print("[best student saved]", OUT_MODE)

    print("[done]", OUT, OUT_MODE)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train JKN-sized StudentFusion and fresh actor through action MSE only."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from stable_baselines3 import PPO
from nets_teacher import MultiModalExtractor
from nets_student2 import StudentExtractor, StudentFusion

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--teacher-root', type=Path, default=ROOT.parent / 'teacher_only_corrupt' / 'PPO_teacher_corruption')
    a = p.parse_args()
    if a.epochs < 1 or a.batch < 1 or a.lr <= 0:
        p.error('epochs, batch, and lr must be positive')
    teacher_file = a.teacher_root / f'seed_{a.seed}' / 'PPO_teacher_best.zip'
    data = ROOT.parent / "MSVIPER" / "_sup_action" / f"seed_{a.seed}"
    if not teacher_file.is_file():
        raise FileNotFoundError(f'Teacher missing: {teacher_file}')
    n_chunks = 40  # 200,000 samples / 5,000 per chunk
    for k in 'dlpa':
        if len(list(data.glob(f'{k}_*.npy'))) != n_chunks:
            raise RuntimeError(f'Incomplete dataset: {k}')

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = ROOT / 'models' / f'seed_{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    weights = (out / 'student_action.pt').resolve()
    model = PPO.load(str(teacher_file), device=device)
    fusion = StudentFusion(z_dim=64, feat_dim=32,
                           lidar_size=model.observation_space['lidar'].shape[0],
                           prop_size=model.observation_space['prop'].shape[0])
    torch.save({'state_dict': fusion.state_dict(), 'z_dim': 64,
                'feat_dim': 32, 'pool_hw': (8, 10)}, weights)
    kwargs = dict(model.policy_kwargs)
    kwargs['features_extractor_class'] = StudentExtractor
    kwargs['features_extractor_kwargs'] = {'student_ckpt': str(weights), 'features_dim': 64}
    student = model.policy.__class__(model.observation_space, model.action_space,
                                     lr_schedule=lambda _: a.lr, **kwargs).to(device)
    student.features_extractor.student.requires_grad_(True)
    student.train()
    student.optimizer = torch.optim.Adam(student.parameters(), lr=a.lr, eps=1e-5)
    best_mse, best_state = float('inf'), None
    for epoch in range(1, a.epochs + 1):
        total = count = 0
        for ci in range(n_chunks):
            arrays = [torch.from_numpy(np.load(data / f'{k}_{ci:05d}.npy')).float() for k in 'dlpa']
            for depth, lidar, prop, target in DataLoader(
                    TensorDataset(*arrays), batch_size=a.batch, shuffle=True):
                obs = {'depth': depth.to(device), 'lidar': lidar.to(device),
                       'prop': prop.to(device)}
                target = target.to(device)
                predicted = student._predict(obs, deterministic=True)
                loss = F.mse_loss(predicted, target)
                student.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                student.optimizer.step()
                total += float(loss.item()) * len(target)
                count += len(target)
        mse = total / max(1, count)
        print(f'[seed {a.seed} epoch {epoch}/{a.epochs}] action MSE={mse:.6f}', flush=True)
        if mse < best_mse:
            best_mse = mse
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state)
    torch.save({'state_dict': student.features_extractor.student.state_dict(),
                'z_dim': 64, 'feat_dim': 32, 'pool_hw': (8, 10)}, weights)
    model.policy = student
    model.policy_kwargs = kwargs
    model.num_timesteps = 0
    destination = out / 'PPO_action_student_bc.zip'
    model.save(str(destination))
    print(f'[saved] {destination}; required extractor checkpoint: {weights}')

if __name__ == '__main__':
    main()

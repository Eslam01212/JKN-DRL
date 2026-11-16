#!/usr/bin/env python3
"""Train a fresh teacher-architecture student and actor through action MSE only."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from stable_baselines3 import PPO
from nets_teacher import MultiModalExtractor

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--teacher-root', type=Path, default=ROOT.parent / 'JKN' / 'models')
    a = p.parse_args()
    if a.epochs < 1 or a.batch < 1 or a.lr <= 0:
        p.error('epochs, batch, and lr must be positive')
    teacher_file = a.teacher_root / f'seed_{a.seed}' / 'PPO_teacher_best.zip'
    data = ROOT / '_sup_action' / f'seed_{a.seed}'
    if not teacher_file.is_file():
        raise FileNotFoundError(f'Teacher missing: {teacher_file}')
    marker = data / 'complete.txt'
    if not marker.is_file():
        raise FileNotFoundError(f'Dataset incomplete: {marker}')
    samples, chunk = map(int, marker.read_text().split())
    n_chunks = (samples + chunk - 1) // chunk
    for k in 'dlpa':
        if len(list(data.glob(f'{k}_*.npy'))) != n_chunks:
            raise RuntimeError(f'Incomplete dataset: {k}')

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = ROOT / 'models' / f'seed_{a.seed}' / 'teacher_arch'
    out.mkdir(parents=True, exist_ok=True)
    model = PPO.load(str(teacher_file), device=device)
    kwargs = dict(model.policy_kwargs)
    kwargs['features_extractor_class'] = MultiModalExtractor
    kwargs['features_extractor_kwargs'] = {'features_dim': 64}
    student = model.policy.__class__(model.observation_space, model.action_space,
                                     lr_schedule=lambda _: a.lr, **kwargs).to(device)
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
    model.policy = student
    model.policy_kwargs = kwargs
    model.num_timesteps = 0
    destination = out / 'PPO_action_student_bc.zip'
    model.save(str(destination))
    print(f'[saved] {destination}; extractor weights embedded in PPO ZIP')

if __name__ == '__main__':
    main()

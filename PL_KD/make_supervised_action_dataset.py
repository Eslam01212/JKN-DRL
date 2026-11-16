#!/usr/bin/env python3
"""Pretrained clean teacher: paired degraded student observations and teacher actions."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv
from env_utils import sample_depth_aug, augment_depth_norm, augment_lidar_norm, augment_prop_norm
from nets_teacher import MultiModalExtractor  # required by PPO.load

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--samples', type=int, default=200_000)
    p.add_argument('--chunk', type=int, default=5_000)
    p.add_argument('--teacher-root', type=Path, default=ROOT.parent / 'JKN' / 'models')
    a = p.parse_args()
    if a.samples <= 0 or a.chunk <= 0:
        p.error('samples and chunk must be positive')
    checkpoint = a.teacher_root / f'seed_{a.seed}' / 'PPO_teacher_best.zip'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Existing teacher missing: {checkpoint}')
    os.environ['ROS_DOMAIN_ID'] = '21'
    os.environ['GAZEBO_MASTER_URI'] = 'http://127.0.0.1:11346'
    rng = np.random.RandomState(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dest = ROOT / '_sup_action' / f'seed_{a.seed}'
    dest.mkdir(parents=True, exist_ok=True)
    for k in 'dlpa':
        for old in dest.glob(f'{k}_*.npy'):
            old.unlink()
    (dest / 'complete.txt').unlink(missing_ok=True)

    env = RosNavEnv(use_corruption=False)
    try:
        teacher = PPO.load(str(checkpoint), device='cuda' if torch.cuda.is_available() else 'cpu')
        obs, _ = env.reset(seed=a.seed)
        profile = sample_depth_aug(rng)
        for ci, start in enumerate(range(0, a.samples, a.chunk)):
            n = min(a.chunk, a.samples - start)
            arrays = {
                k: np.empty((n, *env.observation_space[name].shape), np.float32)
                for k, name in (('d', 'depth'), ('l', 'lidar'), ('p', 'prop'))
            }
            arrays['a'] = np.empty((n, *env.action_space.shape), np.float32)
            for i in range(n):
                arrays['a'][i], _ = teacher.predict(obs, deterministic=True)  # clean teacher target
                #arrays['d'][i] = augment_depth_norm(obs['depth'], profile, rng)
                #arrays['l'][i] = augment_lidar_norm(obs['lidar'], profile, rng)
                #arrays['p'][i] = augment_prop_norm(obs['prop'], profile, rng)
                arrays['d'][i] = obs['depth']
                arrays['l'][i] = obs['lidar']
                arrays['p'][i] = obs['prop']
                action, _ = teacher.predict(obs, deterministic=False)  # JKN exploratory rollout
                obs, _, done, trunc, _ = env.step(action)
                if done or trunc:
                    obs, _ = env.reset()
                    profile = sample_depth_aug(rng)
            for k, value in arrays.items():
                np.save(dest / f'{k}_{ci:05d}.npy', value)
            print(f'[seed {a.seed}] {start+n}/{a.samples} action labels', flush=True)
        (dest / 'complete.txt').write_text(f'{a.samples} {a.chunk}\n')
    finally:
        env.close()

if __name__ == '__main__':
    main()

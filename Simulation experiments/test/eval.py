#!/usr/bin/env python3
"""Identical 100-goal corrupted-sensing trials; mean +/- SD across available seeds."""
import csv, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'JKN'), str(ROOT / 'MSVIPER')]
os.environ.setdefault('ROS_DOMAIN_ID', '21')
os.environ.setdefault('GAZEBO_MASTER_URI', 'http://127.0.0.1:11346')

from env_teacher import RosNavEnv
from nets_student2 import StudentExtractor, StudentFusion
from nets_teacher import MultiModalExtractor  # needed when loading teacher-sized policies
from tree import TreePolicy
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# A PPO ZIP already contains the trained extractor weights; avoid old absolute .pt paths.
def portable_student(self, space, student_ckpt=None, features_dim=64):
    BaseFeaturesExtractor.__init__(self, space, features_dim)
    self.student = StudentFusion(z_dim=features_dim,
        lidar_size=space['lidar'].shape[0], prop_size=space['prop'].shape[0])
StudentExtractor.__init__ = portable_student

# Fine-tuned checkpoints can have heads-only optimizer state; inference does not need it.
_original = torch.optim.Optimizer.load_state_dict
def load_optimizer(self, state):
    try:
        return _original(self, state)
    except ValueError:
        return None
torch.optim.Optimizer.load_state_dict = load_optimizer

PATHS = {
    'PL-KD':      'PL_KD/models/seed_{}/teacher_arch/PPO_action_student_bc.zip',
    'JKN':        'JKN/models/seed_{}/PPO_student_best.zip',
    'JKN-fused':  'JKN/models/seed_{}/loss_ablation/fused/PPO_student_best.zip',
    'JKN-modal':  'JKN/models/seed_{}/loss_ablation/modality/PPO_student_best.zip',
    'CTS':        'CTS/models/seed_{}/PPO_student_best.zip',
    'RLKN':       'RLKN/models/seed_{}/PPO_action_student_bc.zip',
    'MSVIPER':    'MSVIPER/models/seed_{}/msviper_tree.pkl',
    'PPO-S':      'student_only_corrupt/PPO_student_only/seed_{}/PPO_student_best.zip',
    'PPO-T':      'teacher_only_corrupt/PPO_teacher_corruption/seed_{}/PPO_teacher_best.zip',
    'PPO-T*':     'JKN/models/seed_{}/PPO_teacher_best.zip',
}
SEEDS = (12, 42, 123)
N = 100

def load(path):
    if path.suffix == '.pkl':
        model = TreePolicy.load(path)
        state = model.model.tree_.__getstate__()
        mb = (state['nodes'].nbytes + state['values'].nbytes) / 2**20
    else:
        model = PPO.load(str(path), device='cpu', print_system_info=False)
        mb = sum(p.numel() * p.element_size() for p in model.policy.parameters()) / 2**20
    return model, mb

def test(model, is_tree, env, goals):
    wins, tilts, times, rewards = 0, [], [], []
    for i, goal in enumerate(goals):
        obs, _ = env.reset(seed=10000 + i, options={'goal': goal})
        ep_tilt, ep_time, total = [], [], 0.0
        while True:
            t = time.perf_counter()
            action = model.predict(obs) if is_tree else model.predict(obs, deterministic=True)[0]
            ep_time.append((time.perf_counter() - t) * 1000)
            obs, reward, done, trunc, info = env.step(action)
            ep_tilt.append(np.degrees(np.hypot(info['roll'], info['pitch'])))
            total += float(reward)
            if done or trunc:
                break
        wins += bool(info['is_success'])
        if info['is_success']:
            tilts.append(float(np.mean(ep_tilt)))
        times.append(float(np.mean(ep_time)))
        rewards.append(total)
    return [100 * wins / len(goals), np.mean(tilts) if tilts else np.nan,
            np.mean(times), np.mean(rewards)]

def main():
    available = [(name, seed, ROOT / pattern.format(seed))
                 for name, pattern in PATHS.items() for seed in SEEDS
                 if (ROOT / pattern.format(seed)).is_file()]
    if not available:
        print('No finished model checkpoints found.')
        return
    env = RosNavEnv(use_corruption=True)
    try:
        if not env.core.reset_cli.wait_for_service(timeout_sec=10):
            raise RuntimeError('Gazebo /reset_world service unavailable')
        goals_file = HERE / 'goals_100.npy'
        if goals_file.exists():
            goals = np.load(goals_file)
        else:
            indices = np.random.default_rng(2026).choice(len(env.safe_goals), N, replace=False)
            goals = env.safe_goals[indices]
            np.save(goals_file, goals)
        assert goals.shape == (N, 2)
        rows = []
        for name, seed, path in available:
            print(f'Running {name} seed {seed}: {N} trials', flush=True)
            model, mb = load(path)  # Loading errors are intentional: do not silently skip.
            sr, tm, it, ret = test(model, path.suffix == '.pkl', env, goals)
            rows.append(dict(method=name, seed=seed, SR=sr, TM=tm, IT=it, Reward=ret, MF=mb))
            with open(HERE / 'per_seed.csv', 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader(); writer.writerows(rows)
            print(f'  SR={sr:.1f}% TM={tm:.2f}deg IT={it:.2f}ms', flush=True)
        print('\nMethod          Seeds    SR (%)       TM (deg)      IT (ms)       MF (MiB)')
        summary = []
        for name in PATHS:
            rs = [r for r in rows if r['method'] == name]
            if not rs: continue
            def stats(key):
                x = np.array([r[key] for r in rs], float)
                x = x[np.isfinite(x)]
                return f'{x.mean():.2f}±{x.std(ddof=1):.2f}' if len(x) > 1 else (f'{x[0]:.2f}±NA' if len(x) else 'NA')
            summary.append(dict(method=name, seeds=len(rs), SR=stats('SR'), TM=stats('TM'),
                                IT=stats('IT'), MF=stats('MF')))
            print(f'{name:15} {len(rs)}/3     {stats("SR"):13} {stats("TM"):13} {stats("IT"):13} {stats("MF")}')
        with open(HERE / 'summary.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=summary[0].keys())
            writer.writeheader(); writer.writerows(summary)
    finally:
        env.close()

if __name__ == '__main__':
    main()

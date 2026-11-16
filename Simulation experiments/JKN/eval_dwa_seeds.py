#!/usr/bin/env python3
"""Evaluate DWA-Acc/Fst: 3 evaluation seeds x 100 shared goals (no training)."""
import csv
import os
import time
from pathlib import Path

import numpy as np
from env_teacher import RosNavEnv
from eval_dwa import dwa
from eval_dwa_fast import dwa_fast

ROOT = Path(__file__).resolve().parent
SEEDS = (12, 42, 123)
METHODS = {'DWA-Acc': dwa, 'DWA-Fst': dwa_fast}
N = 100


def save_csv(name, rows, cols):
    with (ROOT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    os.environ.setdefault('ROS_DOMAIN_ID', '21')
    os.environ.setdefault('GAZEBO_MASTER_URI', 'http://127.0.0.1:11346')
    env = RosNavEnv(use_corruption=True)
    results = []
    try:
        path = ROOT / 'goals_100.npy'  # shared with test/eval.py
        if path.exists():
            goals = np.load(path)
            if goals.shape != (N, 2):
                raise ValueError(f'{path}: expected shape ({N}, 2)')
        else:
            rng = np.random.default_rng(2026)
            goals = env.safe_goals[rng.choice(len(env.safe_goals), N,
                                               replace=len(env.safe_goals) < N)]
            np.save(path, goals)
        for name, policy in METHODS.items():
            for seed in SEEDS:
                wins, tilts, times = 0, [], []
                for i, goal in enumerate(goals):
                    obs, _ = env.reset(seed=seed + i, options={'goal': goal})
                    episode_tilts, episode_times = [], []
                    for _ in range(1000):
                        t0 = time.perf_counter()
                        action = policy(obs)
                        episode_times.append((time.perf_counter() - t0) * 1000)
                        obs, _, done, truncated, info = env.step(action)
                        episode_tilts.append(np.degrees(np.hypot(info['roll'], info['pitch'])))
                        if done or truncated:
                            if info.get('is_success', False):
                                wins += 1
                                tilts.append(float(np.mean(episode_tilts)))
                            break
                    times.append(float(np.mean(episode_times)))
                row = {'method': name, 'seed': seed, 'SR': wins,  # N=100
                       'TM': float(np.mean(tilts)) if tilts else float('nan'),
                       'IT_ms': float(np.mean(times))}
                results.append(row)
                print(row, flush=True)
                save_csv('dwa_per_seed.csv', results, ['method', 'seed', 'SR', 'TM', 'IT_ms'])
    finally:
        env.close()

    summary = []
    for name in METHODS:
        group = [r for r in results if r['method'] == name]
        row = {'method': name, 'n_seeds': len(group)}
        for key in ('SR', 'TM', 'IT_ms'):
            values = np.array([r[key] for r in group], dtype=float)
            values = values[np.isfinite(values)]
            row[f'{key}_mean'] = float(values.mean()) if len(values) else float('nan')
            row[f'{key}_sd'] = float(values.std(ddof=1)) if len(values) > 1 else float('nan')
        summary.append(row)
        print('SUMMARY:', row)
    save_csv('dwa_summary.csv', summary, list(summary[0]))


if __name__ == '__main__':
    main()

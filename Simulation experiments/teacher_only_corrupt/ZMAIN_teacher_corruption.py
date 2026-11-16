#!/usr/bin/env python3
"""Corrupted-observation PPO teacher only; three sequential seeds, no KD."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

for seed in (42, 123):
    print(f"\n=== PPO teacher (corrupted), seed {seed} ===", flush=True)
    subprocess.run(
        [sys.executable, "ppo_teacher_corruption.py", "--seed", str(seed)],
        cwd=ROOT, check=True,
    )

print("\nCompleted teacher-only PPO for seeds 12, 42, 123.")

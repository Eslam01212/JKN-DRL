#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent

# Seed 12
subprocess.run([PY, "ppo_student_corruption.py", "--seed", "42"], cwd=ROOT, check=True)
subprocess.run([PY, "ppo_student_corruption.py", "--seed", "123"], cwd=ROOT, check=True)

print("\nCorrupted student-only PPO training completed for all 1 seeds.")

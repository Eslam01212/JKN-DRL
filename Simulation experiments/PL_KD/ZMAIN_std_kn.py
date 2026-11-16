#!/usr/bin/env python3
"""Three seeds, only data collection + action imitation. No teacher retraining or PPO."""

import subprocess
import sys
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent

# Seed 12
subprocess.run([PY, "make_supervised_action_dataset.py", "--seed", "12"], cwd=ROOT, check=True)
subprocess.run([PY, "imitate.py", "--seed", "12"], cwd=ROOT, check=True)
subprocess.run([PY, "make_supervised_action_dataset.py", "--seed", "42"], cwd=ROOT, check=True)
subprocess.run([PY, "imitate.py", "--seed", "42"], cwd=ROOT, check=True)
subprocess.run([PY, "make_supervised_action_dataset.py", "--seed", "123"], cwd=ROOT, check=True)
subprocess.run([PY, "imitate.py", "--seed", "123"], cwd=ROOT, check=True)

print("\nAction-level KD completed for seeds 12")
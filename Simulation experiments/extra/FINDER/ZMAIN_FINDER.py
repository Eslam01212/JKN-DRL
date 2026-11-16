#!/usr/bin/env python3
"""JKN seed list, unchanged environment/reward; no student-input corruption in training."""

import subprocess
import sys
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent

# Seed 12
#subprocess.run([PY, "ppo_teacher_supervised.py", "--seed", "12"], cwd=ROOT, check=True)
#subprocess.run([PY, "make_supervised_latent_dataset.py", "--seed", "12"], cwd=ROOT, check=True)
subprocess.run([PY, "train_student_supervised.py", "--seed", "12"], cwd=ROOT, check=True)
subprocess.run([PY, "swap_supervised_student_heads.py", "--seed", "12"], cwd=ROOT, check=True)
subprocess.run([PY, "ppo_finetune_swapped_student.py", "--seed", "12"], cwd=ROOT, check=True)



print("\nFINDER adapted completed for seeds 12")
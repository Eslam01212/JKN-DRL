#!/usr/bin/env python3
"""JKN: uncomment only the stages you want to run. No loops."""
import subprocess
import sys
import shutil
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'models' / 'seed_12'

subprocess.run([PY, 'train_student_supervised.py', '--seed', '123', '--mode', 'both', '--epochs', '100'], cwd=ROOT, check=True)
subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '123'], cwd=ROOT, check=True)
subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '123'], cwd=ROOT, check=True)

print('JKN selected stages completed.')

#!/usr/bin/env python3
"""JKN: uncomment only the stages you want to run. No loops."""
import subprocess
import sys
import shutil
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'models' / 'seed_12'

# SEED 12 — already trained; uncomment only if needed.
# subprocess.run([PY, 'ppo_teacher_supervised.py', '--seed', '12'], cwd=ROOT, check=True)
# subprocess.run([PY, 'make_supervised_latent_dataset.py', '--seed', '12'], cwd=ROOT, check=True)
# subprocess.run([PY, 'train_student_supervised.py', '--seed', '12', '--mode', 'both', '--epochs', '100'], cwd=ROOT, check=True)
# subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '12'], cwd=ROOT, check=True)
# subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '12'], cwd=ROOT, check=True)

# SEED 12 ABLATIONS — uncomment entire block if needed.
# First preserve the combined model; each ablation otherwise overwrites it.
# shutil.copytree(BASE, BASE / 'loss_ablation' / 'both', dirs_exist_ok=True, ignore=shutil.ignore_patterns('loss_ablation'))
# subprocess.run([PY, 'train_student_supervised.py', '--seed', '12', '--mode', 'fused', '--epochs', '100'], cwd=ROOT, check=True)
# subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '12'], cwd=ROOT, check=True)
# subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '12'], cwd=ROOT, check=True)
# shutil.copytree(BASE, BASE / 'loss_ablation' / 'fused', dirs_exist_ok=True, ignore=shutil.ignore_patterns('loss_ablation'))
# subprocess.run([PY, 'train_student_supervised.py', '--seed', '12', '--mode', 'modality', '--epochs', '100'], cwd=ROOT, check=True)
# subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '12'], cwd=ROOT, check=True)
# subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '12'], cwd=ROOT, check=True)
# shutil.copytree(BASE, BASE / 'loss_ablation' / 'modality', dirs_exist_ok=True, ignore=shutil.ignore_patterns('loss_ablation'))
# shutil.copytree(BASE / 'loss_ablation' / 'both', BASE, dirs_exist_ok=True)


# SEED 123
#subprocess.run([PY, 'ppo_teacher_supervised.py', '--seed', '123'], cwd=ROOT, check=True)
#subprocess.run([PY, 'make_supervised_latent_dataset.py', '--seed', '123'], cwd=ROOT, check=True)
#subprocess.run([PY, 'train_student_supervised.py', '--seed', '123', '--mode', 'both', '--epochs', '100'], cwd=ROOT, check=True)
#subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '123'], cwd=ROOT, check=True)
#subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '123'], cwd=ROOT, check=True)

B42 = ROOT / 'models' / 'seed_42'
B123 = ROOT / 'models' / 'seed_123'

# Preserve the completed combined-loss models for both seeds.
if not (B42 / 'loss_ablation' / 'both' / 'PPO_student_best.zip').is_file():
    shutil.copytree(B42, B42 / 'loss_ablation' / 'both', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('loss_ablation'))
if not (B123 / 'loss_ablation' / 'both' / 'PPO_student_best.zip').is_file():
    shutil.copytree(B123, B123 / 'loss_ablation' / 'both', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('loss_ablation'))

try:
    # FUSED-ONLY — seed 42
    if not (B42 / 'loss_ablation' / 'fused' / 'PPO_student_best.zip').is_file():
        subprocess.run([PY, 'train_student_supervised.py', '--seed', '42', '--mode', 'fused', '--epochs', '100'], cwd=ROOT, check=True)
        subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '42'], cwd=ROOT, check=True)
        subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '42'], cwd=ROOT, check=True)
        shutil.copytree(B42, B42 / 'loss_ablation' / 'fused', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('loss_ablation'))

    # FUSED-ONLY — seed 123
    if not (B123 / 'loss_ablation' / 'fused' / 'PPO_student_best.zip').is_file():
        subprocess.run([PY, 'train_student_supervised.py', '--seed', '123', '--mode', 'fused', '--epochs', '100'], cwd=ROOT, check=True)
        subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '123'], cwd=ROOT, check=True)
        subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '123'], cwd=ROOT, check=True)
        shutil.copytree(B123, B123 / 'loss_ablation' / 'fused', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('loss_ablation'))

    # MODALITY-ONLY — seed 42
    if not (B42 / 'loss_ablation' / 'modality' / 'PPO_student_best.zip').is_file():
        subprocess.run([PY, 'train_student_supervised.py', '--seed', '42', '--mode', 'modality', '--epochs', '100'], cwd=ROOT, check=True)
        subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '42'], cwd=ROOT, check=True)
        subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '42'], cwd=ROOT, check=True)
        shutil.copytree(B42, B42 / 'loss_ablation' / 'modality', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('loss_ablation'))

    # MODALITY-ONLY — seed 123
    if not (B123 / 'loss_ablation' / 'modality' / 'PPO_student_best.zip').is_file():
        subprocess.run([PY, 'train_student_supervised.py', '--seed', '123', '--mode', 'modality', '--epochs', '100'], cwd=ROOT, check=True)
        subprocess.run([PY, 'swap_supervised_student_heads.py', '--seed', '123'], cwd=ROOT, check=True)
        subprocess.run([PY, 'ppo_finetune_swapped_student.py', '--seed', '123'], cwd=ROOT, check=True)
        shutil.copytree(B123, B123 / 'loss_ablation' / 'modality', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('loss_ablation'))
finally:
    # Restore the completed combined-loss model for each seed.
    shutil.copytree(B42 / 'loss_ablation' / 'both', B42, dirs_exist_ok=True)
    shutil.copytree(B123 / 'loss_ablation' / 'both', B123, dirs_exist_ok=True)

print('JKN selected stages completed.')

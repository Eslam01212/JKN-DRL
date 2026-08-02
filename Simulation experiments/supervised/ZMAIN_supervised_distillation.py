#!/usr/bin/env python3
import subprocess, sys
PY = sys.executable

for f in [
    #"ppo_teacher_supervised.py",
    #"make_supervised_latent_dataset.py",
    "train_student_supervised.py",
    "swap_supervised_student_heads.py",
    "ppo_finetune_swapped_student.py"
]:
    print("\n=== RUN", f, "===")
    subprocess.run([PY, f], check=True)

print("\n✅ SUPERVISED TEACHER-STUDENT PIPELINE DONE")

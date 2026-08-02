#!/usr/bin/env python3
import subprocess, sys
PY = sys.executable

for f in [
    #"ppo_teacher_supervised.py",
    #"make_supervised_action_dataset.py",
    "imitate.py",
]:
    print("\n=== RUN", f, "===")
    subprocess.run([PY, f], check=True)

print("\n✅ SUPERVISED TEACHER-STUDENT PIPELINE DONE")

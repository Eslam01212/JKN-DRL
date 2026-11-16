#!/usr/bin/env python3
"""Exactly the JKN seeds. Run inside the unchanged ROS/Gazebo setup."""

import subprocess
import sys
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent

# Seed 12
subprocess.run([PY, "train_cts.py", "--seed", "12"], cwd=ROOT, check=True)
subprocess.run([PY, "export_cts_student.py", "--seed", "12"], cwd=ROOT, check=True)

print("\nCTS completed for seeds 12")
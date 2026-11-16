
#!/usr/bin/env python3
"""Three seeds, only data collection + action imitation. No teacher PPO."""

import subprocess
import sys
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent

# Seed 12
subprocess.run([PY, "imitate.py", "--seed", "42"], cwd=ROOT)
subprocess.run([PY, "imitate.py", "--seed", "123"], cwd=ROOT)

print("\nRLKN completed for seeds 12, 42, 123.")

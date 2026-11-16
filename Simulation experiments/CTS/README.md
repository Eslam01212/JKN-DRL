# CTS-inspired UGV baseline — seeds 12, 42, 123

Run in the **same existing ROS 2 / Gazebo setup** as the supplied JKN project:

```bash
python ZMAIN_CTS.py
```

Three seed outputs: `models/seed_{12,42,123}/PPO_student_best.zip` and `PPO_student.zip`. The deployed policy uses **exactly** the original `depth`, `lidar`, `prop` observation keys. For real deployment copy an exported `PPO_student_best.zip` beside `real.py` (or set the `MODEL` path). No fourth input is required at inference.

## Controlled changes from JKN

- **Single concurrent learning stage:** PPO trains a shared policy/critic with interleaved teacher and student episodes on the *same* Gazebo robot; this avoids using two conflicting ROS/Gazebo environment instances. The teacher and student have separate **teacher-sized** three-modal extractors, while the teacher has a fourth privileged-summary branch. Student receives clean depth/LiDAR/proprioception during all training.
- **Distillation:** a single fused-latent teacher-to-student MSE on student rollouts; no modality-specific feature losses, action cloning, or separately pretrained teacher/student stages. The teacher latent is detached for this auxiliary encoder update.
- **Teacher-only fourth branch:** two deterministic summaries `[normalized minimum front-obstacle range, standard deviation of the normalized depth pixels]`, computed by `env_privileged.py`. This branch is analogous to the existing proprioception MLP.
- **Budget:** 400,000 total PPO environment interactions, interleaving teacher/student episodes, to target roughly 200,000 interactions per branch; not a guarantee of equal role counts because episode lengths differ.
- **Checkpoint selection:** after the configured warm-up, evaluate only the student **under JKN's corruption** while training remains clean; each evaluation uses 100 episodes. Reward, goals, dynamics, and sensor normalization are unchanged from the supplied environment.

This is **CTS-inspired**, not an exact reproduction: the original CTS uses parallel teacher/student agent groups and a proprioception-only student. Here both roles use three modalities to maintain task compatibility, with interleaved episodes instead of parallel robots.

## Files changed/added

Added: `env_privileged.py`, `nets_privileged.py`, `env_cts.py`, `nets_cts.py`, `train_cts.py`, `export_cts_student.py`, `ZMAIN_CTS.py`.

Original files unchanged: `env_core.py`, `env_teacher.py`, `env_utils.py`, `nets_teacher.py`, `nets_student2.py`. In `real.py` only `MODEL` path changed.

**Methodological caveat:** These two auxiliary scalars are computed from clean sensors already visible to the student; they add teacher-side summaries/computation, **not independent simulator-only privileged information**. Do not describe them as new physical sensing modalities or unavailable environmental ground truth.

**Validation:** Python syntax and isolated encoder forward-shape/portability tests were run. End-to-end ROS/Gazebo training and quantitative results have **not** been run in this environment.

# JKN-DRL: Robust Autonomous Navigation Under Sensor Degradation

> Code release for an anonymous research manuscript on **Joint Knowledge Distillation-based Deep Reinforcement Learning (JKN-DRL)** for autonomous navigation with degraded depth, LiDAR, and proprioceptive sensing.

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-blue)](https://docs.ros.org/en/humble/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Classic-orange)](https://classic.gazebosim.org/)
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.7.0-green)](https://stable-baselines3.readthedocs.io/)
[![Anonymous Review](https://img.shields.io/badge/Review-anonymous-lightgrey)](#anonymous-review-note)

---

## Anonymous-review note

This repository is prepared for anonymous peer review. It intentionally does **not** include the manuscript PDF, author names, affiliations, personal email addresses, or a final bibliographic citation. The public repository should contain only the code folders described below.

After acceptance, replace the placeholder citation in [Citing this work](#citing-this-work) with the final paper metadata.

---

## Table of contents

1. [What this project does](#what-this-project-does)
2. [Method at a glance](#method-at-a-glance)
3. [Headline results reported in the manuscript](#headline-results-reported-in-the-manuscript)
4. [Important reproducibility notice](#important-reproducibility-notice)
5. [Repository map](#repository-map)
6. [Which file should I run?](#which-file-should-i-run)
7. [System requirements](#system-requirements)
8. [Installation](#installation)
9. [One-time fixes for the released snapshot](#one-time-fixes-for-the-released-snapshot)
10. [Build and launch the Gazebo simulator](#build-and-launch-the-gazebo-simulator)
11. [Quick start: evaluate the included trained models](#quick-start-evaluate-the-included-trained-models)
12. [Full JKN-DRL training pipeline](#full-jkn-drl-training-pipeline)
13. [Train the ablation and baseline methods](#train-the-ablation-and-baseline-methods)
14. [Evaluate all methods](#evaluate-all-methods)
15. [Latent-representation analysis](#latent-representation-analysis)
16. [Real-robot deployment](#real-robot-deployment)
17. [Paper-aligned configuration checklist](#paper-aligned-configuration-checklist)
18. [Expected outputs and result tables](#expected-outputs-and-result-tables)
19. [Troubleshooting](#troubleshooting)
20. [Reproducibility checklist](#reproducibility-checklist)
21. [Frequently asked questions](#frequently-asked-questions)
22. [Citing this work](#citing-this-work)
23. [License](#license)

---

# What this project does

Autonomous robots operating in unstructured terrain must infer which parts of the scene are traversable and which parts correspond to obstacles, hills, depressions, or unsafe terrain. That inference becomes unreliable when sensors are degraded by effects such as:

- missing or noisy depth pixels;
- blur, glare, shadows, low texture, and saturation-like artifacts;
- LiDAR range noise, dropped beams, and sparse outliers;
- noisy robot attitude, velocity, and goal-relative measurements.

This project trains a navigation policy in two domains at the same time:

- a **teacher** receives clean, privileged observations and learns a strong latent representation of the environment;
- a lightweight **student** receives corrupted versions of the same observations and learns to recover the teacher's internal representation.

The resulting student is intended to preserve navigation competence under sensing degradation while remaining small enough for embedded deployment on a Jetson Orin platform.

The repository includes:

- ROS 2 and Gazebo simulation assets for the Waveshare UGV Rover;
- teacher training;
- student feature distillation;
- actor/critic-head fine-tuning;
- direct-training ablations;
- action-distillation and decision-tree baselines;
- a common evaluation script;
- latent-space separability analysis;
- a real-robot ROS 2 inference node.

---

# Method at a glance

```mermaid
flowchart LR
    A[Clean depth] --> T[High-capacity teacher encoders]
    B[Clean LiDAR] --> T
    C[Clean proprioception] --> T
    T --> ZT[Teacher latent z_T]
    ZT --> H[Teacher PPO actor and critic heads]

    D[Corrupted depth] --> S[Lightweight student encoders]
    E[Corrupted LiDAR] --> S
    F[Corrupted proprioception] --> S
    S --> ZS[Student latent z_S]

    ZT -. feature target .-> ZS
    H --> P[Navigation policy]
    ZS --> P
```

The complete workflow is:

1. Train the high-capacity teacher with PPO using clean observations.
2. Run the teacher in simulation and collect teacher latent targets.
3. Apply sensor corruption to the corresponding student observations.
4. Train the lightweight student to reproduce the teacher representation.
5. Attach the trained teacher actor and critic heads to the student extractor.
6. Freeze the student feature extractor.
7. Fine-tune only the PPO actor and critic heads using corrupted observations.
8. Evaluate the resulting student in unseen environments.
9. Export the lightweight student policy for real-robot inference.

## Observation space

Each policy step uses three modalities:

| Modality | Shape in code | Meaning |
|---|---:|---|
| Depth | `(1, 120, 160)` | Normalized single-channel depth image |
| LiDAR | `(180,)` | Front-sector normalized ranges |
| Proprioception | `(6,)` | Goal distance, heading error, roll, pitch, linear velocity, angular velocity |

All three modalities are clipped or normalized to approximately `[-1, 1]` before entering the neural network.

## Action space

The policy outputs a two-dimensional action in `[-1, 1]`:

```text
[action_0, action_1] = [normalized linear command, normalized angular command]
```

In the simulation environment, these values are converted to:

- linear velocity: approximately `0.0` to `0.2 m/s`;
- angular velocity: approximately `-1.8` to `+1.8 rad/s`.

The real deployment script uses a higher configurable linear-velocity limit. Do not assume the simulation and physical velocity limits are interchangeable; check the values before moving the real robot.

## Teacher architecture

The teacher uses separate encoders for depth, LiDAR, and proprioception:

- depth: convolutional encoder followed by pooling and fully connected layers;
- LiDAR: multilayer perceptron;
- proprioception: multilayer perceptron;
- fusion: concatenation, normalization, and fully connected layers;
- fused latent dimension: `64`.

The corresponding implementation is in:

```text
Simulation experiments/supervised/nets_teacher.py
```

## Student architecture

The student avoids the teacher's expensive depth convolutions. It uses:

- adaptive average pooling for depth;
- a compact depth MLP;
- compact LiDAR and proprioception MLPs;
- a compact fusion network;
- the same final latent dimension of `64`, allowing reuse of the teacher's PPO heads.

The implementation is in:

```text
Simulation experiments/supervised/nets_student2.py
```

---

# Headline results reported in the manuscript

The following values are the manuscript-reported results. They are included here as reference targets, not as a guarantee that every machine or every current code path will reproduce identical values without matching the paper configuration exactly.

## Simulation success rate

| Unseen environment | Second-best baseline | JKN-DRL | Improvement |
|---|---:|---:|---:|
| Environment (a) | 65% | **82%** | +17 percentage points |
| Environment (b) | 46% | **66%** | +20 percentage points |
| Environment (c) | 42% | **53%** | +11 percentage points |

## Real deployment

| Condition | Successful trials | Total trials | Success rate |
|---|---:|---:|---:|
| Dusty daytime | 18 | 20 | 90% |
| Synthetic-illumination nighttime | 16 | 20 | 80% |
| Overall | 34 | 40 | **85%** |

The manuscript reports:

- average Jetson Orin inference time: **12.45 ms/control step**;
- lightweight policy parameter memory: **0.137 MB**;
- average terrain-induced tilt during successful physical trials: **11.23 degrees**.

Full tables appear in [Expected outputs and result tables](#expected-outputs-and-result-tables).

---

# Important reproducibility notice

Read this section before training anything.

The uploaded repository is a research snapshot, not a fully frozen artifact with a single lockfile and a single command that exactly regenerates every table. Several values in the current scripts differ from the manuscript configuration. A responsible reproduction must distinguish between:

1. **Released-snapshot reproduction** — run the supplied scripts and checkpoints as they currently exist.
2. **Paper-aligned reproduction** — modify the highlighted settings so they match the manuscript.

The repository is usable, but silently treating these two tracks as identical would produce misleading claims.

## Known differences between the snapshot and the manuscript

| Item | Manuscript | Current released script | Consequence |
|---|---|---|---|
| Teacher PPO steps | 400,000 | `200_000` in `ppo_teacher_supervised.py` | A fresh teacher run is shorter than the paper run |
| Distillation objective | Fused latent plus modality-specific features | Current student script trains with one fused-latent MSE | Current student training is not the full manuscript loss |
| Distillation weights | `(1.0, 0.5, 0.5, 0.5)` | Not implemented as four terms | Paper loss cannot be reproduced without extending the dataset/trainer |
| Depth corruption | Moderate ranges in the paper | Stronger ranges in `env_utils.py` | Snapshot-trained models see a different degradation distribution |
| LiDAR corruption | Up to 0.02 range noise and 0.05 dropout | Current code uses substantially larger ranges | Same issue as above |
| Reward progress coefficient | `1.50` | Current code uses `10.0` | Training dynamics differ |
| Goal reward | `+50` | Current code uses `+100` | Training dynamics differ |
| Unsafe proximity | `0.35 m` | Current code uses approximately `0.30 m` | Termination/reward behavior differs |
| Baseline naming | Manuscript table uses `RLKN` | Folder and evaluator use `rldg`/`RLDG` | Confirm the intended label before publication |
| DWA values in local log | Manuscript table contains 41/46 in environment (a) | `results.txt` contains a different DWA run | Treat the manuscript table as the paper target and the text file as a run log |

## What can be reproduced immediately

After installing ROS 2/Gazebo and applying the documented packaging fixes, the repository already contains the main trained checkpoints and can be used for:

- evaluating the included teacher, student, JKN-DRL, action-distillation, and tree policies;
- running DWA evaluations;
- regenerating latent-separability figures and tables from included `.npz` files;
- preparing the included JKN-DRL policy for the real-robot node.

## What requires a fresh long run

The following steps regenerate data or train models:

- teacher PPO training;
- supervised latent-data collection;
- student distillation;
- actor/critic-head fine-tuning;
- PPO-S direct student training;
- corrupted-teacher training;
- action-distillation dataset generation and imitation;
- tree dataset generation and tree fitting.

## What is not fully self-contained in the current snapshot

- The exact full four-term feature-distillation loss described in the manuscript is not implemented by the current student-training script.
- The mapping between manuscript environment `(c)` and the included Gazebo model names is not explicitly recorded in a manifest. The available terrain models are `harsh`, `harsh_mid`, `harsh_thin`, and `harsh_pump`; verify the intended third test world before claiming exact table reproduction.
- The real deployment folder does not initially contain all model/network files imported by its script. Copy commands are provided below.
- The repository does not include a top-level Python dependency lockfile or a top-level license file.

---

# Repository map

The public repository should have the following high-level structure:

```text
.
├── README.md
├── Latent_Analysis/
│   ├── collect_teacher_ref_strict.py
│   ├── env_core.py
│   ├── env_teacher.py
│   ├── env_utils.py
│   ├── main.py
│   ├── nets_student2.py
│   ├── nets_teacher.py
│   ├── run.txt
│   ├── sep.py
│   ├── teacher_ref_data/
│   │   ├── ref_hills.npz
│   │   ├── ref_open.npz
│   │   └── ref_open2.npz
│   └── separability_results_z/
│       ├── separability_metrics_z.csv
│       ├── separability_table_z.tex
│       ├── fig_lda.png
│       ├── fig_pca.png
│       ├── fig_sil.png
│       └── fig_tse.png
├── Simulation experiments/
│   ├── supervised/
│   │   ├── ppo_teacher_supervised.py
│   │   ├── make_supervised_latent_dataset.py
│   │   ├── train_student_supervised.py
│   │   ├── swap_supervised_student_heads.py
│   │   ├── ppo_finetune_swapped_student.py
│   │   ├── ZMAIN_supervised_distillation.py
│   │   ├── env_core.py
│   │   ├── env_teacher.py
│   │   ├── env_utils.py
│   │   ├── nets_teacher.py
│   │   ├── nets_student2.py
│   │   ├── feature_extractor.pt
│   │   ├── student_fusion.pt
│   │   └── models/
│   │       ├── PPO_teacher.zip
│   │       ├── PPO_teacher_best.zip
│   │       ├── PPO_teacher_heads_supervised_student.zip
│   │       ├── PPO_student_warm0.zip
│   │       ├── PPO_student.zip
│   │       └── PPO_student_best.zip
│   ├── student_only/
│   │   ├── ppo_student_corruption.py
│   │   └── PPO_student_only/PPO_student_best.zip
│   ├── rldg/
│   │   ├── ppo_teacher_supervised.py
│   │   ├── make_supervised_action_dataset.py
│   │   ├── imitate.py
│   │   ├── ZMAIN_supervised_distillation.py
│   │   ├── bc_action_student.pt
│   │   └── models/
│   │       ├── PPO_teacher.zip
│   │       └── PPO_teacher_best.zip
│   ├── tree/
│   │   ├── ppo_teacher_supervised.py
│   │   ├── make_supervised_action_dataset.py
│   │   ├── tree.py
│   │   ├── imitate.py
│   │   ├── ZMAIN_supervised_distillation.py
│   │   └── msviper_tree.pkl
│   └── test/
│       ├── eval.py
│       ├── eval_dwa.py
│       ├── eval_dwa_fast.py
│       ├── eval_goals_100.npy
│       ├── results.txt
│       └── supporting environment/network files
├── real deployment/
│   └── Real_JKN_DRL.py
└── ugv_gazebo/
    ├── CMakeLists.txt
    ├── package.xml
    ├── launch/
    ├── models/
    │   ├── harsh/
    │   ├── harsh_mid/
    │   ├── harsh_thin/
    │   ├── harsh_pump/
    │   └── ugv_rover/
    ├── worlds_kn/
    │   ├── ugv_world.world
    │   └── ugv_world2.world
    ├── urdf/
    ├── config/
    ├── param/
    ├── maps/
    └── rviz/
```

## Folder roles

| Folder | Purpose |
|---|---|
| `Simulation experiments/supervised/` | Main JKN-DRL teacher, latent dataset, student distillation, head swapping, and head fine-tuning |
| `Simulation experiments/student_only/` | PPO-S ablation: lightweight student trained directly on corrupted inputs |
| `Simulation experiments/rldg/` | Corrupted teacher and action-level behavior-distillation baseline |
| `Simulation experiments/tree/` | Decision-tree policy-distillation baseline |
| `Simulation experiments/test/` | Common evaluation of learned policies and DWA variants |
| `Latent_Analysis/` | Open-versus-hills latent collection, separability metrics, and visualization |
| `real deployment/` | ROS 2 node for running the final student on the physical UGV |
| `ugv_gazebo/` | Gazebo worlds, terrain models, robot model, ROS 2 launch files, and EKF configuration |

---

# Which file should I run?

Use this decision table.

| Goal | Run this |
|---|---|
| Launch the simulator | `ros2 launch ugv_gazebo bringup.launch.py gui:=true` |
| Evaluate all included trained methods | `Simulation experiments/test/eval.py` |
| Evaluate accurate DWA only | `Simulation experiments/test/eval_dwa.py` |
| Evaluate fast DWA only | `Simulation experiments/test/eval_dwa_fast.py` |
| Train clean high-capacity teacher | `Simulation experiments/supervised/ppo_teacher_supervised.py` |
| Generate teacher latent dataset | `Simulation experiments/supervised/make_supervised_latent_dataset.py` |
| Train compact student from latent targets | `Simulation experiments/supervised/train_student_supervised.py` |
| Attach teacher PPO heads to student | `Simulation experiments/supervised/swap_supervised_student_heads.py` |
| Fine-tune only actor/critic heads | `Simulation experiments/supervised/ppo_finetune_swapped_student.py` |
| Train direct lightweight PPO-S ablation | `Simulation experiments/student_only/ppo_student_corruption.py` |
| Train corrupted high-capacity PPO-T | `Simulation experiments/rldg/ppo_teacher_supervised.py` |
| Generate action-distillation dataset | `Simulation experiments/rldg/make_supervised_action_dataset.py` |
| Train action-distilled student | `Simulation experiments/rldg/imitate.py` |
| Generate tree-training dataset | `Simulation experiments/tree/make_supervised_action_dataset.py` |
| Fit decision tree | `Simulation experiments/tree/tree.py` |
| Rebuild latent plots from included data | `Latent_Analysis/sep.py` |
| Collect new latent data | `Latent_Analysis/collect_teacher_ref_strict.py` |
| Run final model on physical robot | `real deployment/Real_JKN_DRL.py` |

---

# System requirements

## Reference development environment

The manuscript reports simulation experiments using:

- Windows Subsystem for Linux 2;
- ROS 2 and Gazebo;
- Intel Core 7 240H CPU;
- 32 GB RAM.

Metadata embedded in the included Stable-Baselines3 checkpoints records the following software versions:

| Dependency | Recorded version |
|---|---:|
| Python | `3.10.12` |
| Stable-Baselines3 | `2.7.0` |
| PyTorch | `2.9.1+cu128` |
| NumPy | `1.26.4` |
| Gymnasium | `1.2.2` |
| Cloudpickle | `3.1.2` |
| Base Linux/glibc | glibc `2.35` |

The checkpoint metadata says GPU support was disabled when the model was saved. CPU inference is therefore supported. A GPU can still help with fresh neural-network training if your local PyTorch and CUDA installation are compatible.

## Recommended operating system

The easiest supported target is:

```text
Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic
```

This may be either:

- native Ubuntu 22.04;
- WSL2 Ubuntu 22.04 with working Gazebo graphical forwarding;
- the Waveshare ROS 2 Humble Docker environment on the Jetson Orin.

## Hardware

For simulation:

- at least 16 GB RAM is recommended;
- 32 GB is safer for long runs and Gazebo;
- several GB of free disk space are needed for datasets, TensorBoard logs, and checkpoints;
- GPU is optional.

For physical deployment:

- Waveshare UGV Rover;
- Jetson Orin platform;
- depth camera;
- 2D LiDAR;
- IMU;
- wheel odometry;
- GPS or another source consistent with the position logic in the deployment node.

## ROS 2 dependencies

The code imports or launches components from:

- `rclpy`;
- `sensor_msgs`;
- `geometry_msgs`;
- `nav_msgs`;
- `gazebo_msgs`;
- `std_srvs`;
- `cv_bridge`;
- `gazebo_ros`;
- `robot_localization`;
- `ament_index_python`.

---

# Installation

The commands below assume a fresh Ubuntu 22.04/ROS 2 Humble installation. Skip packages already available in the Waveshare Docker image.

## 1. Install ROS 2 Humble

Follow the official ROS 2 Humble installation instructions for Ubuntu 22.04:

```text
https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html
```

Then load ROS automatically in every shell:

```bash
echo 'source /opt/ros/humble/setup.bash' >> ~/.bashrc
source ~/.bashrc
```

Verify:

```bash
ros2 --help
```

## 2. Install required ROS/Gazebo packages

```bash
sudo apt update
sudo apt install -y \
  python3-colcon-common-extensions \
  python3-rosdep \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-gazebo-msgs \
  ros-humble-robot-localization \
  ros-humble-cv-bridge \
  ros-humble-rviz2
```

Initialize `rosdep` if it has not been initialized before:

```bash
sudo rosdep init || true
rosdep update
```

## 3. Clone the repository into the expected workspace path

Several environment scripts contain an absolute terrain-mesh path rooted at:

```text
/home/ws/ugv_ws/src/ugv_main/
```

Using that exact location avoids editing every environment file.

```bash
mkdir -p /home/ws/ugv_ws/src
cd /home/ws/ugv_ws/src
git clone <ANONYMOUS_REPOSITORY_URL> ugv_main
cd ugv_main
```

For a non-Waveshare development machine, `/home/ws` may not exist or may not belong to your user. In that case either create a workspace under your own home directory and apply the path patch in [Fix 3](#fix-3-update-the-hard-coded-safe-goal-mesh-path), or replace `/home/ws/ugv_ws` with your own ROS workspace.

## 4. Create a Python environment

ROS Python packages are installed through `apt`, not ordinary `pip`. A virtual environment created with `--system-site-packages` can see the ROS modules while isolating most research dependencies.

From the repository root:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install the versions recorded in the checkpoints and the analysis dependencies:

```bash
python -m pip install \
  'numpy==1.26.4' \
  'gymnasium==1.2.2' \
  'stable-baselines3==2.7.0' \
  'cloudpickle==3.1.2' \
  scipy \
  scikit-learn \
  pandas \
  matplotlib \
  seaborn \
  pillow \
  opencv-python \
  tensorboard
```

### PyTorch note

The included checkpoints were created with `torch 2.9.1+cu128`, but installing that exact CUDA build is not always appropriate.

First check whether PyTorch was installed automatically as a Stable-Baselines3 dependency:

```bash
python - <<'PY'
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
PY
```

On a normal x86 computer, install the PyTorch build recommended for your CPU/CUDA configuration from:

```text
https://pytorch.org/get-started/locally/
```

On Jetson, do **not** blindly use a generic x86 PyTorch wheel. Use the NVIDIA JetPack-compatible PyTorch package or the version already supplied by the Waveshare/NVIDIA container.

## 5. Verify Python imports

Run this from a shell where ROS 2 and the virtual environment are both sourced:

```bash
source /opt/ros/humble/setup.bash
source .venv/bin/activate

python - <<'PY'
import cv2
import gymnasium
import numpy
import rclpy
import sklearn
import stable_baselines3
import torch

print('All required core imports succeeded.')
print('NumPy:', numpy.__version__)
print('Gymnasium:', gymnasium.__version__)
print('SB3:', stable_baselines3.__version__)
print('PyTorch:', torch.__version__)
PY
```

If `rclpy` fails inside the virtual environment, recreate it with `--system-site-packages`, and make sure `/opt/ros/humble/setup.bash` was sourced before starting Python.

---

# One-time fixes for the released snapshot

These fixes address packaging and portability issues in the current uploaded archive. Apply them in a new branch and inspect the diff before training.

```bash
cd /home/ws/ugv_ws/src/ugv_main
```

## Fix 1: remove non-existent install directories from CMake

The current `ugv_gazebo/CMakeLists.txt` asks CMake to install several folders that are absent from the archive, including `worlds`, `worlds2`, and `worlds_neg`. CMake may stop with a missing-directory error.

Apply this patch:

```bash
python3 - <<'PY'
from pathlib import Path

path = Path('ugv_gazebo/CMakeLists.txt')
text = path.read_text()
old = 'rviz launch worlds models param maps meshes urdf worlds2 worlds_kn worlds_neg config'
new = 'rviz launch models param maps meshes urdf worlds_kn config'

if old not in text:
    print('Expected CMake directory list was not found; inspect the file manually.')
else:
    path.write_text(text.replace(old, new))
    print('Updated:', path)
PY
```

Confirm:

```bash
git diff -- ugv_gazebo/CMakeLists.txt
```

## Fix 2: correct the ROS 2 build-tool dependency

The package uses `ament_cmake`, but `package.xml` currently declares `catkin` as the build tool. Replace it with `ament_cmake`:

```bash
python3 - <<'PY'
from pathlib import Path

path = Path('ugv_gazebo/package.xml')
text = path.read_text()
old = '<buildtool_depend>catkin</buildtool_depend>'
new = '<buildtool_depend>ament_cmake</buildtool_depend>'

if old not in text:
    print('catkin declaration was not found; inspect package.xml manually.')
else:
    path.write_text(text.replace(old, new))
    print('Updated:', path)
PY
```

Confirm:

```bash
git diff -- ugv_gazebo/package.xml
```

## Fix 3: update the hard-coded safe-goal mesh path

Skip this fix if the repository really is located at:

```text
/home/ws/ugv_ws/src/ugv_main
```

Otherwise, from the repository root, run:

```bash
python3 - <<'PY'
from pathlib import Path

repo = Path.cwd().resolve()
new_mesh = repo / 'ugv_gazebo/models/harsh/meshes/harsh_collision.obj'
old_mesh = '/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models/harsh/meshes/harsh_collision.obj'

files = list(repo.glob('Simulation experiments/**/env_teacher.py'))
files += [repo / 'Latent_Analysis/env_teacher.py']

changed = 0
for path in files:
    if not path.exists():
        continue
    text = path.read_text()
    if old_mesh in text:
        path.write_text(text.replace(old_mesh, str(new_mesh)))
        print('Updated:', path)
        changed += 1

print(f'Changed {changed} file(s).')
print('New mesh path:', new_mesh)
PY
```

Important: this path is also the geometry used to generate valid random goals. If you evaluate a different terrain model while still using the `harsh` mesh for goal validity, the goal sampler may accept or reject positions incorrectly. For a rigorous unseen-world evaluation, provide the collision mesh corresponding to that world or use the fixed included goal list after confirming every point is valid.

## Fix 4: understand the launch-file world argument

`ugv_gazebo/launch/bringup.launch.py` currently uses a fixed path:

```text
worlds_kn/ugv_world.world
```

A shell command such as:

```bash
ros2 launch ugv_gazebo bringup.launch.py world:=something.world
```

will not switch worlds unless the launch file is first updated to consume that argument. Use the supplied world file and change its terrain model URI as described in [Switching terrain models](#switching-terrain-models).

## Fix 5: optional RViz/URDF cleanup

The URDF references resources under `package://ugv_description/...`, but `ugv_description` is not included in this repository. Gazebo is launched using the included SDF model, so training may still work while RViz emits missing-resource warnings.

Choose one of these approaches:

- install the matching Waveshare `ugv_description` package;
- copy the package into the workspace;
- replace the URDF resource paths with files available in this repository;
- do not launch RViz when it is not needed.

Do not hide this warning when preparing a public artifact: record exactly which external package version was used.

## Fix 6: optional Gazebo model-picker cleanup

The robot launch spawns `my_model.sdf` directly. However, `ugv_gazebo/models/ugv_rover/model.config` may point to `model.sdf`. This does not block the included direct spawn path, but it can make the model unavailable or broken in Gazebo's model picker. Align the filename only if you use the picker.

---

# Build and launch the Gazebo simulator

## 1. Resolve ROS dependencies

From the workspace root:

```bash
cd /home/ws/ugv_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
```

## 2. Build

```bash
cd /home/ws/ugv_ws
colcon build --symlink-install --packages-select ugv_gazebo
```

If the package name is not detected:

```bash
colcon list
```

The output should include `ugv_gazebo`.

## 3. Source the workspace

Every terminal used for simulation, training, or evaluation must source ROS 2 and the workspace:

```bash
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate
```

To avoid repeating the commands, add them to a project-specific helper script rather than permanently modifying a shared shell unless you understand the side effects.

## 4. Set the Gazebo model path

```bash
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"
```

The supplied `Simulation experiments/supervised/gz.sh` uses:

```bash
export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://localhost:11346
```

If you use those values, use them consistently in **every** terminal. A mismatched `ROS_DOMAIN_ID` makes the simulator and Python node appear invisible to each other.

Recommended consistent setup:

```bash
export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://localhost:11346
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"
```

## 5. Launch Gazebo

```bash
ros2 launch ugv_gazebo bringup.launch.py gui:=true
```

For a headless machine, try:

```bash
ros2 launch ugv_gazebo bringup.launch.py gui:=false
```

Headless operation still requires the Gazebo server and ROS plugins. It does not remove the need for a correct Gazebo installation.

## 6. Check that required ROS interfaces exist

In another sourced terminal:

```bash
ros2 topic list
ros2 service list
```

At minimum, the policy code expects interfaces corresponding to:

```text
/cmd_vel
/scan
/camera/depth/image_raw
/odom_fused
/imu
/reset_world
/spawn_entity
/delete_entity
```

The exact full topic list depends on the included SDF plugins and launch configuration.

Check data rates:

```bash
ros2 topic hz /scan
ros2 topic hz /camera/depth/image_raw
ros2 topic hz /odom_fused
ros2 topic hz /imu
```

Check message types:

```bash
ros2 topic type /scan
ros2 topic type /camera/depth/image_raw
ros2 topic type /odom_fused
ros2 topic type /imu
```

## 7. Basic motion test

Use a very small command and be ready to stop it:

```bash
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.05}, angular: {z: 0.0}}"
```

Then send zero:

```bash
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.0}, angular: {z: 0.0}}"
```

Do not proceed to a multi-hour training run until the robot moves, stops, publishes all observations, and can be reset.

---

## Switching terrain models

The included terrain model folders are:

```text
ugv_gazebo/models/harsh
ugv_gazebo/models/harsh_mid
ugv_gazebo/models/harsh_thin
ugv_gazebo/models/harsh_pump
```

The selected model is controlled by the `<uri>` entry inside:

```text
ugv_gazebo/worlds_kn/ugv_world.world
```

For example:

```xml
<uri>model://harsh</uri>
```

To use another included terrain, change it to one of:

```xml
<uri>model://harsh_mid</uri>
<uri>model://harsh_thin</uri>
<uri>model://harsh_pump</uri>
```

Then stop Gazebo completely and launch it again. Because the workspace is built with `--symlink-install`, data-file changes are often visible immediately. If Gazebo still loads the old world, rebuild and source again:

```bash
cd /home/ws/ugv_ws
colcon build --symlink-install --packages-select ugv_gazebo
source install/setup.bash
```

### Important environment-label warning

The manuscript refers to test environments `(a)`, `(b)`, and `(c)`. Local result logs also use names such as `Env1_mid`, `Env2_thin`, and `env_uneven`. The archive does not include a definitive machine-readable mapping from all manuscript labels to all model folders. Record the exact `<uri>` and the Git commit for every result table. Do not infer the third mapping from the folder name alone.

---

# Quick start: evaluate the included trained models

This is the fastest end-to-end test because the repository already contains trained checkpoints.

## Terminal A: launch Gazebo

```bash
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate

export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://localhost:11346
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"

ros2 launch ugv_gazebo bringup.launch.py gui:=true
```

Wait until the robot and terrain are visible and the sensor topics are active.

## Terminal B: run evaluation

```bash
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate

export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://localhost:11346
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"

cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/test'
python eval.py | tee "evaluation_$(date +%Y%m%d_%H%M%S).log"
```

Run the command **from the `test` directory**. The script uses paths such as `../supervised/...`; running it from another directory can produce false “file not found” errors.

## Models loaded by `eval.py`

| Evaluated policy | Expected file |
|---|---|
| Clean teacher | `../supervised/models/PPO_teacher_best.zip` |
| Corrupted high-capacity teacher | `../rldg/models/PPO_teacher_best.zip` |
| Direct lightweight PPO-S | `../student_only/PPO_student_only/PPO_student_best.zip` |
| JKN-DRL | `../supervised/models/PPO_student_best.zip` |
| JKN student extractor | `../supervised/student_fusion.pt` |
| Action-distilled student | `../rldg/bc_action_student.pt` |
| Decision tree | `../tree/msviper_tree.pkl` |

The script uses the included fixed goal file:

```text
Simulation experiments/test/eval_goals_100.npy
```

This is important for fair comparisons: all methods should receive the same feasible start-goal set in the same world.

## Evaluation metrics printed by the script

- **Success rate (SR)**: percentage of episodes that reach the goal.
- **Mean tilt magnitude (TM)**: mean of `sqrt(roll^2 + pitch^2)` converted to degrees.
- **Memory footprint (MF)**: parameter storage estimate for learned policies.
- **Inference time (IT)**: average time for the policy decision call.

## Before trusting a run

Check all of the following:

- `100` episodes were actually completed for each method;
- the world did not change during evaluation;
- Gazebo did not pause or crash;
- the same ROS domain and Gazebo master were used in both terminals;
- every policy checkpoint loaded successfully;
- all goals were valid for the selected terrain;
- the machine was not heavily loaded during timing measurements;
- the log records the world model and commit hash.

A useful run header is:

```bash
{
  echo "Date: $(date -Is)"
  echo "Commit: $(git rev-parse HEAD)"
  echo "World URI: $(grep -o 'model://[^<]*' ../../../ugv_gazebo/worlds_kn/ugv_world.world | head -1)"
  python --version
  python -c "import stable_baselines3, torch, numpy; print('SB3', stable_baselines3.__version__, 'Torch', torch.__version__, 'NumPy', numpy.__version__)"
} | tee run_metadata.txt
```

Adjust the relative path if you run this command from another directory.

---

# Full JKN-DRL training pipeline

A full fresh run has five stages. Keep Gazebo running in a separate terminal for every stage that interacts with the environment.

## Training-stage summary

| Stage | Script | Main output |
|---|---|---|
| 1. Train teacher | `ppo_teacher_supervised.py` | `models/PPO_teacher_best.zip` |
| 2. Collect latent data | `make_supervised_latent_dataset.py` | `_sup_latent/*.npy` |
| 3. Train student | `train_student_supervised.py` | `student_fusion.pt` |
| 4. Swap heads | `swap_supervised_student_heads.py` | `models/PPO_teacher_heads_supervised_student.zip` |
| 5. Fine-tune heads | `ppo_finetune_swapped_student.py` | `models/PPO_student_best.zip` |

## Common setup for each training terminal

```bash
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate

export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://localhost:11346
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"

cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/supervised'
```

## Stage 1: train the clean teacher

Run:

```bash
python ppo_teacher_supervised.py | tee teacher_training.log
```

The current script configuration includes:

- random seed: `42`;
- current total steps: `200_000`;
- periodic evaluation after an initial training period;
- evaluation over `100` episodes;
- saving of the PPO model and feature extractor.

Expected outputs include:

```text
models/PPO_teacher.zip
models/PPO_teacher_best.zip
feature_extractor.pt
```

The manuscript used `400,000` teacher environment steps. For a paper-aligned fresh run, change the corresponding `STEPS` value from `200_000` to `400_000` before training, then record that modification.

### Teacher sanity checks

After training:

```bash
ls -lh models/PPO_teacher*.zip feature_extractor.pt
```

Load the checkpoint without running Gazebo:

```bash
python - <<'PY'
from stable_baselines3 import PPO
model = PPO.load('models/PPO_teacher_best.zip', device='cpu')
print('Loaded teacher:', type(model).__name__)
print('Policy:', type(model.policy).__name__)
PY
```

This checks serialization only. It does not verify navigation quality.

## Stage 2: collect paired clean/corrupted latent data

Run:

```bash
python make_supervised_latent_dataset.py | tee latent_dataset.log
```

The script:

1. loads the trained clean teacher;
2. receives the current clean simulation observation;
3. computes the teacher fused latent representation;
4. applies corruption to create the corresponding student inputs;
5. stores depth, LiDAR, proprioception, and latent-target arrays in chunks.

Expected dataset directory:

```text
_sup_latent/
```

Expected chunk files follow patterns similar to:

```text
_sup_latent/d_*.npy
_sup_latent/l_*.npy
_sup_latent/p_*.npy
_sup_latent/z_*.npy
```

Current data-collection target:

```text
200,000 environment samples
```

Current chunk size:

```text
5,000 samples
```

### Estimate storage before starting

Depth dominates the storage requirement. A raw float32 depth sample of shape `(1, 120, 160)` contains 19,200 values, or about 76.8 KB before filesystem/array overhead. For 200,000 samples, depth alone can require roughly 15 GB if stored uncompressed as float32. Check the script's dtype and your free space before running:

```bash
df -h .
```

Inspect generated arrays:

```bash
python - <<'PY'
from pathlib import Path
import numpy as np

for pattern in ('d_*.npy', 'l_*.npy', 'p_*.npy', 'z_*.npy'):
    files = sorted(Path('_sup_latent').glob(pattern))
    if not files:
        print(pattern, 'NOT FOUND')
        continue
    a = np.load(files[0], mmap_mode='r')
    print(pattern, 'count=', len(files), 'first shape=', a.shape, 'dtype=', a.dtype)
PY
```

Do not begin student training if the modalities have different sample counts.

## Stage 3: train the lightweight student

Run:

```bash
python train_student_supervised.py | tee student_distillation.log
```

Current trainer settings include:

- epochs: `200`;
- batch size: `512`;
- learning rate: `3e-4`;
- optimizer: AdamW;
- target: current stored teacher fused latent vector;
- loss in the released script: fused-latent mean-squared error.

Expected output:

```text
student_fusion.pt
```

The trainer may save only when an epoch improves the tracked loss and may evaluate save conditions at a fixed interval. Confirm that the timestamp changed:

```bash
ls -lh --time-style=long-iso student_fusion.pt
```

### Critical distinction from the paper

The manuscript objective contains four weighted terms:

```text
fused latent + depth feature + LiDAR feature + proprioceptive feature
```

The current snapshot trainer uses only the fused latent target. See [Implementing the paper's full feature loss](#implementing-the-papers-full-feature-loss) before claiming exact manuscript reproduction.

## Stage 4: attach the teacher PPO heads to the student

Run:

```bash
python swap_supervised_student_heads.py | tee head_swap.log
```

Expected output:

```text
models/PPO_teacher_heads_supervised_student.zip
```

This step creates an initial student policy by combining:

- the compact student feature extractor;
- the already trained teacher PPO actor and critic heads.

The teacher and student use a compatible fused latent size, which is why this swap is possible.

Verify output:

```bash
ls -lh models/PPO_teacher_heads_supervised_student.zip
```

## Stage 5: fine-tune only the actor and critic heads

Run:

```bash
python ppo_finetune_swapped_student.py | tee student_head_finetune.log
```

The current script is designed to:

- load the swapped student policy;
- keep the student feature extractor frozen;
- train only the policy/value heads under corrupted observations;
- run for approximately `100,000` additional environment steps;
- use a learning rate around `1e-4` for this phase;
- save warm-start, final, and best checkpoints.

Expected outputs:

```text
models/PPO_student_warm0.zip
models/PPO_student.zip
models/PPO_student_best.zip
```

Confirm that student weights remain frozen by inspecting trainable parameter counts in the script or adding a temporary diagnostic:

```python
for name, parameter in model.policy.named_parameters():
    if parameter.requires_grad:
        print(name)
```

Only the intended actor/critic parameters should be listed.

## About `ZMAIN_supervised_distillation.py`

The file is a convenience orchestrator, but in the uploaded snapshot some early stages are commented out. It therefore should not be treated as a clean “train everything from scratch” entry point without inspection.

Open it first:

```bash
sed -n '1,240p' ZMAIN_supervised_distillation.py
```

For a reliable first reproduction, run the five scripts manually in the order documented above. This makes failures and outputs easier to identify.

## Back up a completed run

Use unique directories so a later run does not overwrite the checkpoints used in a paper table:

```bash
RUN_ID="$(date +%Y%m%d_%H%M%S)"
mkdir -p "runs/${RUN_ID}"
cp -a models student_fusion.pt feature_extractor.pt \
  teacher_training.log latent_dataset.log student_distillation.log \
  head_swap.log student_head_finetune.log \
  "runs/${RUN_ID}/" 2>/dev/null || true

git rev-parse HEAD > "runs/${RUN_ID}/git_commit.txt"
pip freeze > "runs/${RUN_ID}/pip_freeze.txt"
```

---

# Train the ablation and baseline methods

The manuscript compares JKN-DRL with classical planners, direct PPO variants, an action-distillation baseline, and a tree policy.

## A. PPO-S: lightweight student trained directly on corruption

Purpose: determine whether gains come only from the compact student architecture rather than privileged feature distillation.

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/student_only'
python ppo_student_corruption.py | tee ppo_student_only.log
```

Expected output:

```text
PPO_student_only/PPO_student_best.zip
```

This model uses the same lightweight architecture as JKN-DRL but is trained end-to-end with PPO under corrupted observations.

## B. PPO-T: high-capacity teacher trained directly on corruption

Purpose: test whether simply increasing capacity and training directly on degraded observations is sufficient.

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/rldg'
python ppo_teacher_supervised.py | tee ppo_teacher_corrupt.log
```

Expected outputs:

```text
models/PPO_teacher.zip
models/PPO_teacher_best.zip
```

Despite the filename containing `supervised`, this folder's teacher path is the corrupted-observation training baseline. Always verify `env_utils.py` and the environment constructor before reusing the script.

## C. Action-distillation baseline

The code folder is named `rldg`, and the evaluator may print `RLDG`. The manuscript table uses the label `RLKN`. Because the archive does not contain a formal alias manifest, this README does not silently claim that the two names are necessarily interchangeable. Confirm the final naming before publication.

### Step C1: generate state-action pairs

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/rldg'
python make_supervised_action_dataset.py | tee action_dataset.log
```

The script collects corrupted student observations paired with teacher actions.

Expected directory/files are generated under the folder defined inside the script, typically using chunked NumPy arrays.

Inspect the output path before starting:

```bash
grep -nE 'OUT|DIR|dataset|_sup' make_supervised_action_dataset.py
```

### Step C2: train the imitation student

```bash
python imitate.py | tee action_imitation.log
```

Current trainer settings include approximately:

- `200` epochs;
- batch size `512`;
- learning rate `1e-3`.

Expected output:

```text
bc_action_student.pt
```

### Optional orchestrator

```bash
python ZMAIN_supervised_distillation.py
```

Inspect it before use, because orchestration scripts can overwrite prior artifacts or assume datasets that are not present.

## D. Decision-tree policy-distillation baseline

The tree baseline approximates expert actions with a compact decision tree.

### Step D1: train or provide its expert teacher

The `tree/` directory includes a teacher-training script but does not include a `models/` folder in the released snapshot. Train the teacher or copy an explicitly compatible teacher checkpoint.

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/tree'
python ppo_teacher_supervised.py | tee tree_teacher.log
```

Before running, inspect the expected model output path:

```bash
grep -nE 'models|save|PPO_teacher' ppo_teacher_supervised.py
```

### Step D2: create the action dataset

```bash
python make_supervised_action_dataset.py | tee tree_action_dataset.log
```

### Step D3: fit the decision tree

```bash
python tree.py | tee decision_tree_training.log
```

The current tree implementation uses settings including:

```text
max_depth = 12
min_samples_leaf = 20
```

Expected output:

```text
msviper_tree.pkl
```

A pre-trained `msviper_tree.pkl` is already included for evaluation.

### Do not confuse `imitate.py` and `tree.py`

The folder contains both scripts. `tree.py` is the direct decision-tree fitting path. Read `ZMAIN_supervised_distillation.py` before relying on it: in the uploaded snapshot it may call only `imitate.py`, while the required dataset is not included.

## E. DWA classical baselines

No learning is required.

Fast configuration:

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/test'
python eval_dwa_fast.py | tee dwa_fast.log
```

Accurate configuration:

```bash
python eval_dwa.py | tee dwa_accurate.log
```

The current implementations differ mainly in sampled action count:

| DWA variant | Linear samples | Angular samples | Candidate actions |
|---|---:|---:|---:|
| Fast | 3 | 5 | 15 |
| Accurate | 7 | 15 | 105 |

More candidates can improve local decision resolution but increase per-step computation. It does not guarantee better success in every terrain.

---

# Evaluate all methods

## Evaluation protocol used by the repository

The common evaluator is configured for:

- fixed seed: `42`;
- `100` goals/episodes;
- maximum `1,000` control steps per episode;
- deterministic policy prediction;
- corrupted deployable observations for comparisons;
- a common included goal list;
- common termination criteria.

## Run one environment at a time

For each terrain:

1. edit `ugv_gazebo/worlds_kn/ugv_world.world` to select the exact terrain model;
2. stop all Gazebo processes;
3. relaunch Gazebo;
4. verify the selected model visually and in the world file;
5. run `eval.py`;
6. save the log under a world-specific filename;
7. record the commit and dependency versions.

Example:

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/test'
python eval.py | tee eval_harsh_mid_seed42.log
```

Repeat for every intended unseen world.

## Measuring timing fairly

Inference timing can be distorted by:

- first-call model initialization;
- CPU frequency scaling;
- simultaneous compilation or training;
- Gazebo graphics load;
- background processes;
- different PyTorch threading settings;
- different hardware.

For a careful timing comparison:

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

Then report:

- hardware model;
- operating system;
- PyTorch version;
- whether CUDA was used;
- warm-up count;
- number of timed decisions;
- mean and ideally standard deviation or percentile latency.

The manuscript numbers are platform-specific and should not be presented as universal constants.

## Memory-footprint interpretation

The reported learned-policy memory is a parameter-storage estimate. It is not the full runtime resident-set size. Actual deployment memory also includes:

- Python interpreter;
- ROS 2 middleware;
- PyTorch runtime;
- message buffers;
- camera conversion arrays;
- operating-system libraries.

Use the repository metric for model-to-model comparison, and a system profiler for total embedded memory.

---

# Latent-representation analysis

This analysis measures how well the learned fused representation separates two terrain conditions:

- `open`: primarily traversable free space;
- `hills`: raised or uneven terrain.

It computes complementary metrics and visualizations:

- Fisher score;
- Mahalanobis distance;
- Bhattacharyya mean and covariance terms;
- Linear Discriminant Analysis accuracy;
- LDA ROC AUC;
- three-component PCA classification accuracy;
- silhouette score;
- LDA projection;
- PCA projection;
- silhouette visualization;
- t-SNE visualization.

## Fastest path: regenerate results from included `.npz` data

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Latent_Analysis'
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate

python sep.py \
  --open teacher_ref_data/ref_open.npz \
  --hills teacher_ref_data/ref_hills.npz \
  --out-dir separability_results_z \
  --tsne
```

Expected outputs:

```text
separability_results_z/separability_metrics_z.csv
separability_results_z/separability_table_z.tex
separability_results_z/fig_lda.png
separability_results_z/fig_pca.png
separability_results_z/fig_sil.png
separability_results_z/fig_tse.png
```

EPS versions may also be produced for publication figures.

Inspect metrics:

```bash
column -s, -t < separability_results_z/separability_metrics_z.csv | less -S
```

## Important note about `run.txt`

The commands in `Latent_Analysis/run.txt` reference filenames that are not present in the uploaded snapshot. The actual analysis entry point in this repository is:

```text
sep.py
```

Use the command above rather than copying `run.txt` blindly.

## Important note about `main.py`

`Latent_Analysis/main.py` is a synthetic/demo analysis path. It is not the direct paper-data analysis entry point. Use `sep.py` with the included reference `.npz` files for the supplied results.

## Collect new latent data

### 1. Correct checkpoint paths

`collect_teacher_ref_strict.py` contains relative model paths that may assume a different folder layout. From `Latent_Analysis/`, the current repository paths should point to files under:

```text
../Simulation experiments/supervised/
../Simulation experiments/student_only/
```

Inspect before running:

```bash
grep -nE 'PPO_|student_fusion|supervised|student_only' collect_teacher_ref_strict.py
```

Update the paths to match this repository exactly.

### 2. Disable the live OpenCV preview for headless collection

`Latent_Analysis/env_core.py` can display depth pairs through an OpenCV window. This can slow collection or fail on a headless machine. Search for:

```bash
grep -n 'show_depth_pair' env_core.py
```

Comment out or guard that call when running without a display.

### 3. Launch the required terrain

Start Gazebo with the open or hills condition you intend to label. Do not collect both labels from the same unchanged world.

### 4. Run collection

The collector supports labels and controller choices such as:

```text
--name open|hills
--drive teacher|student|jkn
--seconds <collection duration>
```

Check the exact current CLI:

```bash
python collect_teacher_ref_strict.py --help
```

Example pattern:

```bash
python collect_teacher_ref_strict.py \
  --name open \
  --drive jkn \
  --seconds 600
```

Then change the world/condition and collect `hills` using the same model and duration.

### 5. Validate the generated `.npz` files

```bash
python - <<'PY'
import numpy as np
from pathlib import Path

for path in sorted(Path('teacher_ref_data').glob('*.npz')):
    with np.load(path) as data:
        print(path)
        for key in data.files:
            print(' ', key, data[key].shape, data[key].dtype)
PY
```

For a fair comparison, use balanced classes or explicitly apply balancing in the analysis. Record the sample count, policy, corruption profile, world, and collection duration.

---

# Real-robot deployment

> **Safety warning:** This code commands a physical mobile robot. Test with the wheels lifted or the robot mechanically restrained first. Keep an accessible emergency stop. Start with a very low velocity limit. Never test near people, traffic, stairs, water, fragile equipment, or an unprotected drop.

The physical platform described in the manuscript is a Waveshare UGV Rover with Jetson Orin, ROS 2, depth camera, LiDAR, IMU, wheel odometry, and GPS-RTK.

Official platform documentation:

```text
https://www.waveshare.com/wiki/UGV_Rover_Jetson_Orin_ROS2
```

The Waveshare environment commonly runs ROS 2 Humble inside a Docker container. Follow the platform documentation for entering the ROS environment, camera ownership, serial-device access, and startup services. Waveshare's main application may hold the camera or serial port; stop conflicting services before running this node.

## 1. Copy the missing deployment files

The deployment script imports `nets_student2.py` and expects both a PPO archive and a student extractor file. They are not initially present in the uploaded `real deployment/` folder.

From the repository root:

```bash
cp 'Simulation experiments/supervised/models/PPO_student_best.zip' \
   'real deployment/JKN.zip'

cp 'Simulation experiments/supervised/student_fusion.pt' \
   'real deployment/student_fusion.pt'

cp 'Simulation experiments/supervised/nets_student2.py' \
   'real deployment/nets_student2.py'
```

Verify:

```bash
ls -lh 'real deployment/'
```

Expected relevant files:

```text
Real_JKN_DRL.py
JKN.zip
student_fusion.pt
nets_student2.py
```

## 2. Check topic names

The current deployment node expects:

| Data | Topic in code |
|---|---|
| Velocity command | `/cmd_vel` |
| LiDAR | `/scan` |
| Depth image | `/oak/stereo/image_raw` |
| Odometry | `/odom` |
| GPS fix | `/fix` |
| IMU | `/imu/data` |

List active topics:

```bash
ros2 topic list
```

Check each type:

```bash
ros2 topic type /scan
ros2 topic type /oak/stereo/image_raw
ros2 topic type /odom
ros2 topic type /fix
ros2 topic type /imu/data
```

Check that messages are actually arriving:

```bash
ros2 topic hz /scan
ros2 topic hz /oak/stereo/image_raw
ros2 topic hz /odom
ros2 topic hz /fix
ros2 topic hz /imu/data
```

If your robot uses different names, edit the subscriptions in `Real_JKN_DRL.py` or remap topics explicitly. Do not change names by guesswork; use `ros2 topic info -v <topic>` to confirm publishers and message types.

## 3. Understand the deployment constants

The uploaded script includes values similar to:

```text
GOAL = (9, 9)
MODEL = JKN.zip
H = 120
W = 160
V_MAX = 0.8 m/s
W_MAX = 1.8 rad/s
SAFE = 0.30 m
CONTROL_RATE = 10 Hz
GOAL_RADIUS = 0.50 m
MAX_TILT = 30 degrees
```

`V_MAX = 0.8 m/s` is much larger than the simulation environment's approximate `0.2 m/s` limit. This is a deployment risk and a distribution shift. Begin with a much smaller value, such as `0.05` or `0.10 m/s`, and increase only after controlled validation.

## 4. Confirm the goal coordinate frame

The code's goal is a two-dimensional coordinate. The deployment node combines GPS/IMU/odometry logic to estimate robot-relative navigation quantities. Before motion, determine:

- whether `(9, 9)` is interpreted in meters;
- which local origin is used;
- how GPS latitude/longitude are converted;
- whether the first valid GPS fix initializes the local frame;
- whether odometry and GPS axes use the same convention;
- whether the heading sign matches the robot frame.

A wrong coordinate-frame assumption can make a correctly loaded policy drive in the wrong direction.

Print and inspect the computed distance and heading error while publishing zero velocity before enabling motion.

## 5. Start in read-only/zero-motion mode

Before the first physical run, temporarily force every command to zero immediately before publication:

```python
cmd.linear.x = 0.0
cmd.angular.z = 0.0
```

Use this mode to verify:

- depth conversion succeeds;
- LiDAR has 180 usable front-sector samples;
- IMU roll and pitch are reasonable;
- goal distance and heading error update correctly;
- the model loads on CPU;
- inference runs at the expected control frequency;
- no NaN or infinite observations appear.

Only remove the zero override after all checks pass.

## 6. Run the node

Inside the ROS 2 environment/container:

```bash
cd '/home/ws/ugv_ws/src/ugv_main/real deployment'
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash

python3 Real_JKN_DRL.py
```

Run from the deployment folder because the model filenames are relative.

## 7. Stop behavior

The node should publish zero velocity when it terminates. Independently prepare a manual stop command:

```bash
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.0}, angular: {z: 0.0}}"
```

For stronger safety, run a separate watchdog that publishes zero if policy commands stop arriving or if an emergency-stop input is triggered.

## 8. Current physical termination logic

The script includes conditions such as:

- goal distance below approximately `0.50 m`;
- excessive roll or pitch above `30 degrees`;
- obstacle distance below approximately `0.30 m` for multiple consecutive scans;
- manual shutdown or node error.

Do not rely on a neural policy as the only safety layer. A hard motor-level emergency stop and independent collision watchdog are still required.

## 9. Measure physical inference time

The deployment script reports inference timing. For a robust benchmark:

- discard initial warm-up calls;
- run enough control steps;
- report mean and a high percentile such as p95 or p99;
- state JetPack, PyTorch, CPU/GPU mode, and power mode;
- separate model inference from ROS message waiting and image conversion.

## 10. Reproduce the physical trial protocol

The manuscript used:

- 10 feasible start-goal configurations;
- four repetitions per configuration;
- 20 dusty daytime trials;
- 20 synthetic-illumination nighttime trials;
- 40 total trials;
- success only when the goal was reached without collision, unsafe tilt, or timeout.

Create a trial sheet containing at least:

| Field | Example |
|---|---|
| Trial ID | `day_cfg03_rep2` |
| Condition | dusty daytime |
| Start position | measured coordinates |
| Initial yaw | degrees/radians |
| Goal position | measured coordinates |
| Model checksum | SHA-256 |
| Success | yes/no |
| Termination reason | goal/collision/tilt/timeout |
| Duration | seconds |
| Mean tilt | degrees |
| Mean/p95 inference | milliseconds |
| Notes | lighting, dust, human intervention |

Compute a model checksum before the campaign:

```bash
sha256sum JKN.zip student_fusion.pt nets_student2.py
```

---

# Paper-aligned configuration checklist

This section describes the manuscript settings that should be matched for a strict paper reproduction. These changes are not all implemented or validated in the current snapshot. Apply them in a dedicated branch and test each change.

## Manuscript environment and control settings

| Parameter | Paper value |
|---|---:|
| Control period | `0.10 s` |
| Depth resolution | `160 × 120` (`W × H`) |
| LiDAR beams | `180` |
| Wheel radius | `0.04 m` |
| Wheelbase | `0.22 m` |
| Goal radius | `0.50 m` |
| Safety radius | `0.35 m` |
| Safe tilt | `30 degrees` |
| Maximum episode horizon | `1,000 steps` |

The current code represents depth arrays as `(H, W) = (120, 160)`, which is consistent with an image resolution written as `(W, H) = (160, 120)`. Do not swap the axes in the neural network.

The included Gazebo SDF may use physical dimensions that do not exactly match the paper's simplified wheel geometry. Do not edit the SDF solely because the paper uses a kinematic equation; first confirm whether those values are intended for the actual simulated model.

## Manuscript reward coefficients

| Symbol/term | Paper value |
|---|---:|
| Progress coefficient `alpha_p` | `1.50` |
| Inclination coefficient `alpha_i` | `0.05` |
| Heading coefficient `alpha_h` | `0.05` |
| Clearance coefficient `alpha_c` | `0.30` |
| Escape coefficient `alpha_e` | `0.05` |
| Goal reward `R_g` | `+50.0` |
| Collision/unsafe penalty `R_o` | `-10.0` |
| Unsafe tilt penalty `R_s` | `-10.0` |

The current `compute_reward` implementation does not use all of those values. Search every copy before patching:

```bash
grep -RIn 'compute_reward\|alpha_p\|goal_reward\|100.0\|10.0' \
  'Simulation experiments' Latent_Analysis
```

There are duplicated environment files across experiment folders. A change in only one copy creates an invalid comparison.

## Manuscript training schedule

| Stage | Paper setting |
|---|---:|
| Teacher PPO | `400,000` environment steps |
| Student data/training exposure | `200,000` environment steps |
| Distillation epochs | `200` |
| Distillation optimizer | Adam |
| Distillation batch size | `512` |
| Distillation learning rate | `3 × 10^-4` |
| Head fine-tuning | `100,000` environment steps |

The snapshot trainer uses AdamW for the student. For exact alignment, use the optimizer stated in the manuscript unless the paper is revised to match the released code.

## Manuscript sensor-corruption ranges

### Depth profile

| Corruption | Range/choice |
|---|---|
| Pixel dropout probability | `[0.02, 0.10]` |
| Gaussian noise standard deviation | `[0, 0.05]` |
| Scale factor | `[0.95, 1.05]` |
| Bias | `[-0.03, 0.03]` |
| Speckle noise standard deviation | `[0, 0.10]` |
| Blur kernel | `{0, 3, 5, 7, 9, 11, 13}` |
| Quantization step | `{0, 1/32, 1/16, 1/8, 1/4}` |
| Row dropout probability | `[0, 0.10]` |
| Column dropout probability | `[0, 0.06]` |
| Saturation/dropout probability | `[0, 0.08]` |
| Shift fraction | `[0, 0.03]` |
| Gamma factor | `[0.70, 1.50]` |
| Second-blur probability | `[0, 0.40]` |

### LiDAR profile

| Corruption | Range |
|---|---|
| Range-noise standard deviation | `[0, 0.02]` |
| Beam-dropout probability | `[0, 0.05]` |
| Outlier probability | `[0, 0.02]` |
| Bias | `[-0.02, 0.02]` |

### Proprioceptive profile

| Corruption | Range |
|---|---|
| Additive-noise standard deviation | `[0, 0.02]` |
| Bias | `[-0.01, 0.01]` |

The manuscript draws one corruption profile at the beginning of each episode and holds it fixed during that episode. Confirm the current implementation does the same rather than sampling unrelated severity at every frame.

## Implementing the paper's full feature loss

The manuscript loss is conceptually:

```text
L = 1.0 * MSE(student_fused, teacher_fused)
  + 0.5 * MSE(student_depth_feature, teacher_depth_feature)
  + 0.5 * MSE(student_lidar_feature, teacher_lidar_feature)
  + 0.5 * MSE(student_prop_feature, teacher_prop_feature)
```

The current dataset stores only the final fused target `z`. A full implementation needs these changes:

1. Update teacher and student network forward methods so they can return:
   - depth branch feature;
   - LiDAR branch feature;
   - proprioception branch feature;
   - fused latent.
2. During data generation, store the clean teacher targets for all four outputs.
3. During each student batch, compute all four student outputs from corrupted inputs.
4. Compute the weighted loss above.
5. Preserve matching dimensions between corresponding teacher and student branch features, or introduce fixed projection layers and document them.
6. Validate that teacher outputs are detached and teacher parameters receive no gradients.
7. Save all loss components separately for debugging.

Example training logic:

```python
with torch.no_grad():
    t_depth, t_lidar, t_prop, t_fused = teacher.forward_features(clean_obs)

s_depth, s_lidar, s_prop, s_fused = student.forward_features(corrupt_obs)

loss_fused = mse(s_fused, t_fused)
loss_depth = mse(s_depth, t_depth)
loss_lidar = mse(s_lidar, t_lidar)
loss_prop = mse(s_prop, t_prop)

loss = (
    1.0 * loss_fused
    + 0.5 * loss_depth
    + 0.5 * loss_lidar
    + 0.5 * loss_prop
)
```

This example describes the required structure; it is not a drop-in patch because the exact feature names and tensor dimensions must match the repository classes.

## Paper-aligned validation before a long run

Run a short smoke test first:

- teacher: 1,000 to 5,000 steps;
- dataset: 1,000 samples;
- student: 2 epochs;
- head swap: once;
- fine-tune: 1,000 steps;
- evaluation: 3 to 5 episodes.

Confirm:

- no NaNs;
- every tensor shape is correct;
- all four losses decrease;
- teacher remains frozen during distillation;
- student remains frozen during head fine-tuning;
- model serialization and reload work;
- the robot receives fresh sensor data after resets.

Only then restore the paper-scale settings.

---

# Expected outputs and result tables

## Manuscript-reported comparison with baselines

Higher is better for success rate. Lower is better for tilt, parameter memory, and inference time.

| Env. | Policy | SR (%) | TM (deg) | MF (MB) | IT (ms) |
|---|---|---:|---:|---:|---:|
| (a) | DWA-Fst | 41 | 0.521 | — | 0.066 |
| (a) | DWA-Acc | 46 | 0.455 | — | 0.496 |
| (a) | RLKN | 60 | 2.585 | 0.097 | 0.317 |
| (a) | MSVIPER | 65 | 2.612 | 0.261 | 0.188 |
| (a) | **JKN-DRL** | **82** | 2.676 | 0.137 | 0.511 |
| (b) | DWA-Fst | 41 | 0.521 | — | 0.066 |
| (b) | DWA-Acc | 46 | 0.455 | — | 0.496 |
| (b) | RLKN | 31 | 0.216 | 0.097 | 0.410 |
| (b) | MSVIPER | 35 | 0.283 | 0.261 | 0.230 |
| (b) | **JKN-DRL** | **66** | 0.320 | 0.137 | 0.651 |
| (c) | DWA-Fst | 37 | 10.842 | — | 0.063 |
| (c) | DWA-Acc | 29 | 8.186 | — | 0.491 |
| (c) | RLKN | 41 | 10.217 | 0.097 | 0.318 |
| (c) | MSVIPER | 42 | 10.971 | 0.261 | 0.184 |
| (c) | **JKN-DRL** | **53** | 10.741 | 0.137 | 0.516 |

## Manuscript-reported ablation table

`PPO-T*` is the clean privileged teacher evaluated under corrupted deployment input. `PPO-T` is the high-capacity model trained directly under corruption. `PPO-S` is the lightweight model trained directly under corruption.

| Env. | Policy | SR (%) | TM (deg) | MF (MB) | IT (ms) |
|---|---|---:|---:|---:|---:|
| (a) | PPO-T* | 24 | 2.493 | 0.353 | 1.709 |
| (a) | PPO-T | 64 | 2.843 | 0.353 | 1.862 |
| (a) | PPO-S | 63 | 3.395 | 0.137 | 0.514 |
| (a) | **JKN-DRL** | **82** | 2.676 | 0.137 | 0.511 |
| (b) | PPO-T* | 11 | 0.330 | 0.353 | 3.564 |
| (b) | PPO-T | 31 | 0.310 | 0.353 | 3.837 |
| (b) | PPO-S | 39 | 0.262 | 0.137 | 0.653 |
| (b) | **JKN-DRL** | **66** | 0.320 | 0.137 | 0.651 |
| (c) | PPO-T* | 12 | 9.750 | 0.353 | 2.037 |
| (c) | PPO-T | 38 | 10.983 | 0.353 | 1.910 |
| (c) | PPO-S | 42 | 10.774 | 0.137 | 0.509 |
| (c) | **JKN-DRL** | **53** | 10.741 | 0.137 | 0.516 |

## Manuscript-reported latent separability

| Model | Fisher | Mahalanobis | Bhatt. mean | Bhatt. cov. | LDA Acc. | LDA AUC | PCA3 Acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPO-T* | 4794.472 | 3.528 | 1.556 | 69.286 | 0.931 ± 0.002 | 0.980 ± 0.001 | 0.909 ± 0.001 |
| PPO-S | 1257.338 | 2.123 | 0.564 | 60.289 | 0.861 ± 0.002 | 0.931 ± 0.001 | 0.832 ± 0.002 |
| **JKN-DRL** | **4773.081** | **3.038** | **1.154** | 34.897 | **0.906 ± 0.001** | **0.963 ± 0.002** | **0.884 ± 0.002** |

Reported silhouette scores:

| Model | Silhouette score |
|---|---:|
| PPO-T* | 0.221 |
| PPO-S | 0.057 |
| JKN-DRL | 0.207 |

A lower Bhattacharyya covariance term is not automatically worse: that term measures covariance-shape mismatch rather than class-center separation. Interpret it jointly with the mean-separation and classification measures.

## Local `results.txt` warning

`Simulation experiments/test/results.txt` is a local experimental log and does not exactly match all manuscript table entries, particularly some DWA values. Preserve the file as provenance, but do not use it as the canonical final table without identifying:

- the world model;
- code commit;
- goal list;
- DWA settings;
- number of episodes;
- machine and timing protocol.

---

# Troubleshooting

## `ModuleNotFoundError: No module named 'rclpy'`

Cause: ROS 2 was not sourced, or the virtual environment cannot see system packages.

Fix:

```bash
source /opt/ros/humble/setup.bash
deactivate 2>/dev/null || true
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
```

## `Package 'ugv_gazebo' not found`

Cause: workspace not built or not sourced.

Fix:

```bash
cd /home/ws/ugv_ws
colcon build --symlink-install --packages-select ugv_gazebo
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 pkg prefix ugv_gazebo
```

## CMake says an install directory does not exist

Apply [Fix 1](#fix-1-remove-non-existent-install-directories-from-cmake). The current archive does not include every directory listed in the original `install(DIRECTORY ...)` command.

## `catkin` build-tool dependency error in a ROS 2 package

Apply [Fix 2](#fix-2-correct-the-ros-2-build-tool-dependency).

## Gazebo cannot find `model://harsh`

Set the model path in the same terminal that launches Gazebo:

```bash
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"
```

Then verify:

```bash
test -f /home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models/harsh/model.config && echo OK
```

## Python node receives no sensor data

Check:

```bash
echo "$ROS_DOMAIN_ID"
echo "$GAZEBO_MASTER_URI"
ros2 topic list
ros2 topic hz /scan
```

The most common cause is inconsistent `ROS_DOMAIN_ID` values between terminals.

## The script waits forever after reset

Possible causes:

- Gazebo `/reset_world` service unavailable;
- sensor plugins stopped publishing;
- stale entity state;
- Python waiting for a new observation after a reset;
- Gazebo is paused.

Check:

```bash
ros2 service list | grep reset
ros2 topic hz /scan
ros2 topic hz /odom_fused
```

Restart Gazebo if sensor plugins do not recover.

## `FileNotFoundError` for a model that clearly exists

The code uses relative paths. Run the script from its own folder.

Example:

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/test'
python eval.py
```

Do not run `python '/absolute/path/to/eval.py'` from an unrelated working directory unless you first update the script to use paths based on `__file__`.

## Stable-Baselines3 checkpoint fails to load

Check versions:

```bash
python - <<'PY'
import gymnasium, stable_baselines3, torch
print(gymnasium.__version__)
print(stable_baselines3.__version__)
print(torch.__version__)
PY
```

Use SB3 `2.7.0` and Gymnasium `1.2.2` first. A warning about the original PyTorch version does not always mean failure, but a custom feature-extractor import must resolve to the matching class definition.

## `No module named nets_student2`

Run from the directory containing `nets_student2.py`, or add that folder to `PYTHONPATH`. For real deployment, copy the file as documented above.

## `JKN.zip` or `student_fusion.pt` missing in real deployment

Run the three copy commands in [Copy the missing deployment files](#1-copy-the-missing-deployment-files).

## OpenCV error: cannot connect to display

The latent collector may show a depth preview. Disable `show_depth_pair` in `Latent_Analysis/env_core.py`, or use a valid X display.

## t-SNE is slow

t-SNE can be expensive for large datasets. First run without `--tsne` to validate the rest of the pipeline:

```bash
python sep.py \
  --open teacher_ref_data/ref_open.npz \
  --hills teacher_ref_data/ref_hills.npz \
  --out-dir separability_results_no_tsne
```

Then run t-SNE on a documented subsample if necessary.

## CUDA out-of-memory

The reference checkpoint was saved with GPU disabled. Use CPU or reduce student batch size:

```bash
export CUDA_VISIBLE_DEVICES=''
```

If reducing the batch size, record the changed value because optimization behavior can change.

## `_sup_latent` consumes too much disk

Options:

- verify arrays are float32 rather than float64;
- reduce sample count for smoke testing;
- store depth as float16 only after validating the accuracy impact;
- use compressed chunk formats, with a measured I/O trade-off;
- place the dataset on a larger disk and symlink it.

Do not claim paper reproduction after changing sample count or numerical precision unless the impact is evaluated.

## Goal sampler uses the wrong terrain mesh

The environment currently points to the `harsh` collision mesh. When switching worlds, either update the mesh path to the matching terrain or verify the fixed included goal set manually. Invalid goals can inflate failures for reasons unrelated to the policy.

## Robot moves too quickly on the real platform

Stop immediately. The physical `V_MAX` is larger than the simulation speed. Reduce it before the next run and retest with the wheels lifted.

## Depth topic exists but conversion fails

Inspect encoding:

```bash
ros2 topic echo --once /oak/stereo/image_raw | head -40
```

The node must correctly handle the camera's depth encoding and units. Common encodings include 16-bit unsigned integer millimeters and 32-bit float meters. A unit mismatch can turn every obstacle into either “very close” or “very far.”

---

# Reproducibility checklist

Use this checklist for every result that may appear in a paper or release.

## Code and environment

- [ ] Record the exact Git commit.
- [ ] Record all uncommitted changes with `git diff`.
- [ ] Save `pip freeze`.
- [ ] Record ROS distribution and Gazebo version.
- [ ] Record CPU, GPU, RAM, and operating system.
- [ ] Record `ROS_DOMAIN_ID` and `GAZEBO_MASTER_URI`.
- [ ] Save the selected world file and terrain-model URI.

## Training

- [ ] Record random seed.
- [ ] Record total environment steps for every stage.
- [ ] Record PPO hyperparameters.
- [ ] Record reward coefficients.
- [ ] Record corruption ranges and whether they are sampled per episode or per step.
- [ ] Record dataset sample count and dtype.
- [ ] Record optimizer, learning rate, batch size, and epochs.
- [ ] Verify teacher is frozen during distillation.
- [ ] Verify student extractor is frozen during head fine-tuning.
- [ ] Save final, best, and warm-start checkpoints separately.
- [ ] Compute checksums for every evaluated checkpoint.

## Evaluation

- [ ] Use the same 100 goals for every policy.
- [ ] Verify every goal is feasible in the selected world.
- [ ] Use the same termination thresholds.
- [ ] Use deterministic prediction where intended.
- [ ] Report number of episodes.
- [ ] Save raw per-episode outcomes, not only aggregate means.
- [ ] Record termination reasons.
- [ ] Record both mean and uncertainty across multiple seeds when possible.
- [ ] Separate model inference time from simulator/sensor waiting.

## Real robot

- [ ] Validate topic names and message types.
- [ ] Validate depth encoding and units.
- [ ] Validate coordinate frames and heading sign.
- [ ] Start with low speed and wheels lifted.
- [ ] Keep an emergency stop available.
- [ ] Use an independent safety watchdog.
- [ ] Record each start, orientation, goal, condition, and repetition.
- [ ] Record interventions and failed sensor periods.
- [ ] Compute model checksums before the trial campaign.

---

# Frequently asked questions

## Can I evaluate the repository without retraining?

Yes. The archive includes the principal checkpoints, the fixed 100-goal evaluation file, the decision-tree model, and latent-analysis reference data. You still need ROS 2, Gazebo, the repository packaging fixes, and a running simulator.

## Can I reproduce the manuscript exactly by running `ZMAIN_supervised_distillation.py`?

No. In the uploaded snapshot, some stages in that orchestrator are commented out, and the current distillation loss/corruption/reward settings do not fully match the manuscript. Run stages manually and use the paper-aligned checklist.

## Why are there many copies of `env_core.py`, `env_teacher.py`, and `env_utils.py`?

Each experiment folder was made self-contained around a particular method. This is convenient during research but creates a configuration-drift risk. When changing a shared threshold, reward, topic, or corruption profile, search all copies and decide deliberately which experiments should receive the same change.

## Why is the depth tensor `(1, 120, 160)` while the paper says `(160, 120)`?

The paper lists image resolution as width × height. The network tensor is channel × height × width. These are consistent:

```text
paper:  W=160, H=120
code:   C=1, H=120, W=160
```

## Why does the student need the same latent size as the teacher?

The existing pipeline attaches the previously trained teacher PPO heads to the student. Those heads expect a fixed feature dimension. The student therefore produces a compatible 64-dimensional fused latent vector.

## Why fine-tune only the heads after distillation?

The intent is to preserve the distilled perception representation while adapting the action and value mapping to the student's actual feature distribution under corruption. Updating the entire student at this stage could erase some of the representation alignment, although this should be tested rather than assumed universally.

## Is lower mean tilt always better?

No. A policy can show low average tilt because it fails early or avoids challenging terrain and never reaches the goal. Interpret tilt jointly with success rate and termination reasons.

## Is the reported `0.137 MB` the total memory used on Jetson?

No. It is the learned-parameter memory estimate. Total process memory is much larger because it includes ROS 2, Python, PyTorch, sensor buffers, and operating-system libraries.

## Why might my inference time differ from the paper?

Latency depends on processor, Jetson power mode, PyTorch build, threading, warm-up, competing processes, image conversion, and whether the metric includes ROS overhead. Use the same timing boundary and report the platform.

## Can I use a different robot?

Possibly, but this is not plug-and-play. You must match or retrain for:

- sensor modalities and fields of view;
- normalization and units;
- action scaling;
- vehicle dynamics;
- coordinate frames;
- topic names;
- safety thresholds;
- camera resolution and depth encoding.

A policy trained for this UGV should not be assumed safe on another platform.

## Can I use ROS 2 Jazzy or modern Gazebo instead of Humble/Gazebo Classic?

A port is possible, but the current package and plugins target ROS 2 Humble and Gazebo Classic. A successful port is a new software configuration and should not be described as an exact reproduction without validation.

---

# Citing this work

During anonymous review, use a neutral placeholder in derived internal documents and do not add identifying information to the public repository.

```bibtex
@article{anonymous_jkn_drl,
  title   = {Learning to See Through Sensor Degradation for Autonomous Navigation},
  author  = {Anonymous Authors},
  journal = {Under Anonymous Review},
  year    = {2026}
}
```

Replace this entry after acceptance with the final title, author list, venue, volume, pages, year, and DOI.

---

# License

The uploaded ROS package metadata mentions a BSD-style license, but the repository does not currently include a top-level `LICENSE` file that clearly covers all simulation, learning, analysis, and deployment code.

Before public release:

1. choose the intended repository-wide license;
2. add the complete license text as `LICENSE`;
3. verify that all third-party meshes, robot models, and assets can be redistributed under compatible terms;
4. retain required attribution notices;
5. document any files governed by a different license.

Do not assume that a license field in one package manifest automatically licenses every file in the repository.

---

# Minimal command summary

For experienced users, the shortest supported flow is:

```bash
# Build
cd /home/ws/ugv_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select ugv_gazebo
source install/setup.bash

# Launch simulator in terminal A
export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://localhost:11346
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"
ros2 launch ugv_gazebo bringup.launch.py gui:=true

# Evaluate included models in terminal B
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate
export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://localhost:11346
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/test'
python eval.py

# Rebuild latent results without Gazebo
cd '/home/ws/ugv_ws/src/ugv_main/Latent_Analysis'
python sep.py \
  --open teacher_ref_data/ref_open.npz \
  --hills teacher_ref_data/ref_hills.npz \
  --out-dir separability_results_z \
  --tsne
```

For a fresh JKN-DRL run:

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/supervised'
python ppo_teacher_supervised.py
python make_supervised_latent_dataset.py
python train_student_supervised.py
python swap_supervised_student_heads.py
python ppo_finetune_swapped_student.py
```

Those five commands reproduce the **released snapshot pipeline**. Apply the [paper-aligned configuration checklist](#paper-aligned-configuration-checklist) before calling the run an exact manuscript reproduction.

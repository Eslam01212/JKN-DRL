

# JKN-DRL: Learning to See Through Sensor Degradation for Autonomous Navigation

> ROS 2, Gazebo, simulation, baseline comparisons, ablation, latent-analysis, corruption-robustness, and real-robot code for **Joint Knowledge Distillation-based Deep Reinforcement Learning (JKN-DRL)**.

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-blue)](https://docs.ros.org/en/humble/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Classic-orange)](https://classic.gazebosim.org/)
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.7.0-green)](https://stable-baselines3.readthedocs.io/)


## Anonymous-review note

The manuscript PDF, author names, affiliations, and identifying information are intentionally omitted during anonymous review.

## Contents

- [Project summary](#project-summary)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Launch the simulator](#launch-the-simulator)
- [Evaluate the included models](#evaluate-the-included-models)
- [Train JKN-DRL from scratch](#train-jkn-drl-from-scratch)
- [Train ablations and baselines](#train-ablations-and-baselines)
- [Evaluation protocol](#evaluation-protocol)
- [Latent-representation analysis](#latent-representation-analysis)
- [Real-robot deployment](#real-robot-deployment)
- [Main configuration](#main-configuration)
- [Reference results](#reference-results)
- [Troubleshooting](#troubleshooting)

---

## Project summary
https://github.com/user-attachments/assets/8a90dd50-a66a-4cf1-b1f8-3b75ec2e9852

Autonomous navigation becomes difficult when depth, LiDAR, or proprioceptive measurements are noisy, incomplete, blurred, shifted, or corrupted by lighting and environmental effects.

Unlike privileged-learning methods requiring additional sensors or simulator-only states, JKN-DRL defines **privileged information by observation quality**: the teacher and student use the same sensing modalities, but the teacher receives clean observations while the student receives degraded observations.

JKN-DRL uses two networks:

- A **high-capacity teacher** receives clean privileged depth, LiDAR, and proprioceptive observations.
- A **lightweight student** receives corrupted versions of the same observations.
- Feature-level knowledge distillation trains the student to reproduce the teacher's modality-specific features and fused latent representation.
- The teacher actor and critic heads are transferred to the student.
- The student encoder is frozen, and only the actor and critic heads are briefly fine-tuned under corrupted sensing.

The final student is designed for real-time deployment on a Waveshare UGV Rover with a Jetson Orin platform.

### Observations

| Modality | Code shape | Description |
|---|---:|---|
| Depth | `(1, 120, 160)` | Single normalized depth channel |
| LiDAR | `(180,)` | Front-facing LiDAR beams |
| Proprioception | `(6,)` | Goal distance, heading error, roll, pitch, linear velocity, and angular velocity |

All observations are normalized or clipped to `[-1, 1]`.

### Actions

The policy outputs two normalized actions:

```text
[linear action, angular action]
```

---

## Repository structure

```text
.
├── README.md
│
├── JKN/                               # Proposed JKN-DRL
│   ├── env_core.py
│   ├── env_teacher.py
│   ├── env_utils.py
│   ├── nets_teacher.py
│   ├── nets_student2.py
│   ├── ppo_teacher_supervised.py
│   ├── make_supervised_latent_dataset.py
│   ├── train_student_supervised.py
│   ├── swap_supervised_student_heads.py
│   ├── ppo_finetune_swapped_student.py
│   ├── plot_teacher_seeds.py
│   ├── ZMAIN_supervised_distillation.py
│   ├── gz.sh
│   └── models/
│       ├── seed_12/
│       │   ├── PPO_teacher_best.zip
│       │   ├── PPO_student_best.zip
│       │   └── loss_ablation/
│       │       ├── fused/
│       │       │   └── PPO_student_best.zip
│       │       ├── modality/
│       │       │   └── PPO_student_best.zip
│       │       └── both/
│       │           └── PPO_student_best.zip
│       ├── seed_42/
│       │   ├── PPO_teacher_best.zip
│       │   └── PPO_student_best.zip
│       └── seed_123/
│           ├── PPO_teacher_best.zip
│           └── PPO_student_best.zip
│
├── PL_KD/                             # Policy-level distillation
│   └── models/
│       └── seed_{12,42,123}/
│           └── teacher_arch/
│               └── PPO_action_student_bc.zip
│
├── CTS/                               # Concurrent feature distillation
│   └── models/
│       └── seed_{12,42,123}/
│           └── PPO_student_best.zip
│
├── RLKN/                              # Action-distillation baseline
│   └── models/
│       └── seed_{12,42,123}/
│           └── PPO_action_student_bc.zip
│
├── MSVIPER/                           # Decision-tree baseline
│   └── models/
│       └── seed_{12,42,123}/
│           └── msviper_tree.pkl
│
├── student_only_corrupt/              # PPO-S
│   └── PPO_student_only/
│       └── seed_{12,42,123}/
│           └── PPO_student_best.zip
│
├── teacher_only_corrupt/              # PPO-T
│   └── PPO_teacher_corruption/
│       └── seed_{12,42,123}/
│           └── PPO_teacher_best.zip
│
├── test/                              # Simulation evaluation
│   ├── eval.py
│   ├── goals_100.npy
│   ├── per_seed.csv
│   └── eval_severity.py
│
├── Latent_Analysis/                   # Latent representation analysis
│   ├── collect_teacher_ref_strict.py
│   ├── sep.py
│   ├── teacher_ref_data/
│   └── separability_results_z/
│
├── ugv_gazebo/                        # ROS 2 / Gazebo
│   ├── launch/
│   ├── models/
│   ├── worlds_kn/
│   ├── urdf/
│   ├── config/
│   ├── meshes/
│   ├── CMakeLists.txt
│   └── package.xml
│
└── real deployment/                   # Physical UGV deployment
    └── Real_JKN_DRL.py

```

### Important files

| File | Purpose |
|---|---|
| `supervised/ppo_teacher_supervised.py` | Train the clean privileged teacher with PPO |
| `supervised/make_supervised_latent_dataset.py` | Collect paired clean-teacher targets and corrupted student inputs |
| `supervised/train_student_supervised.py` | Train the lightweight student by feature-level distillation |
| `supervised/swap_supervised_student_heads.py` | Attach the teacher PPO heads to the student encoder |
| `supervised/ppo_finetune_swapped_student.py` | Fine-tune only the actor and critic heads |
| `student_only/ppo_student_corruption.py` | Train the PPO-S ablation directly on corrupted observations |
| `rlkn/imitate.py` | Train the RLKN action-distillation student |
| `tree/tree.py` | Train the MSVIPER decision-tree policy |
| `test/eval.py` | Evaluate all learned policies on the same goals |
| `Latent_Analysis/sep.py` | Generate latent-separability metrics and figures |
| `real deployment/Real_JKN_DRL.py` | Run the final policy on the physical robot |

---

## Requirements

Recommended configuration:

- Ubuntu 22.04 or WSL2 Ubuntu 22.04;
- ROS 2 Humble;
- Gazebo Classic;
- Python 3.10;
- Stable-Baselines3 2.7.0;
- PyTorch;
- 16 GB RAM minimum, with 32 GB recommended for long training runs.

The real experiments use a Waveshare UGV Rover with Jetson Orin. Platform setup instructions are available in the [Waveshare UGV Rover ROS 2 guide](https://www.waveshare.com/wiki/UGV_Rover_Jetson_Orin_ROS2).

---

## Installation

### 1. Install ROS 2 and Gazebo dependencies

```bash
sudo apt update
sudo apt install -y \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-venv \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-gazebo-msgs \
  ros-humble-robot-localization \
  ros-humble-cv-bridge \
  ros-humble-rviz2
```

Source ROS 2:

```bash
source /opt/ros/humble/setup.bash
```

Initialize `rosdep` once:

```bash
sudo rosdep init || true
rosdep update
```

### 2. Clone the repository

The simulation environment currently uses an absolute terrain-mesh path under `/home/ws/ugv_ws/src/ugv_main`. Using this path is the simplest setup.

```bash
mkdir -p /home/ws/ugv_ws/src
cd /home/ws/ugv_ws/src
git clone <REPOSITORY_URL> ugv_main
cd ugv_main
```

When using a different location, replace the terrain path inside each `env_teacher.py` file with the correct local path.

### 3. Create the Python environment

```bash
cd /home/ws/ugv_ws/src/ugv_main
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the main Python dependencies:

```bash
python -m pip install \
  numpy==1.26.4 \
  gymnasium==1.2.2 \
  stable-baselines3==2.7.0 \
  torch \
  opencv-python \
  scipy \
  scikit-learn \
  matplotlib \
  pandas \
  joblib
```

### 4. Check the Gazebo package files

Before building, confirm that `ugv_gazebo/package.xml` uses:

```xml
<buildtool_depend>ament_cmake</buildtool_depend>
```

Also ensure that the `install(DIRECTORY ...)` list in `ugv_gazebo/CMakeLists.txt` contains only directories that exist in the repository.

### 5. Build the Gazebo package

```bash
cd /home/ws/ugv_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select ugv_gazebo
source install/setup.bash
```

---

## Launch the simulator

Use the same ROS domain and Gazebo master URI in every terminal.

```bash
export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://127.0.0.1:11346
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"
```

Launch Gazebo:

```bash
cd /home/ws/ugv_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch ugv_gazebo bringup.launch.py gui:=true
```

Check the required topics:

```bash
ros2 topic list
```

The simulation code expects:

```text
/cmd_vel
/scan
/camera/depth/image_raw
/odom_fused
/imu
/reset_world
```

Do not start training until these topics are available and updating.

### Switching terrain models

The terrain models are stored in:

```text
ugv_gazebo/models/harsh/
ugv_gazebo/models/harsh_mid/
ugv_gazebo/models/harsh_thin/
ugv_gazebo/models/harsh_uneven/
```

When changing the Gazebo terrain, also update the collision-mesh path in `env_teacher.py` so that goal sampling uses the matching terrain mesh.

---

## Evaluate the included models

### Terminal A: launch Gazebo

```bash
cd /home/ws/ugv_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://127.0.0.1:11346
export GAZEBO_MODEL_PATH="/home/ws/ugv_ws/src/ugv_main/ugv_gazebo/models:${GAZEBO_MODEL_PATH}"
ros2 launch ugv_gazebo bringup.launch.py gui:=true
```

### Terminal B: run evaluation

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/test'
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate
export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://127.0.0.1:11346
python eval.py
```

`eval.py` evaluates:

- PPO-T* clean teacher;
- PPO-T corrupted teacher;
- PPO-S direct lightweight policy;
- JKN-DRL;
- RLKN;
- MSVIPER.

It then runs the DWA scripts when their filenames are available.

The revised experiments also compare **standard policy-level knowledge distillation (PL-KD)** and **concurrent teacher--student feature distillation (CTS)**. Their training and evaluation should use the same environments, sensing conditions, and termination criteria. The commands listed above describe the models supported by the documented `eval.py`; no unverified filenames for the additional baselines are assumed here.

The model paths are defined at the top of:

```text
Simulation experiments/test/eval.py
```

Check those paths before evaluation if checkpoints were moved or renamed.

Run DWA separately when needed:

```bash
python eval_dwa.py
python eval_dwa_fast.py
```

---

## Train JKN-DRL from scratch

Keep Gazebo running in another terminal during all environment-interaction stages.

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/supervised'
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate
export ROS_DOMAIN_ID=21
export GAZEBO_MASTER_URI=http://127.0.0.1:11346
```

### Stage 1: train the clean teacher

```bash
python ppo_teacher_supervised.py
```

Main outputs:

```text
models/PPO_teacher.zip
models/PPO_teacher_best.zip
feature_extractor.pt
```

The teacher is trained for `200,000` environment steps. Evaluation starts at `50,000` steps and runs every `10,000` steps over `100` deterministic episodes. The best success-rate checkpoint is saved as `PPO_teacher_best.zip`.

### Stage 2: collect paired distillation data

```bash
python make_supervised_latent_dataset.py
```

The dataset contains `200,000` paired samples. For each sample:

- the teacher receives clean observations;
- the student input contains the corresponding corrupted observations;
- the teacher modality-specific features and fused latent representation are stored as distillation targets.

The generated chunks are written to:

```text
_sup_latent/
```

### Stage 3: train the lightweight student

```bash
python train_student_supervised.py
```

The intended feature-level objective is:

```text
L = 1.0 × fused-latent loss
  + 0.5 × depth-feature loss
  + 0.5 × LiDAR-feature loss
  + 0.5 × proprioception-feature loss
```

Training settings:

- epochs: `200`;
- batch size: `512`;
- optimizer: AdamW;
- learning rate: `3e-4`;
- weight decay: `1e-4`.

Main output:

```text
student_fusion.pt
```

### Stage 4: attach the teacher heads to the student

```bash
python swap_supervised_student_heads.py
```

Output:

```text
models/PPO_teacher_heads_supervised_student.zip
```

### Stage 5: fine-tune the actor and critic heads

```bash
python ppo_finetune_swapped_student.py
```

During this stage:

- the student feature extractor remains frozen;
- only the actor and critic heads are optimized;
- corrupted observations are used;
- the nominal training budget is `100,000` environment steps;
- the head learning rate is `1e-4`.

Main outputs:

```text
models/PPO_student_warm0.zip
models/PPO_student.zip
models/PPO_student_best.zip
```

The final JKN-DRL checkpoint used for evaluation is:

```text
Simulation experiments/supervised/models/PPO_student_best.zip
```

---

## Train ablations and baselines

### PPO-S: lightweight student trained directly on corruption

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/student_only'
python ppo_student_corruption.py
```

Output:

```text
PPO_student_only/PPO_student_best.zip
```

### PPO-T and RLKN action distillation

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/rlkn'
python ppo_teacher_supervised.py
python make_supervised_action_dataset.py
python imitate.py
```

Outputs:

```text
models/PPO_teacher_best.zip
bc_action_student.pt
```

### MSVIPER decision-tree policy

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/tree'
python ppo_teacher_supervised.py
python make_supervised_action_dataset.py
python imitate.py
```

Output:

```text
msviper_tree.pkl
```

The supplied tree configuration uses:

- maximum depth: `12`;
- minimum samples per leaf: `20`;
- random seed: `42`.

### Additional distillation baselines and loss ablations

The revised comparison includes:

- **PL-KD:** action-level distillation from a teacher trained on clean observations, without intermediate feature alignment.
- **CTS:** concurrent teacher--student training with feature-level alignment, adapted for UGV navigation.
- **JKN-fused:** student training with fused-latent distillation only.
- **JKN-modal:** student training with modality-specific feature distillation only.
- **JKN-DRL:** the proposed combined fused and modality-specific distillation.

All DRL-based methods are evaluated using three independently trained policies. When reproducing these additional methods, use the corresponding experiment files and checkpoints in the repository; their execution commands are not specified in this README.

### DWA baselines

```bash
cd '/home/ws/ugv_ws/src/ugv_main/Simulation experiments/test'
python eval_dwa.py
python eval_dwa_fast.py
```

- `eval_dwa.py`: 105 action candidates, higher accuracy and higher computation.
- `eval_dwa_fast.py`: 15 action candidates, lower computation.

---

## Evaluation protocol

All methods should be evaluated using the same configuration:

| Setting | Value |
|---|---:|
| Evaluation episodes | `100` randomized episodes per trained policy |
| Reference goal file | `eval_goals_100.npy` (where used) |
| Independent DRL training seeds | `12`, `42`, `123` |
| Policy mode | Deterministic |
| Maximum episode length | `1,000` steps |
| Corrupted sensing | Enabled |
| Goal radius | `0.50 m` |
| Safety distance | `0.30 m` |
| Tilt limit | `30°` |

The evaluator reports:

- **SR:** success rate;
- **TM:** mean tilt magnitude;
- **MF:** learned-model memory footprint;
- **IT:** mean policy inference time per control step.

For a fair comparison, use the same Gazebo world, start--goal conditions, evaluation seeds, termination rules, and hardware for every method. Report mean $\pm$ standard deviation across the three independently trained DRL policies. DWA does not require training; its variability is calculated across three evaluation runs.

For the additional corruption-severity experiment, evaluate the three trained JKN-DRL policies **without retraining** at 11 fixed scaling factors $\kappa=0.5,0.6,\ldots,1.5$. At each severity level, sample a new corruption profile at the beginning of every evaluation episode and scale its parameters by $\kappa$.

---

## Latent-representation analysis

This experiment compares the fused latent representations for:

- open traversable space;
- hills or uneven terrain.

### Generate metrics and figures from the included data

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
![Latent-representation analysis results](Latent_Analysis/separability_results_z/fig_lda.png)
![Latent-representation analysis results](Latent_Analysis/separability_results_z/fig_pca.png)
![Latent-representation analysis results](Latent_Analysis/separability_results_z/fig_sil.png)
![Latent-representation analysis results](Latent_Analysis/separability_results_z/fig_tse.png)

### Additional representation and robustness analyses

The revised study also evaluates whether fused latent features preserve information from privileged clean observations:

- **Paired teacher--student similarity:** linear CKA compares the privileged teacher (PPO-T*) with JKN-DRL and PPO-S. In open/hills conditions, CKA is **0.993/0.923** for JKN-DRL and **0.978/0.682** for PPO-S. Direct teacher--JKN-DRL feature alignment gives cosine similarity **0.998/0.986** and NRMSE **0.060/0.171**. Direct coordinate-wise comparisons are not reported for PPO-S because its features were not explicitly aligned.
- **Clean geometric linear probes:** identical linear regressors predict clean minimum LiDAR range and depth standard deviation from frozen 64-dimensional latent features. For these quantities, $R^2$ is **0.806/0.664** for JKN-DRL, **0.602/0.451** for PPO-S, and **0.812/0.798** for PPO-T*. The JKN-DRL probes reduce MAE relative to PPO-S by approximately **33%/29%**.
- **Distillation-loss ablations:** fused-only and modality-only student training are compared with the proposed combined distillation across three environments.
- **Corruption-severity robustness:** 11 nominal-profile scaling factors from $\kappa=0.5$ to $1.5$, evaluated on three trained policies without retraining.

The procedures and results are described here without assuming additional script filenames not verified from the repository listing.

### Collect new latent data

First launch the required Gazebo terrain, then inspect the collector options:

```bash
python collect_teacher_ref_strict.py --help
```

Example:

```bash
python collect_teacher_ref_strict.py \
  --name open \
  --drive jkn \
  --seconds 600
```

Repeat with the hills terrain and use the same model, duration, and corruption settings.

---

## Real-robot deployment

> **Safety:** Test first with the wheels lifted or the robot mechanically restrained. Keep an emergency stop available and begin with a low velocity limit.

The deployment code expects a Waveshare UGV Rover with Jetson Orin, ROS 2, depth camera, LiDAR, IMU, odometry, and GPS.

### 1. Prepare the deployment folder

From the repository root:

```bash
cp 'Simulation experiments/supervised/models/PPO_student_best.zip' \
   'real deployment/JKN.zip'

cp 'Simulation experiments/supervised/student_fusion.pt' \
   'real deployment/student_fusion.pt'

cp 'Simulation experiments/supervised/nets_student2.py' \
   'real deployment/nets_student2.py'
```

The folder should contain:

```text
Real_JKN_DRL.py
JKN.zip
student_fusion.pt
nets_student2.py
```

### 2. Verify the ROS 2 topics

The default script expects:

| Data | Topic |
|---|---|
| Velocity command | `/cmd_vel` |
| LiDAR | `/scan` |
| Depth image | `/oak/stereo/image_raw` |
| Odometry | `/odom` |
| GPS | `/fix` |
| IMU | `/imu/data` |

Check them before starting:

```bash
ros2 topic list
ros2 topic hz /scan
ros2 topic hz /oak/stereo/image_raw
ros2 topic hz /odom
ros2 topic hz /fix
ros2 topic hz /imu/data
```

Edit or remap the topic names when the robot configuration is different.

### 3. Check deployment constants

Inspect these values in `Real_JKN_DRL.py` before every experiment:

```text
GOAL
V_MAX
W_MAX
SAFE
GOAL_RADIUS
MAX_TILT
CONTROL_RATE
```

The current real-robot linear-speed limit is higher than the simulation limit. Reduce it for initial tests and increase it only after controlled validation.

### 4. Run the policy

```bash
cd '/home/ws/ugv_ws/src/ugv_main/real deployment'
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/install/setup.bash
python3 Real_JKN_DRL.py
```

The node should publish zero velocity after goal completion, unsafe proximity, excessive tilt, or shutdown. Do not use the learned policy as the only safety layer.

---

## Main configuration

### Environment and reward settings

| Parameter | Value |
|---|---:|
| Control period | `0.10 s` |
| Depth tensor | `(1, 120, 160)` |
| LiDAR beams | `180` |
| Wheel radius | `0.04 m` |
| Wheel separation | `0.22 m` |
| Progress coefficient `αp` | `1.50` |
| Inclination coefficient `αi` | `0.10` |
| Heading coefficient `αh` | `0.10` |
| Clearance coefficient `αc` | `0.10` |
| Escape coefficient `αe` | `0.10` |
| Goal radius | `0.50 m` |
| Safety distance | `0.30 m` |
| Tilt limit | `30°` |
| Goal reward | `+100` |
| Collision penalty | `-10` |
| Tilt penalty | `-10` |
| Maximum episode length | `1,000 steps` |

### PPO and distillation settings

| Parameter | Value |
|---|---:|
| Random seed | `42` |
| PPO rollout length | `2,048` |
| PPO minibatch size | `64` |
| PPO optimization epochs | `10` |
| Discount factor `γ` | `0.99` |
| GAE parameter `λ` | `0.95` |
| PPO clipping parameter | `0.20` |
| Teacher steps | `200,000` |
| Distillation samples | `200,000` |
| Distillation epochs | `200` |
| Distillation batch size | `512` |
| Distillation learning rate | `3e-4` |
| Distillation weight decay | `1e-4` |
| Head fine-tuning steps | `100,000` |
| Head fine-tuning learning rate | `1e-4` |
| Corruption scaling factor $\kappa$ (training) | Uniformly sampled from `[0.5, 1.5]` per episode |

### Sensor-corruption ranges

The revised corruption model uses **nominal settings informed by measurements from the physical rover**, rather than the former manually designed ranges. A multimodal corruption profile is sampled at the beginning of each episode and held fixed during that episode. During training, its parameters are scaled by $\kappa$ sampled from `[0.5, 1.5]`. Noise SDs below are normalized to policy inputs unless stated otherwise; corrupted inputs are clipped to `[-1, 1]`.

| Modality | Nominal corruption parameter | Range or value |
|---|---|---|
| Depth | Gaussian noise SD | `0.00320` |
| Depth | Outlier probability | `[0.00067, 0.42393]` |
| Depth | Connected dropout regions | `3–12` regions/frame |
| Depth | Connected dropout region density | `[0.00010, 0.04229]` |
| LiDAR | Gaussian noise SD | `0.00102` |
| LiDAR | Outlier probability | `[0.07898, 0.64611]` |
| LiDAR | Beam dropout probability | `[0.00200, 0.02238]` |
| IMU | Roll Gaussian noise SD | `0.00321` |
| IMU | Pitch Gaussian noise SD | `0.00285` |
| IMU | Yaw Gaussian noise SD | `0.00425` |
| Odometry | Linear velocity noise SD | `0.06753` |
| Odometry | Angular velocity noise SD | `0.34494` |
| GPS | Position noise SD (externally calibrated) | `0.20 m` per axis |

These values describe the nominal corruption model, not a guarantee that every deployment condition is covered.

---

## Reference results

The revised manuscript reports mean $\pm$ standard deviation over **three independently trained policies** for DRL methods in three unseen simulation environments. These values supersede earlier results in this README; previously generated local files such as `Simulation experiments/test/results.txt` may still contain older runs.

| Environment | Second-best baseline SR | JKN-DRL SR | JKN-DRL TM | JKN-DRL MF | JKN-DRL IT |
|---|---:|---:|---:|---:|---:|
| (a) `Env1_mid` | RLKN: 65.67% | **74.00 ± 6.08%** | 2.05 ± 0.17° | 0.137 MiB | 1.02 ± 0.02 ms |
| (b) `Env2_thin` | RLKN: 43.33% | **53.00 ± 9.85%** | 0.21 ± 0.08° | 0.137 MiB | 0.97 ± 0.00 ms |
| (c) `env_uneven` | MSVIPER: 58.33% | **64.33 ± 4.16%** | 5.06 ± 0.88° | 0.137 MiB | 1.05 ± 0.00 ms |

JKN-DRL improves SR over the second-best baseline by **8.33**, **9.67**, and **6.00** percentage points across environments (a)–(c), respectively.

### Real-robot comparison

The revised physical evaluation comprises **40 trials**: 20 daytime and 20 synthetic-illumination nighttime trials. Overall SR is rounded to a whole percentage point.

| Policy | SR | TM | MF | IT | Control-loop latency | Energy per step |
|---|---:|---:|---:|---:|---:|---:|
| PPO-S | 68% | 11.262° | 0.137 MiB | 13.655 ms | 20.835 ms | 0.507 J |
| PL-KD | 73% | 11.462° | 0.353 MiB | 23.918 ms | 33.380 ms | 0.623 J |
| CTS | 75% | 12.876° | 0.234 MiB | 22.894 ms | 30.330 ms | 0.618 J |
| **JKN-DRL** | **88%** | **11.175°** | **0.137 MiB** | **13.646 ms** | **20.437 ms** | **0.506 J** |

JKN-DRL improves real-robot SR over PPO-S, PL-KD, and CTS by **20**, **15**, and **13** percentage points, respectively. The real-platform IT values reflect the Jetson Orin and are not directly comparable with simulation IT measured on a different computer.

Exact timing can vary with hardware, operating-system load, PyTorch build, and measurement boundaries. These physical results cover the tested daytime and synthetic-illumination nighttime conditions; other conditions such as fog or reflective terrain were not established.

---

## Troubleshooting

### Gazebo launches but the Python environment waits forever

Confirm that all expected topics are publishing and that every terminal uses the same `ROS_DOMAIN_ID` and `GAZEBO_MASTER_URI`.

```bash
ros2 topic hz /scan
ros2 topic hz /camera/depth/image_raw
ros2 topic hz /odom_fused
ros2 topic hz /imu
```

### `ModuleNotFoundError: rclpy`

Source ROS 2 before activating the virtual environment:

```bash
source /opt/ros/humble/setup.bash
source /home/ws/ugv_ws/src/ugv_main/.venv/bin/activate
```

The virtual environment must be created with `--system-site-packages`.

### A model file cannot be found

Open `Simulation experiments/test/eval.py` and verify the paths at the top of the file. Run the script from the `test` folder so that relative paths resolve correctly.

### Goal generation uses the wrong terrain

Update the collision-mesh path in the corresponding `env_teacher.py` file whenever the Gazebo terrain changes.

### Student training cannot find the dataset

Confirm that Stage 2 completed and that `_sup_latent/` contains all expected chunks before running `train_student_supervised.py`.

### Real depth data look incorrect

Check the depth encoding and units. Gazebo commonly publishes depth in meters, while a real OAK camera may publish `16UC1` values in millimeters.

---

## License

Add the selected repository license in a top-level `LICENSE` file and retain any required attribution for third-party robot models, meshes, and ROS assets.

# FINDER-inspired UGV baseline — seeds 12, 42, 123

Run within the **same existing ROS 2 / Gazebo setup** as JKN:

```bash
python ZMAIN_FINDER.py
```

Three outputs: `models/seed_{12,42,123}/PPO_student_best.zip`, `PPO_student.zip`. Deployment uses only `depth`, `lidar`, `prop`, exactly matching JKN's real observation dictionary. Copy `PPO_student_best.zip` to the `real.py` working directory (or update the `MODEL` path). The saved SB3 policy no longer needs a separate `.pt` encoder checkpoint during loading.

## Controlled changes from JKN

- Teacher: the **same JKN teacher encoder branches**, with a fourth teacher-only branch `[normalized minimum front-obstacle range, depth-pixel standard deviation]` and a four-input fusion. `PrivilegedExtractor` otherwise reuses JKN's original `MultiModalExtractor`.
- Student: JKN's **identical compact** `StudentFusion` (depth/LiDAR/proprioception). Its inputs remain **clean** throughout the student dataset collection and PPO training.
- Transfer: **only fused-latent MSE** (`train_student_supervised.py` is unchanged). No modality-specific latent losses or teacher-action imitation.
- Two-stage training with JKN's same nominal training budgets: teacher PPO 200k; clean teacher rollout dataset 200k; student 200 epochs; transferred PPO heads and **additional 100k PPO head-only adaptation on clean observations**, retained for budget comparability with JKN. Test-time/checkpoint evaluations use the same corruption mechanism as JKN, but not the training data.
- Unchanged: environment dynamics, reward, observation normalization, and goal generation.

This is a **FINDER-inspired, task-compatible adaptation**, not an exact reproduction: the actual FINDER student encodes **motion history without direct flow sensing**, while this UGV baseline intentionally retains depth/LiDAR/proprioception. The extra post-distillation PPO head adaptation is controlled for JKN comparison, **not a component of the original FINDER MHD algorithm**.

## Files changed/added

Added: `env_privileged.py`, `nets_privileged.py`, `ZMAIN_FINDER.py`.

Modified: `ppo_teacher_supervised.py`, `make_supervised_latent_dataset.py`, `swap_supervised_student_heads.py`, `ppo_finetune_swapped_student.py`, `nets_student2.py` (portable loading without external `.pt` checkpoint), and `real.py` (MODEL path only).

Unchanged: `env_core.py`, `env_teacher.py`, `env_utils.py`, `nets_teacher.py`, `train_student_supervised.py`.

**Methodological caveat:** The two teacher-only quantities are **derived from the same sensors the student already sees**, not actual new ground-truth simulator variables. Present this as privileged *computed summaries* rather than inaccessible physical measurements.

**Validation:** Python syntax, isolated network-shape tests and portable student network reload were verified; end-to-end Gazebo training/quantitative outcomes **have not** been run in this environment.

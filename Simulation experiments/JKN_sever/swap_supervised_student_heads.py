#!/usr/bin/env python3
import os
import argparse
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from env_teacher import RosNavEnv
from nets_student2 import StudentExtractor

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
SEED = parser.parse_args().seed
TEACHER = f"./models/seed_{SEED}/PPO_teacher_best.zip"
STUDENT = os.path.abspath(f"./models/seed_{SEED}/student_fusion.pt")
OUT = f"./models/seed_{SEED}/PPO_teacher_heads_supervised_student.zip"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURES_DIM = 64

POLICY_KWARGS = dict(
    features_extractor_class=StudentExtractor,
    features_extractor_kwargs=dict(student_ckpt=STUDENT, features_dim=FEATURES_DIM),
)


def main():
    os.makedirs("./models", exist_ok=True)

    env = Monitor(RosNavEnv(use_corruption=True))

    # Load the trained teacher PPO: actor/critic heads are kept.
    model = PPO.load(TEACHER, env=env, device=DEVICE, print_system_info=False)

    # Replace only the feature extractor with the supervised student fusion.
    ext = StudentExtractor(
        env.observation_space,
        student_ckpt=STUDENT,
        features_dim=FEATURES_DIM,
    ).to(model.device)

    model.policy.features_extractor = ext
    model.policy.pi_features_extractor = ext
    model.policy.vf_features_extractor = ext
    model.policy.features_dim = FEATURES_DIM

    # Critical: make the saved zip reload as a student policy, not as the old teacher extractor.
    model.policy_kwargs = POLICY_KWARGS

    # Avoid saving a stale optimizer that still contains old teacher-extractor params.
    model.policy.optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-4, eps=1e-5)

    model.save(OUT)
    env.close()

    print("[done swapped]", OUT)
    print("[meaning] teacher PPO heads + supervised student extractor")


if __name__ == "__main__":
    main()

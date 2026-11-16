#!/usr/bin/env python3
"""FINDER: replace privileged PPO teacher extractor with distilled student (JKN-style)."""
import os
import argparse
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from env_teacher import RosNavEnv
from nets_privileged import PrivilegedExtractor  # required to load the saved teacher
from nets_teacher import MultiModalExtractor

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
SEED = parser.parse_args().seed
BASE_DIR = f"./models/seed_{SEED}"
MODEL_DIR = f"{BASE_DIR}/teacher_arch"
TEACHER = f"{BASE_DIR}/PPO_teacher_best.zip"
STUDENT = os.path.abspath(f"{MODEL_DIR}/student_fusion.pt")
OUT = f"{MODEL_DIR}/PPO_teacher_heads_supervised_student.zip"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURES_DIM = 64


def main():
    # FINDER teacher has an extra 'priv' input: do NOT load it with the 3-input student env.
    model = PPO.load(TEACHER, device=DEVICE, print_system_info=False)
    env = Monitor(RosNavEnv(use_corruption=False))
    try:
        # Same replacement as JKN: retain the original, trained PPO policy heads.
        ext = MultiModalExtractor(env.observation_space,
                                  features_dim=FEATURES_DIM).to(model.device)
        ext.load_state_dict(torch.load(STUDENT, map_location="cpu")["state_dict"], strict=True)
        ext.eval()
        model.policy.features_extractor = ext
        model.policy.pi_features_extractor = ext
        model.policy.vf_features_extractor = ext
        model.policy.features_dim = FEATURES_DIM

        # Teacher's saved observation space includes 'priv'; student has 3 inputs.
        model.observation_space = env.observation_space
        model.policy.observation_space = env.observation_space
        model.set_env(env)

        # Reload as a self-contained student ZIP: student parameters are in policy.state_dict.
        kwargs = dict(model.policy_kwargs)
        kwargs.update(features_extractor_class=MultiModalExtractor,
                      features_extractor_kwargs=dict(features_dim=FEATURES_DIM))
        model.policy_kwargs = kwargs
        model.policy.optimizer = torch.optim.Adam(model.policy.parameters(),
                                                   lr=1e-4, eps=1e-5)
        model.save(OUT)
        print("[done swapped: original teacher heads + supervised student]", OUT)
    finally:
        env.close()


if __name__ == "__main__":
    main()

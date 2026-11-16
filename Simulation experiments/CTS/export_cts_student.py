#!/usr/bin/env python3
"""Export CTS's student branch + shared PPO heads as a 3-input deployable SB3 model."""
import os, argparse, torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from env_teacher import RosNavEnv
from nets_teacher import MultiModalExtractor
from nets_cts import CTSExtractor  # required to load CTS training checkpoint

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, default=42)
a = p.parse_args()
MODEL_DIR = f'./models/seed_{a.seed}'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def export(checkpoint, output):
    src = PPO.load(checkpoint, device=DEVICE, print_system_info=False)
    env = Monitor(RosNavEnv(use_corruption=False))
    dst = PPO('MultiInputPolicy', env,
              policy_kwargs=dict(features_extractor_class=MultiModalExtractor,
                                 features_extractor_kwargs=dict(features_dim=64)),
              device=DEVICE, seed=a.seed)
    dst.policy.features_extractor.load_state_dict(
        src.policy.features_extractor.student.state_dict(), strict=True)
    for attr in ('mlp_extractor', 'action_net', 'value_net'):
        getattr(dst.policy, attr).load_state_dict(getattr(src.policy, attr).state_dict(), strict=True)
    if hasattr(src.policy, 'log_std'):
        dst.policy.log_std.data.copy_(src.policy.log_std.data)
    dst.save(output)
    env.close()
    print('[exported 3-input student]', output)


if __name__ == '__main__':
    export(f'{MODEL_DIR}/CTS_best_training.zip', f'{MODEL_DIR}/PPO_student_best.zip')
    export(f'{MODEL_DIR}/CTS_final_training.zip', f'{MODEL_DIR}/PPO_student.zip')

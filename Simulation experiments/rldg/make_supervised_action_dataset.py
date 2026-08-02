#!/usr/bin/env python3
import os, numpy as np, torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv

TEACHER = "./models/PPO_teacher_best.zip"
OUT = "./_sup_action"
N_SAMPLES = 200_000
CHUNK = 5_000
SEED = 42
DETERMINISTIC_TEACHER = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    os.environ["ROS_DOMAIN_ID"] = "21"
    os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11346"
    os.makedirs(OUT, exist_ok=True)

    env = RosNavEnv(use_corruption=True)  # corrupted obs are saved and used by teacher
    env.action_space.seed(SEED)
    model = PPO.load(TEACHER, env=env, device=DEVICE, print_system_info=False)

    ds = env.observation_space["depth"].shape
    ls = env.observation_space["lidar"].shape
    ps = env.observation_space["prop"].shape
    act_dim = env.action_space.shape[0]

    obs, _ = env.reset(seed=SEED)
    written = ci = 0

    while written < N_SAMPLES:
        n = min(CHUNK, N_SAMPLES - written)
        D = np.empty((n, *ds), np.float32)
        L = np.empty((n, *ls), np.float32)
        P = np.empty((n, *ps), np.float32)
        A = np.empty((n, act_dim), np.float32)

        for i in range(n):
            act, _ = model.predict(obs, deterministic=DETERMINISTIC_TEACHER)
            D[i] = obs["depth"]
            L[i] = obs["lidar"]
            P[i] = obs["prop"]
            A[i] = np.asarray(act, dtype=np.float32)

            obs, _, done, trunc, _ = env.step(act)
            if done or trunc:
                obs, _ = env.reset()

        np.save(f"{OUT}/d_{ci:05d}.npy", D)
        np.save(f"{OUT}/l_{ci:05d}.npy", L)
        np.save(f"{OUT}/p_{ci:05d}.npy", P)
        np.save(f"{OUT}/a_{ci:05d}.npy", A)
        written += n; ci += 1
        print(f"[dataset] {written}/{N_SAMPLES}")

    env.close()
    print("[done]", OUT)


if __name__ == "__main__":
    main()

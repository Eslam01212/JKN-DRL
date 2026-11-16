#!/usr/bin/env python3
import os, argparse, numpy as np, torch
from pathlib import Path
from stable_baselines3 import PPO
from env_teacher import RosNavEnv

ROOT = Path(__file__).resolve().parent
N_SAMPLES = 200_000
CHUNK = 5_000
DETERMINISTIC_TEACHER = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    seed = parser.parse_args().seed
    teacher = ROOT.parent / "teacher_only_corrupt" / "PPO_teacher_corruption" / f"seed_{seed}" / "PPO_teacher_best.zip"
    out = ROOT / "_sup_action" / f"seed_{seed}"
    if not teacher.is_file():
        raise FileNotFoundError(f"Train the corrupted teacher first: {teacher}")
    os.environ["ROS_DOMAIN_ID"] = "21"
    os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11346"
    os.makedirs(out, exist_ok=True)

    env = RosNavEnv(use_corruption=True)  # corrupted obs are saved and used by teacher
    env.action_space.seed(seed)
    model = PPO.load(str(teacher), env=env, device=DEVICE, print_system_info=False)

    ds = env.observation_space["depth"].shape
    ls = env.observation_space["lidar"].shape
    ps = env.observation_space["prop"].shape
    act_dim = env.action_space.shape[0]

    obs, _ = env.reset(seed=seed)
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

        np.save(f"{out}/d_{ci:05d}.npy", D)
        np.save(f"{out}/l_{ci:05d}.npy", L)
        np.save(f"{out}/p_{ci:05d}.npy", P)
        np.save(f"{out}/a_{ci:05d}.npy", A)
        written += n; ci += 1
        print(f"[dataset] {written}/{N_SAMPLES}")

    env.close()
    print("[done]", out)


if __name__ == "__main__":
    main()

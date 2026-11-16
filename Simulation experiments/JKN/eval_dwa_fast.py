#!/usr/bin/env python3
import os, time, random, gc
import numpy as np
import torch
from env_teacher import RosNavEnv

SEED = 42
N_GOALS = 100
MAX_STEPS = 1000
GOALS_FILE = "eval_goals_100.npy"


def seed_all(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_or_make_goals(env):
    if os.path.exists(GOALS_FILE):
        g = np.load(GOALS_FILE).astype(np.float32)
        if len(g) == N_GOALS:
            return g
    rng = np.random.default_rng(SEED)
    ids = rng.choice(len(env.safe_goals), size=N_GOALS, replace=len(env.safe_goals) < N_GOALS)
    g = env.safe_goals[ids].astype(np.float32)
    np.save(GOALS_FILE, g)
    return g


def mean_fast(x):
    x = np.asarray(x, np.float32).ravel()
    return float(x[::8].mean()) if x.size else 1.0   # cheap: -1 close, +1 far


def dwa_fast(obs):
    # Same corrupted obs modalities as JKN: depth + lidar + prop, but cheaper scoring.
    depth = obs["depth"][0]
    lidar = obs["lidar"]
    prop  = obs["prop"]

    psi = float(prop[1]) * np.pi

    # Cheap sectors. Env front is lidar ends: scan[:45] + scan[-45:].
    front_l = mean_fast(np.r_[lidar[:45], lidar[-45:]])
    left_l  = mean_fast(lidar[:90])
    right_l = mean_fast(lidar[-90:])

    H, W = depth.shape
    front_d = mean_fast(depth[::8, W//3:2*W//3])
    left_d  = mean_fast(depth[::8, :W//2])
    right_d = mean_fast(depth[::8, W//2:])

    front = 0.5 * (front_l + front_d)
    left  = 0.5 * (left_l  + left_d)
    right = 0.5 * (right_l + right_d)
    away = 1.0 if left > right else -1.0

    best_s, best_a = -1e9, np.array([0.0, np.clip(psi / 1.2, -1, 1)], np.float32)

    # FAST DWA: only 15 candidates instead of 105. Lower IT, weaker accuracy.
    for v in (-0.2, 0.4, 1.0):
        for w in (-1.0, -0.5, 0.0, 0.5, 1.0):
            psi2 = psi - 0.18 * w
            score = -3.0 * abs(psi2) + 1.0 * v * max(0.0, np.cos(psi2)) + 0.5 * front
            if front < -0.15:
                score += 2.0 * away * w - (4.0 if v > 0.0 else 0.0)
            if score > best_s:
                best_s, best_a = score, np.array([v, w], np.float32)

    return np.clip(best_a, -1.0, 1.0)


def main():
    seed_all(SEED)
    os.environ.setdefault("ROS_DOMAIN_ID", "21")
    os.environ.setdefault("GAZEBO_MASTER_URI", "http://127.0.0.1:11346")

    env = RosNavEnv(use_corruption=True)
    goals = load_or_make_goals(env)
    wins, tilts, times = 0, [], []

    print(f"Fair FAST-DWA test: {len(goals)} fixed goals, use_corruption=True, seed={SEED}")
    print("model,SR(%),TM(deg),ParamMU(MB),IT(ms/step)")

    try:
        for i, goal in enumerate(goals):
            obs, _ = env.reset(seed=SEED + i, options={"goal": goal})
            ok, done, steps = False, False, 0
            while not done and steps < MAX_STEPS:
                t0 = time.perf_counter()
                action = dwa_fast(obs)
                times.append(time.perf_counter() - t0)

                obs, _, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                ok = ok or bool(info.get("is_success", False))
                tilts.append((info.get("roll", 0.0)**2 + info.get("pitch", 0.0)**2)**0.5)
                steps += 1
            wins += int(ok)

        sr = 100.0 * wins / len(goals)
        tm = np.degrees(float(np.mean(tilts))) if tilts else 0.0
        it = 1000.0 * float(np.mean(times)) if times else 0.0
        print(f"DWA_fast,{sr:.2f},{tm:.3f},0.000,{it:.3f}")
    finally:
        env.close()
        try:
            import rclpy
            if rclpy.ok(): rclpy.shutdown()
        except Exception:
            pass
        gc.collect()


if __name__ == "__main__":
    main()

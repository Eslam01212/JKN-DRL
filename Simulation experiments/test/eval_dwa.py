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


def clear(x):
    x = np.asarray(x, np.float32).ravel()
    return float(np.percentile(x, 10)) if x.size else 1.0   # -1 close, +1 far


def dwa(obs):
    # Uses the SAME corrupted obs as JKN: depth + lidar + prop.
    depth = obs["depth"][0]       # -1 near, +1 far
    lidar = obs["lidar"]          # front 180 deg: [front/right..., left/front...]
    prop  = obs["prop"]           # [dist, heading/pi, roll, pitch, v, w]

    psi = float(prop[1]) * np.pi   # corrupted heading error to goal [rad]

    # front in env_core is scan[:45] + scan[-45:], so use lidar ends, not middle.
    front_l = clear(np.r_[lidar[:45], lidar[-45:]])
    left_l  = clear(lidar[:90])
    right_l = clear(lidar[-90:])

    H, W = depth.shape
    front_d = clear(depth[:, W//3:2*W//3])
    left_d  = clear(depth[:, :W//2])
    right_d = clear(depth[:, W//2:])

    front = 0.5 * (front_l + front_d)
    left  = 0.5 * (left_l  + left_d)
    right = 0.5 * (right_l + right_d)
    away = 1.0 if left > right else -1.0

    best_s, best_a = -1e9, np.array([-1.0, np.clip(psi / 1.2, -1, 1)], np.float32)

    # Tiny DWA: sample normalized actions. Env maps v=-1..1 to 0..v_max, w=-1..1 to +/-w_max.
    for v in np.linspace(-1.0, 1.0, 7):
        for w in np.linspace(-1.0, 1.0, 15):
            psi2 = psi - 0.18 * w
            score  = -4.0 * abs(psi2)                 # go to goal
            score +=  1.5 * v * max(0.0, np.cos(psi2)) # move only when roughly aligned
            score +=  1.0 * front                      # prefer clear front

            if front < -0.15:                          # obstacle close: turn to clearer side
                score += 3.0 * away * w
                if v > -0.2:
                    score -= 6.0

            if abs(psi) > 1.2 and v > 0.0:             # large heading error: rotate first
                score -= 2.0 * v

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

    print(f"Fair DWA test: {len(goals)} fixed goals, use_corruption=True, seed={SEED}")
    print("model,SR(%),TM(deg),ParamMU(MB),IT(ms/step)")

    try:
        for i, goal in enumerate(goals):
            obs, _ = env.reset(seed=SEED + i, options={"goal": goal})
            ok, done, steps = False, False, 0
            while not done and steps < MAX_STEPS:
                t0 = time.perf_counter()
                action = dwa(obs)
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
        print(f"DWA,{sr:.2f},{tm:.3f},0.000,{it:.3f}")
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

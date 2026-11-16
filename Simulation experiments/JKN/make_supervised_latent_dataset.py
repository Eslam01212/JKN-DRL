#!/usr/bin/env python3
import os, argparse, numpy as np, torch
from stable_baselines3 import PPO
from env_teacher import RosNavEnv
from nets_teacher import MultiModalExtractor
from env_utils import sample_depth_aug, augment_depth_norm, augment_lidar_norm, augment_prop_norm

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
SEED = parser.parse_args().seed
TEACHER = f"./models/seed_{SEED}/PPO_teacher_best.zip"
FEATURE = f"./models/seed_{SEED}/feature_extractor.pt"
OUT = f"./_sup_latent/seed_{SEED}"
N_SAMPLES = 200_000
CHUNK = 5_000
DETERMINISTIC_TEACHER = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_feature_extractor(obs_space):
    ckpt = torch.load(FEATURE, map_location=DEVICE)
    ext = MultiModalExtractor(obs_space, features_dim=int(ckpt.get("features_dim", 64))).to(DEVICE)
    ext.load_state_dict(ckpt["state_dict"], strict=True)
    return ext.eval()


def T(obs):
    return {k: torch.as_tensor(v, dtype=torch.float32, device=DEVICE).unsqueeze(0) for k, v in obs.items()}


def corrupt(obs, aug, rng):
    return (
        augment_depth_norm(obs["depth"].astype(np.float32), aug, rng).astype(np.float32),
        augment_lidar_norm(obs["lidar"].astype(np.float32), aug, rng).astype(np.float32),
        augment_prop_norm(obs["prop"].astype(np.float32), aug, rng).astype(np.float32),
    )


def main():
    os.environ["ROS_DOMAIN_ID"] = "21"
    os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11346"
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.RandomState(SEED)

    env = RosNavEnv(use_corruption=False)
    model = PPO.load(TEACHER, env=env, device=DEVICE, print_system_info=False)
    ext = load_feature_extractor(env.observation_space)

    obs, _ = env.reset(seed=SEED)
    aug = sample_depth_aug(rng)
    ds, ls, ps = env.observation_space["depth"].shape, env.observation_space["lidar"].shape, env.observation_space["prop"].shape
    zdim = int(ext.features_dim)
    fdim = int(ext.feat_dim)

    written = ci = 0
    with torch.no_grad():
        while written < N_SAMPLES:
            n = min(CHUNK, N_SAMPLES - written)
            A = dict(
                d=np.empty((n, *ds), np.float32),
                l=np.empty((n, *ls), np.float32),
                p=np.empty((n, *ps), np.float32),
                z=np.empty((n, zdim), np.float32),
                fd=np.empty((n, fdim), np.float32),
                fl=np.empty((n, fdim), np.float32),
                fp=np.empty((n, fdim), np.float32),
            )
            i = 0
            while i < n:
                for key, value in zip(("z", "fd", "fl", "fp"), ext.forward_all(T(obs))):
                    A[key][i] = value.squeeze(0).cpu().numpy()
                A["d"][i], A["l"][i], A["p"][i] = corrupt(obs, aug, rng)

                act, _ = model.predict(obs, deterministic=DETERMINISTIC_TEACHER)
                obs, _, done, trunc, _ = env.step(act)
                if done or trunc:
                    obs, _ = env.reset()
                    aug = sample_depth_aug(rng)
                i += 1

            for k, v in A.items():
                np.save(f"{OUT}/{k}_{ci:05d}.npy", v)
            written += n; ci += 1
            print(f"[dataset] {written}/{N_SAMPLES}")

    env.close()
    print("[done]", OUT)


if __name__ == "__main__":
    main()

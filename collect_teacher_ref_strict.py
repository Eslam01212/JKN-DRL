#!/usr/bin/env python3
import os, time, argparse, random
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file

from env_teacher import RosNavEnv
from nets_student2 import StudentExtractor
import nets_student2, nets_teacher
from env_utils import sample_depth_aug, augment_depth_norm, augment_lidar_norm, augment_prop_norm

# -------- edit paths only --------
TEACHER_MODEL = "../supervised/models/PPO_teacher_best.zip"
PPO_MODEL     = "../student_only/PPO_student_only/PPO_student_best.zip"
JKN_MODEL     = "../supervised/models/PPO_student_best.zip"
STUDENT_CKPT  = "../supervised/student_fusion.pt"
# -------------------------------

SEED = 42
SECONDS = 600.0
OUT_DIR = "teacher_ref_data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def zero_obs(space):
    if isinstance(space, gym.spaces.Dict):
        return {k: zero_obs(v) for k, v in space.spaces.items()}
    return np.zeros(space.shape, dtype=space.dtype)


class SpaceOnlyEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self, observation_space, action_space):
        self.observation_space = observation_space
        self.action_space = action_space
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return zero_obs(self.observation_space), {}
    def step(self, action):
        return zero_obs(self.observation_space), 0.0, True, False, {}


def policy_kwargs(name):
    if name == "teacher":
        return dict(features_extractor_class=nets_teacher.MultiModalExtractor,
                    features_extractor_kwargs=dict(features_dim=64))
    if name == "student":
        return dict(features_extractor_class=nets_student2.MultiModalExtractor,
                    features_extractor_kwargs={})
    if name == "jkn":
        return dict(features_extractor_class=StudentExtractor,
                    features_extractor_kwargs=dict(student_ckpt=STUDENT_CKPT, features_dim=64))
    raise ValueError(name)


def load_policy_only(name, path, env):
    pk = policy_kwargs(name)
    _, params, _ = load_from_zip_file(
        path,
        device=DEVICE,
        custom_objects=dict(policy_kwargs=pk),
        print_system_info=False,
    )
    model = PPO(
        "MultiInputPolicy",
        SpaceOnlyEnv(env.observation_space, env.action_space),
        policy_kwargs=pk,
        device=DEVICE,
        seed=SEED,
        verbose=0,
    )
    model.policy.load_state_dict(params["policy"], strict=True)
    model.policy.set_training_mode(False)
    return model


def obs_to_torch(obs):
    return {k: torch.as_tensor(v[None], dtype=torch.float32, device=DEVICE) for k, v in obs.items()}


def copy_obs(obs):
    return {k: np.asarray(v, dtype=np.float32).copy() for k, v in obs.items()}


def corrupt_from_clean(obs_clean, params, rng):
    """Strict paired input: make corrupted obs from the exact clean obs used by teacher."""
    out = copy_obs(obs_clean)
    out["depth"] = augment_depth_norm(out["depth"], params, rng).astype(np.float32)
    out["lidar"] = augment_lidar_norm(out["lidar"], params, rng).astype(np.float32)
    out["prop"]  = augment_prop_norm(out["prop"], params, rng).astype(np.float32)
    return out


@torch.no_grad()
def features(name, model, obs):
    """Return fused z64 and branch features fd/fl/fp."""
    o = obs_to_torch(obs)
    ext = model.policy.features_extractor

    if name == "teacher":
        z, fd, fl, fp = ext.forward_all(o)
        return [x.squeeze(0).cpu().numpy().astype(np.float32) for x in (z, fd, fl, fp)]

    # PPO student and JKN StudentExtractor both contain ext.student = StudentFusion.
    depth = o["depth"]
    if depth.size(1) > 1:
        depth = depth[:, :1, :, :]
    z, fd, fl, fp, *_ = ext.student(depth, o["lidar"], o["prop"])
    return [x.squeeze(0).cpu().numpy().astype(np.float32) for x in (z, fd, fl, fp)]


def obs_stats(obs):
    d, l, p = obs["depth"], obs["lidar"], obs["prop"]
    # prop is [dist, psi, roll/pi, pitch/pi, v, w]
    return np.array([d.mean(), d.std(), l.mean(), l.min(), p[1], p[2], p[3]], dtype=np.float32)


def mean_abs(a, b, key):
    return float(np.mean(np.abs(a[key].astype(np.float32) - b[key].astype(np.float32))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="dataset name: open or hills")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--drive", default="teacher", choices=["teacher", "student", "jkn"],
                    help="policy that moves the robot; teacher is default reference trajectory")
    args = ap.parse_args()

    seed_all(SEED)
    os.environ.setdefault("ROS_DOMAIN_ID", "21")
    os.environ.setdefault("GAZEBO_MASTER_URI", "http://127.0.0.1:11346")
    os.makedirs(OUT_DIR, exist_ok=True)

    # IMPORTANT: env itself is clean. Corruption is applied manually from the exact clean obs.
    env = RosNavEnv(use_corruption=False)
    models = {
        "teacher": load_policy_only("teacher", TEACHER_MODEL, env),
        "student": load_policy_only("student", PPO_MODEL, env),
        "jkn":     load_policy_only("jkn", JKN_MODEL, env),
    }

    arrays = {}
    for m in ["teacher", "student", "jkn"]:
        for f in ["z", "fd", "fl", "fp"]:
            arrays[f"{m}_{f}"] = []
    clean_stats, corrupt_stats, diffs = [], [], []

    rng = np.random.RandomState(SEED)
    obs_clean, _ = env.reset(seed=SEED)
    corrupt_params = sample_depth_aug(rng)   # one corruption setting per episode
    t0, steps, episodes = time.time(), 0, 1

    try:
        while time.time() - t0 < args.seconds:
            obs_clean = copy_obs(obs_clean)
            obs_corrupt = corrupt_from_clean(obs_clean, corrupt_params, rng)

            z, fd, fl, fp = features("teacher", models["teacher"], obs_clean)
            arrays["teacher_z"].append(z); arrays["teacher_fd"].append(fd); arrays["teacher_fl"].append(fl); arrays["teacher_fp"].append(fp)

            z, fd, fl, fp = features("student", models["student"], obs_corrupt)
            arrays["student_z"].append(z); arrays["student_fd"].append(fd); arrays["student_fl"].append(fl); arrays["student_fp"].append(fp)

            z, fd, fl, fp = features("jkn", models["jkn"], obs_corrupt)
            arrays["jkn_z"].append(z); arrays["jkn_fd"].append(fd); arrays["jkn_fl"].append(fl); arrays["jkn_fp"].append(fp)

            clean_stats.append(obs_stats(obs_clean))
            corrupt_stats.append(obs_stats(obs_corrupt))
            diffs.append([mean_abs(obs_clean, obs_corrupt, "depth"),
                          mean_abs(obs_clean, obs_corrupt, "lidar"),
                          mean_abs(obs_clean, obs_corrupt, "prop")])

            drive_obs = obs_clean if args.drive == "teacher" else obs_corrupt
            action, _ = models[args.drive].predict(drive_obs, deterministic=True)
            obs_clean, _, done, trunc, _ = env.step(action)
            steps += 1

            if done or trunc:
                episodes += 1
                obs_clean, _ = env.reset(seed=SEED + steps)
                corrupt_params = sample_depth_aug(rng)

    finally:
        env.close()
        try:
            import rclpy
            if rclpy.ok(): rclpy.shutdown()
        except Exception:
            pass

    out = os.path.join(OUT_DIR, f"ref_{args.name}.npz")
    save = {k: np.asarray(v, np.float32) for k, v in arrays.items()}
    save.update(dict(
        clean_stats=np.asarray(clean_stats, np.float32),
        corrupt_stats=np.asarray(corrupt_stats, np.float32),
        clean_corrupt_absdiff=np.asarray(diffs, np.float32),
        stat_names=np.array(["depth_mean", "depth_std", "lidar_mean", "lidar_min", "psi", "roll/pi", "pitch/pi"]),
        name=args.name, drive=args.drive, seconds=float(args.seconds), episodes=int(episodes),
        note="teacher uses clean obs; student/jkn use manual corruption made from the exact same clean obs",
    ))
    np.savez_compressed(out, **save)

    print("saved", out)
    print("steps", steps, "episodes", episodes, "drive", args.drive)
    print("teacher_z/student_z/jkn_z shapes:", save["teacher_z"].shape, save["student_z"].shape, save["jkn_z"].shape)
    print("mean |clean-corrupt| depth,lidar,prop =", np.asarray(diffs, np.float32).mean(0))
    print("mean clean stats  [depth_mean,depth_std,lidar_mean,lidar_min,psi,roll/pi,pitch/pi] =", np.asarray(clean_stats, np.float32).mean(0))
    print("mean corrupt stats[depth_mean,depth_std,lidar_mean,lidar_min,psi,roll/pi,pitch/pi] =", np.asarray(corrupt_stats, np.float32).mean(0))


if __name__ == "__main__":
    main()

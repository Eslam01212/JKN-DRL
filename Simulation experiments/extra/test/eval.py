#!/usr/bin/env python3
import os, gc, time, random, sys, pickle, subprocess
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file

from env_teacher import RosNavEnv
from nets_student2 import StudentExtractor, StudentFusion
import nets_student2, nets_teacher

# ---------------- edit only these paths ----------------
TEACHER_MODEL      = "../supervised/models/PPO_teacher_best.zip"
TEACHER_CORR_MODEL = "../rlkn/models/PPO_teacher_best.zip"
PPO_MODEL     = "../student_only/PPO_student_only/PPO_student_best.zip"
JKN_MODEL     = "../supervised/models/PPO_student_best.zip"
STUDENT_CKPT  = "../supervised/student_fusion.pt"   # required by JKN StudentExtractor
RLKN_MODEL    = "../rlkn/bc_action_student.pt"       # action-BC student
TREE_MODEL    = "../tree/msviper_tree.pkl"           # MSVIPER decision tree

# Run these after all learned/tree models finish.
# Normal names first; (1) fallbacks are only for downloaded/uploaded copies.
AFTER_EVAL_SCRIPTS = [
    ("eval_dwa.py", "eval_dwa(1).py"),
    ("eval_dwa_fast.py", "eval_dwa_fast(1).py"),
]
# --------------------------------------------------------

SEED = 42
N_GOALS = 100
MAX_STEPS = 1000
GOALS_FILE = "eval_goals_100.npy"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = [
    ("teacher",      TEACHER_MODEL),
    ("teacher_corr", TEACHER_CORR_MODEL),
    ("ppo",          PPO_MODEL),
    ("JKN",     JKN_MODEL),
    ("RLKN",    RLKN_MODEL),
    ("MSVIPER", TREE_MODEL),
]


def seed_all(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def param_mu_mb(model):
    if hasattr(model, "param_mb"):
        return float(model.param_mb())
    if hasattr(model, "policy"):
        total = 0
        for p in model.policy.parameters():
            total += p.numel() * p.element_size()
        for b in model.policy.buffers():
            total += b.numel() * b.element_size()
        return total / 2**20
    return 0.0


def zero_obs(space):
    if isinstance(space, gym.spaces.Dict):
        return {k: zero_obs(v) for k, v in space.spaces.items()}
    return np.zeros(space.shape, dtype=space.dtype)


class SpaceOnlyEnv(gym.Env):
    """Tiny dummy env used only to build SB3 policy. It never touches ROS/Gazebo."""
    metadata = {"render_modes": []}
    def __init__(self, observation_space, action_space):
        self.observation_space = observation_space
        self.action_space = action_space
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return zero_obs(self.observation_space), {}
    def step(self, action):
        return zero_obs(self.observation_space), 0.0, True, False, {}


class ActionStudent(nn.Module):
    def __init__(self, lidar_size=180, prop_size=6):
        super().__init__()
        self.fusion = StudentFusion(z_dim=64, feat_dim=32, lidar_size=lidar_size, prop_size=prop_size)
        self.head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 2), nn.Tanh(),
        )
    def forward(self, depth, lidar, prop):
        z = self.fusion(depth, lidar, prop)[0]
        return self.head(z)


class TorchActionPolicy:
    def __init__(self, path):
        ckpt = torch.load(path, map_location=DEVICE)
        self.net = ActionStudent(
            lidar_size=int(ckpt.get("lidar_size", 180)),
            prop_size=int(ckpt.get("prop_size", 6)),
        ).to(DEVICE)
        self.net.load_state_dict(ckpt["state_dict"], strict=True)
        self.net.eval()
    def predict(self, obs, deterministic=True):
        with torch.no_grad():
            d = torch.as_tensor(obs["depth"], dtype=torch.float32, device=DEVICE).unsqueeze(0)
            l = torch.as_tensor(obs["lidar"], dtype=torch.float32, device=DEVICE).unsqueeze(0)
            p = torch.as_tensor(obs["prop"],  dtype=torch.float32, device=DEVICE).unsqueeze(0)
            a = self.net(d, l, p).squeeze(0).cpu().numpy().astype(np.float32)
        return np.clip(a, -1.0, 1.0), None
    def param_mb(self):
        total = 0
        for p in self.net.parameters():
            total += p.numel() * p.element_size()
        for b in self.net.buffers():
            total += b.numel() * b.element_size()
        return total / 2**20


class TreeActionPolicy:
    def __init__(self, path):
        tree_dir = os.path.abspath(os.path.dirname(path))
        if tree_dir not in sys.path:
            sys.path.insert(0, tree_dir)  # needed because pickle references tree.TreePolicy
        with open(path, "rb") as f:
            self.tree = pickle.load(f)
        self.path = path
    def predict(self, obs, deterministic=True):
        return self.tree.predict(obs).astype(np.float32), None
    def param_mb(self):
        return os.path.getsize(self.path) / 2**20   # tree model size on disk


def policy_kwargs_for(name):
    n = name.lower()
    if n in ["teacher", "teacher_corr"]:
        return dict(
            features_extractor_class=nets_teacher.MultiModalExtractor,
            features_extractor_kwargs=dict(features_dim=64),
        )
    if n == "ppo":
        return dict(
            features_extractor_class=nets_student2.MultiModalExtractor,
            features_extractor_kwargs={},
        )
    if n == "jkn":
        if not os.path.exists(STUDENT_CKPT):
            raise FileNotFoundError(f"Missing STUDENT_CKPT for JKN: {STUDENT_CKPT}")
        return dict(
            features_extractor_class=StudentExtractor,
            features_extractor_kwargs=dict(student_ckpt=STUDENT_CKPT, features_dim=64),
        )
    raise ValueError(name)


def load_policy_only(name, path, env):
    """Load weights but intentionally skip optimizer state; fixes frozen-extractor optimizer mismatch."""
    pk = policy_kwargs_for(name)
    _, params, _ = load_from_zip_file(
        path,
        device=DEVICE,
        custom_objects=dict(policy_kwargs=pk),
        print_system_info=False,
    )
    dummy = SpaceOnlyEnv(env.observation_space, env.action_space)
    model = PPO("MultiInputPolicy", dummy, policy_kwargs=pk, device=DEVICE, seed=SEED, verbose=0)
    model.policy.load_state_dict(params["policy"], strict=True)
    model.policy.set_training_mode(False)
    return model


def load_model(name, path, env):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {name} model: {path}")

    n = name.lower()
    if n == "rlkn":
        return TorchActionPolicy(path)
    if n in ["msviper", "tree"]:
        return TreeActionPolicy(path)

    # JKN zip stores old StudentExtractor path ./student_fusion.pt.
    # For evaluation, load only policy weights and skip optimizer.
    if n == "jkn":
        return load_policy_only(name, path, env)

    try:
        model = PPO.load(path, device=DEVICE, print_system_info=False)
        model.policy.set_training_mode(False)
        return model
    except Exception as e:
        print(f"[load fallback] {name}: policy-only load because PPO.load failed: {type(e).__name__}: {e}")
        return load_policy_only(name, path, env)


def load_or_make_goals(env):
    if os.path.exists(GOALS_FILE):
        goals = np.load(GOALS_FILE).astype(np.float32)
        if len(goals) == N_GOALS:
            return goals
        print(f"[warning] {GOALS_FILE} has {len(goals)} goals, regenerating {N_GOALS} goals")
    rng = np.random.default_rng(SEED)
    replace = len(env.safe_goals) < N_GOALS
    ids = rng.choice(len(env.safe_goals), size=N_GOALS, replace=replace)
    goals = env.safe_goals[ids].astype(np.float32)
    np.save(GOALS_FILE, goals)
    return goals


def evaluate_one(name, path, env, goals):
    seed_all(SEED)
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    model = load_model(name, path, env)
    wins, tilts, infer_times = 0, [], []
    mu = param_mu_mb(model)

    for i, goal in enumerate(goals):
        ep_seed = SEED + i
        obs, _ = env.reset(seed=ep_seed, options={"goal": goal})
        ok, done, steps = False, False, 0

        while not done and steps < MAX_STEPS:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            infer_times.append(time.perf_counter() - t0)

            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            ok = ok or bool(info.get("is_success", False))
            tilts.append((info.get("roll", 0.0) ** 2 + info.get("pitch", 0.0) ** 2) ** 0.5)
            steps += 1

        wins += int(ok)

    out = dict(
        SR=100.0 * wins / len(goals),
        TM=np.degrees(float(np.mean(tilts))) if tilts else 0.0,
        MU=mu,
        IT=1000.0 * float(np.mean(infer_times)) if infer_times else 0.0,
    )

    del model
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return out


def resolve_script_path(names):
    """Find an after-eval script in the current folder or beside this file."""
    search_dirs = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    for folder in search_dirs:
        for name in names:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return os.path.abspath(path)
    raise FileNotFoundError(
        "Could not find after-eval script. Tried: "
        + ", ".join(os.path.join(folder, name) for folder in search_dirs for name in names)
    )


def result_row(name, r):
    return dict(
        model=str(name),
        SR=float(r["SR"]),
        TM=float(r["TM"]),
        MU=float(r["MU"]),
        IT=float(r["IT"]),
    )


def format_result(row):
    return f"{row['model']},{row['SR']:.2f},{row['TM']:.3f},{row['MU']:.3f},{row['IT']:.3f}"


def parse_result_line(line):
    """Parse lines like: DWA,75.00,3.210,0.000,0.140"""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) != 5 or parts[0].lower() == "model":
        return None
    try:
        return dict(
            model=parts[0],
            SR=float(parts[1]),
            TM=float(parts[2]),
            MU=float(parts[3]),
            IT=float(parts[4]),
        )
    except ValueError:
        return None


def run_after_eval_scripts():
    """Run DWA baselines only after eval_all finishes successfully, while collecting their CSV result rows."""
    rows = []
    for names in AFTER_EVAL_SCRIPTS:
        script_path = resolve_script_path(names)
        print(f"\n[after eval_all] running {os.path.basename(script_path)}")

        proc = subprocess.Popen(
            [sys.executable, script_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        found_row = None
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")          # keep the original per-method printing behavior
            parsed = parse_result_line(line)
            if parsed is not None:
                found_row = parsed

        ret = proc.wait()
        if ret != 0:
            raise subprocess.CalledProcessError(ret, [sys.executable, script_path])
        if found_row is None:
            raise RuntimeError(f"Could not parse final result row from {script_path}")
        rows.append(found_row)

    return rows


def print_final_summary(rows):
    print("\nAll results summary:")
    print("model,SR(%),TM(deg),ParamMU(MB),IT(ms/step)")
    for row in rows:
        print(format_result(row))


def main():
    seed_all(SEED)
    os.environ.setdefault("ROS_DOMAIN_ID", "21")
    os.environ.setdefault("GAZEBO_MASTER_URI", "http://127.0.0.1:11346")

    env = RosNavEnv(use_corruption=True)
    env.action_space.seed(SEED)
    goals = load_or_make_goals(env)
    rows = []

    print(f"Fair test: {len(goals)} fixed goals, use_corruption=True, deterministic=True, seed={SEED}")
    print("model,SR(%),TM(deg),ParamMU(MB),IT(ms/step)")

    try:
        for name, path in MODELS:
            r = evaluate_one(name, path, env, goals)
            row = result_row(name, r)
            rows.append(row)
            print(format_result(row))
    finally:
        env.close()
        try:
            import rclpy
            if rclpy.ok(): rclpy.shutdown()
        except Exception:
            pass

    return rows


if __name__ == "__main__":
    all_rows = main()
    all_rows.extend(run_after_eval_scripts())
    print_final_summary(all_rows)

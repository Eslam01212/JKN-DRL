#!/usr/bin/env python3
import os, random, argparse, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from env_teacher import RosNavEnv
from nets_teacher import MultiModalExtractor

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
SEED = parser.parse_args().seed
MODEL_DIR = f"./models/seed_{SEED}/teacher_arch"
SWAPPED = f"{MODEL_DIR}/PPO_teacher_heads_supervised_student.zip"
STEPS = 100_000
EVAL_EVERY = 10_000
EVAL_EPISODES = 100
EVAL_START = 50_000

LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURES_DIM = 64

FINAL_PPO = f"{MODEL_DIR}/PPO_student.zip"
BEST_PPO = f"{MODEL_DIR}/PPO_student_best.zip"
WARM0_PPO = f"{MODEL_DIR}/PPO_student_warm0.zip"

POLICY_KWARGS = dict(
    features_extractor_class=MultiModalExtractor,
    features_extractor_kwargs=dict(features_dim=FEATURES_DIM),
)


def make_env(seed=SEED):
    def _init():
        os.environ["ROS_DOMAIN_ID"] = "21"
        os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11346"
        env = Monitor(RosNavEnv(use_corruption=False))
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return env
    return _init


def evaluate_policy(model, env, episodes=EVAL_EPISODES):
    # Evaluate on the same degraded observation protocol as JKN, not during training.
    base = env.envs[0].unwrapped
    previous = base.core.use_corruption
    base.core.use_corruption = True
    wins, rets = 0, []
    try:
        for _ in range(episodes):
            obs, done, ret, ok = env.reset(), [False], 0.0, False
            while not done[0]:
                act, _ = model.predict(obs, deterministic=True)
                obs, r, done, info = env.step(act)
                ret += float(r[0])
                ok = ok or bool(info[0].get("is_success", False))
            wins += int(ok)
            rets.append(ret)
    finally:
        base.core.use_corruption = previous
        # Re-sync the PPO learner after evaluation changes the Gazebo episode.
        clean_obs = env.reset()
        if getattr(model, "_last_obs", None) is not None:
            model._last_obs = clean_obs
            model._last_episode_starts = np.ones(env.num_envs, dtype=bool)
    return 100.0 * wins / episodes, float(np.mean(rets))


class EvalSaveBest(BaseCallback):
    def __init__(self):
        super().__init__()
        self.best_sr, self.best_ret, self.last_eval = -1.0, -1e18, 0

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.num_timesteps < EVAL_START:
            return

        if self.num_timesteps - self.last_eval < EVAL_EVERY:
            return

        self.last_eval = self.num_timesteps
        ckpt = f"{MODEL_DIR}/PPO_student_{self.num_timesteps}.zip"
        #self.model.save(ckpt)
        #print("[saved]", ckpt)

        sr, mr = evaluate_policy(self.model, self.training_env)
        print(f"[student eval {self.num_timesteps}] SR={sr:.1f}%  R={mr:.2f}")

        if (sr > self.best_sr) or (sr == self.best_sr and mr > self.best_ret):
            self.best_sr, self.best_ret = sr, mr
            self.model.save(BEST_PPO)
            print("[best student saved]", BEST_PPO)

        return


def freeze_student_encoder(model):
    seen = set()
    for name in ["features_extractor", "pi_features_extractor", "vf_features_extractor"]:
        ext = getattr(model.policy, name, None)
        if isinstance(ext, MultiModalExtractor) and id(ext) not in seen:
            ext.eval()
            for p in ext.parameters():
                p.requires_grad = False
            seen.add(id(ext))

    frozen = sum(p.numel() for p in model.policy.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
    print(f"[frozen student encoder] modules={len(seen)} frozen={frozen} trainable_heads={trainable}")

    if len(seen) == 0 or frozen == 0:
        raise RuntimeError("Student MultiModalExtractor was not found/frozen.")


def reset_optimizer_for_heads_only(model):
    params = [p for p in model.policy.parameters() if p.requires_grad]
    model.policy.optimizer = torch.optim.Adam(params, lr=LR, eps=1e-5)
    model.learning_rate = LR
    model.lr_schedule = lambda _: LR
    print(f"[optimizer reset] trainable tensors={len(params)} lr={LR}")


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    env = DummyVecEnv([make_env(SEED)])

    # Load swapped model: teacher heads + supervised student extractor.
    # custom_objects makes loading robust even if old metadata exists in the zip.
    model = PPO.load(
        SWAPPED,
        env=env,
        device=DEVICE,
        tensorboard_log="./tb",
        custom_objects=dict(policy_kwargs=POLICY_KWARGS),
        print_system_info=False,
    )

    freeze_student_encoder(model)
    reset_optimizer_for_heads_only(model)

    #model.save(WARM0_PPO)
    sr0, r0 = evaluate_policy(model, env)
    print(f"[student eval 0 swapped/warm] SR={sr0:.1f}%  R={r0:.2f}")
    print("[saved warm-start before fine-tuning]", WARM0_PPO)

    model.learn(
        STEPS,
        callback=EvalSaveBest(),
        tb_log_name="PPO_student_teacher_arch",
    )

    #model.save(FINAL_PPO)
    env.close()
    print("[done fine-tuned]", FINAL_PPO)


if __name__ == "__main__":
    main()

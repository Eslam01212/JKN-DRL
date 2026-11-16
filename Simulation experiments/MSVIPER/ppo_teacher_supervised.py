#!/usr/bin/env python3
import os, random, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from env_teacher import RosNavEnv
from nets_teacher import MultiModalExtractor

SEED = 42
STEPS = 200_000
EVAL_EVERY = 10_000
EVAL_EPISODES = 100
EVAL_START = 50_000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = "./models"
FINAL_PPO = f"{MODEL_DIR}/PPO_teacher.zip"
BEST_PPO = f"{MODEL_DIR}/PPO_teacher_best.zip"


def seed_all(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def make_env(seed=SEED):
    def _init():
        os.environ["ROS_DOMAIN_ID"] = "21"
        os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11346"
        env = Monitor(RosNavEnv(use_corruption=True))   # corrupted teacher training
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return env
    return _init


class EvalSaveBest(BaseCallback):
    def __init__(self):
        super().__init__()
        self.best_sr, self.best_ret, self.last_eval = -1.0, -1e18, 0

    def _on_step(self):
        if self.num_timesteps < EVAL_START:
            return True
        if self.num_timesteps - self.last_eval < EVAL_EVERY:
            return True

        self.last_eval = self.num_timesteps
        self.model.save(f"{MODEL_DIR}/PPO_teacher_{self.num_timesteps}.zip")
        sr, mr = self.evaluate()
        print(f"[teacher corrupt eval {self.num_timesteps}] SR={sr:.1f}%  R={mr:.2f}")

        if (sr > self.best_sr) or (sr == self.best_sr and mr > self.best_ret):
            self.best_sr, self.best_ret = sr, mr
            self.model.save(BEST_PPO)
            print("[best teacher saved]", BEST_PPO)
        return True

    def evaluate(self):
        env = self.training_env
        wins, rets = 0, []
        for _ in range(EVAL_EPISODES):
            obs, done, ret, ok = env.reset(), [False], 0.0, False
            while not done[0]:
                act, _ = self.model.predict(obs, deterministic=True)
                obs, r, done, info = env.step(act)
                ret += float(r[0])
                ok = ok or bool(info[0].get("is_success", False))
            wins += int(ok)
            rets.append(ret)
        env.reset()
        return 100.0 * wins / EVAL_EPISODES, float(np.mean(rets))


def main():
    seed_all(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    env = DummyVecEnv([make_env(SEED)])

    model = PPO(
        "MultiInputPolicy", env,
        policy_kwargs=dict(
            features_extractor_class=MultiModalExtractor,
            features_extractor_kwargs=dict(features_dim=64),
        ),
        verbose=0,
        tensorboard_log="./tb",
        device=DEVICE,
        seed=SEED,
    )

    model.learn(STEPS, callback=EvalSaveBest(), tb_log_name="PPO_teacher_corrupt")
    model.save(FINAL_PPO)
    env.close()
    print("[done]", FINAL_PPO)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import os, random, argparse, numpy as np, torch, rclpy

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from env_teacher import RosNavEnv
from nets_teacher import MultiModalExtractor


parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=12)
SEED = parser.parse_args().seed
STEPS = 200_000
SAVE_EVERY = 10_000
EVAL_EVERY = 10_000
EVAL_EPISODES = 100
EVAL_START = 50_000

MODEL_DIR = f"./PPO_teacher_corruption/seed_{SEED}"
BEST_PPO = f"{MODEL_DIR}/PPO_teacher_best.zip"


def seed_everything(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SaveEveryN(BaseCallback):
    def __init__(self, n=10_000, path=MODEL_DIR):
        super().__init__()
        self.n = n
        self.path = path

    def _on_step(self):
        if self.num_timesteps % self.n == 0:
            self.model.save(f"{self.path}/PPO_teacher_{self.num_timesteps}.zip")
            print(f"[checkpoint saved] PPO_teacher_{self.num_timesteps}.zip")
        return True


class EvalSaveBest(BaseCallback):
    def __init__(self):
        super().__init__()
        self.best_sr = -1.0
        self.best_ret = -1e18
        self.last_eval = 0

    def _on_step(self):

        if self.num_timesteps < EVAL_START:
            return True

        if self.num_timesteps - self.last_eval < EVAL_EVERY:
            return True

        self.last_eval = self.num_timesteps
        sr, mr = self.evaluate()

        print(f"[eval {self.num_timesteps}] SR={sr:.1f}%  R={mr:.2f}")

        if sr > self.best_sr or (sr == self.best_sr and mr > self.best_ret):
            self.best_sr = sr
            self.best_ret = mr
            self.model.save(BEST_PPO)
            print("[best saved]", BEST_PPO)

        return True

    def evaluate(self):
        env = self.training_env
        wins, rets = 0, []

        for _ in range(EVAL_EPISODES):
            obs = env.reset()
            done = [False]
            ret = 0.0
            ok = False

            while not done[0]:
                act, _ = self.model.predict(obs, deterministic=True)
                obs, r, done, info = env.step(act)
                ret += float(r[0])
                ok |= bool(info[0].get("is_success", False))

            wins += int(ok)
            rets.append(ret)

        env.reset()
        return 100.0 * wins / EVAL_EPISODES, float(np.mean(rets))


def make_env(seed=42):
    def _init():
        os.environ["ROS_DOMAIN_ID"] = "21"
        os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11346"

        env = Monitor(RosNavEnv(use_corruption=True))
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return env

    return _init


def main():
    seed_everything(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    env = DummyVecEnv([make_env(SEED)])

    model = PPO(
        policy="MultiInputPolicy",
        env=env,
        policy_kwargs=dict(
            features_extractor_class=MultiModalExtractor,
            features_extractor_kwargs=dict(features_dim=64),
        ),
        tensorboard_log="./tb",
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=SEED,
        verbose=0,
    )

    callback = CallbackList([
        # SaveEveryN(SAVE_EVERY, MODEL_DIR),  # No periodic checkpoints.
        EvalSaveBest(),                      # Save best policy after evaluation.
    ])

    model.learn(
        total_timesteps=STEPS,
        callback=callback,
        tb_log_name=f"PPO_teacher_corruption_seed_{SEED}",
    )

    # model.save(f"{MODEL_DIR}/PPO_teacher_final.zip")  # Keep only best.
    env.close()

    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
import os, random, argparse, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from env_privileged import PrivNavEnv
from nets_privileged import PrivilegedExtractor

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
SEED = parser.parse_args().seed
STEPS = 200_000
EVAL_EVERY = 10_000
EVAL_EPISODES = 100
EVAL_START = 50_000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = f"./models/seed_{SEED}"
FINAL_PPO = f"{MODEL_DIR}/PPO_teacher.zip"
BEST_PPO = f"{MODEL_DIR}/PPO_teacher_best.zip"
FEATURE_OUT = f"{MODEL_DIR}/feature_extractor.pt"


def make_env(seed=SEED):
    def _init():
        os.environ["ROS_DOMAIN_ID"] = "21"
        os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:11346"
        env = Monitor(PrivNavEnv(use_corruption=False))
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
        #self.model.save(f"{MODEL_DIR}/PPO_teacher_{self.num_timesteps}.zip")
        sr, mr = self.evaluate()
        print(f"[teacher eval {self.num_timesteps}] SR={sr:.1f}%  R={mr:.2f}")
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


def teacher_extractor(model):
    for n in ["features_extractor", "pi_features_extractor", "vf_features_extractor"]:
        e = getattr(model.policy, n, None)
        if isinstance(e, PrivilegedExtractor):
            return e
    raise RuntimeError("PrivilegedExtractor not found in PPO policy.")


def save_teacher_encoder(model):
    ext = teacher_extractor(model)
    torch.save({
        "state_dict": ext.state_dict(),
        "features_dim": int(ext.features_dim),
        "feat_dim": int(ext.feat_dim),
    }, FEATURE_OUT)
    print("[teacher feature extractor saved]", FEATURE_OUT)


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    env = DummyVecEnv([make_env(SEED)])

    model = PPO(
        "MultiInputPolicy", env,
        policy_kwargs=dict(
            features_extractor_class=PrivilegedExtractor,
            features_extractor_kwargs=dict(features_dim=64),
        ),
        verbose=0,
        tensorboard_log="./tb",
        device=DEVICE,
        seed=SEED,
    )

    model.learn(STEPS, callback=EvalSaveBest(), tb_log_name=f"PPO_teacher_seed_{SEED}")
    #model.save(FINAL_PPO)

    best_model = PPO.load(BEST_PPO, env=env, device=DEVICE, print_system_info=False)
    save_teacher_encoder(best_model)
    print("[teacher feature extractor saved from BEST]", BEST_PPO)

    env.close()
    print("[done]", FINAL_PPO)


if __name__ == "__main__":
    main()

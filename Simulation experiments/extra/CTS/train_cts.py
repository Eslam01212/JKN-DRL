#!/usr/bin/env python3
"""One-stage CTS adaptation: interleaved teacher/student PPO + fused latent MSE.
Single Gazebo robot => alternate roles by episode instead of parallel ROS agents.
"""
import os, random, argparse, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from env_cts import CTSEnv
from nets_cts import CTSExtractor

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, default=42)
args = p.parse_args()
SEED = args.seed
MODEL_DIR = f'./models/seed_{SEED}'
STEPS = 400_000  # alternating episodes: approximately 200k steps per role
EVAL_START, EVAL_EVERY, EVAL_EPISODES = 50_000, 10_000, 100
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class CTS(PPO):
    def _excluded_save_params(self):
        return super()._excluded_save_params() + ['_cts_aux_opt']

    def train(self):
        super().train()  # PPO from both teacher and student trajectories, shared heads
        ex = self.policy.features_extractor
        if not hasattr(self, '_cts_aux_opt'):
            self._cts_aux_opt = torch.optim.AdamW(ex.student.parameters(), lr=3e-4)
        total = count = 0
        # Equation (8) in CTS: student fused z <- teacher fused z, student rollout samples.
        for batch in self.rollout_buffer.get(batch_size=128):
            obs = batch.observations
            mask = obs['role'][:, 0] < 0.5
            if not mask.any():
                continue
            states = {k: v[mask] for k, v in obs.items()}
            with torch.no_grad():
                z_teacher = ex.teacher(states)
            z_student = ex.student(states)
            loss = (z_student - z_teacher).square().mean()
            self._cts_aux_opt.zero_grad(set_to_none=True)
            loss.backward()
            self._cts_aux_opt.step()
            total += float(loss.detach())
            count += 1
        if count:
            print(f'[CTS concurrent PPO + latent MSE] loss={total/count:.6f}')


class BestStudent(BaseCallback):
    def __init__(self):
        super().__init__()
        self.last_eval = 0
        self.best_sr, self.best_return = -1., -1e18

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.num_timesteps < EVAL_START or self.num_timesteps - self.last_eval < EVAL_EVERY:
            return
        self.last_eval = self.num_timesteps
        env = self.training_env
        base = env.envs[0].unwrapped
        # Student is trained exclusively on CLEAN inputs; evaluate on common degraded inputs.
        base.force_student = True
        base.core.use_corruption = True
        wins, returns = 0, []
        try:
            for _ in range(EVAL_EPISODES):
                obs = env.reset()
                done, ret, success = [False], 0., False
                while not done[0]:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, done, info = env.step(action)
                    ret += float(reward[0])
                    success |= bool(info[0].get('is_success', False))
                wins += int(success)
                returns.append(ret)
        finally:
            base.force_student = False
            base.core.use_corruption = False
            # Callback is at rollout END: synchronize PPO's next rollout observation.
            self.model._last_obs = env.reset()
            self.model._last_episode_starts = np.ones(env.num_envs, dtype=bool)
        sr, mr = 100. * wins / EVAL_EPISODES, float(np.mean(returns))
        print(f'[CTS student degraded eval {self.num_timesteps}] SR={sr:.1f}% R={mr:.2f}')
        self.model.save(f'{MODEL_DIR}/CTS_{self.num_timesteps}.zip')
        if sr > self.best_sr or (sr == self.best_sr and mr > self.best_return):
            self.best_sr, self.best_return = sr, mr
            self.model.save(f'{MODEL_DIR}/CTS_best_training.zip')


def main():
    os.environ['ROS_DOMAIN_ID'] = '21'
    os.environ['GAZEBO_MASTER_URI'] = 'http://127.0.0.1:11346'
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    def factory():
        env = Monitor(CTSEnv())
        env.reset(seed=SEED)
        env.action_space.seed(SEED)
        return env

    env = DummyVecEnv([factory])
    model = CTS('MultiInputPolicy', env, policy_kwargs=dict(
        features_extractor_class=CTSExtractor,
        features_extractor_kwargs=dict(features_dim=64)),
        verbose=0, tensorboard_log='./tb', device=DEVICE, seed=SEED)
    model.learn(STEPS, callback=BestStudent(), tb_log_name=f'CTS_seed_{SEED}')
    model.save(f'{MODEL_DIR}/CTS_final_training.zip')
    env.close()
    print('[done CTS]', MODEL_DIR)


if __name__ == '__main__':
    main()

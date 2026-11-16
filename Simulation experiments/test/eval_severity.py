#!/usr/bin/env python3
"""JKN-DRL success-rate robustness sweep (no retraining, no baselines).

Place this file at test/eval_severity.py, alongside test/eval.py and
 test/goals_100.npy, with the original JKN/ directory alongside test/.

Evaluate each of the three frozen JKN-DRL student checkpoints
(seed_12, seed_42, seed_123) on the SAME 100 goals at 10 corruption
multipliers in [0.5, 1.5]. A 1.0x nominal point is deliberately included.

Outputs, under test/severity_results/:
  severity_per_episode.csv       resumable per-episode data
  severity_success_summary.csv  mean +/- sample SD over the three models
  jkn_severity_success_rate.png one publication figure (300 dpi)
  jkn_severity_success_rate.pdf same figure (vector PDF)

Original files are not edited. Requires the ROS 2 + Gazebo environment,
Stable-Baselines3, and the same dependencies as the original eval.py.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Deliberately select 10 values that include the nominal reference 1.0x.
# The final interval (1.3 to 1.5) is wider than the preceding intervals.
SCALES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
SEEDS = (12, 42, 123)
GOALS_PER_SEED = 100
FIELDS = ("severity", "seed", "episode", "success")


def round_nonnegative_half_up(value):
    """Conventional rounding for nonnegative integer region counts."""
    return int(np.floor(float(value) + 0.5))


def scaled_profile(nominal, severity):
    """Scale every modeled corruption parameter; do not change the scene.

    The recorded IQR outlier *fences* are constants in env_utils.py and
    are intentionally unchanged, since they are not profile parameters.
    """
    p = nominal.copy()
    severity = float(severity)
    if severity <= 0.0:
        raise ValueError("Severity must be positive")

    for name in ("depth_sd", "lidar_sd", "gps_sd_m"):
        p[name] = float(p[name]) * severity

    for name in ("depth_outlier_p", "lidar_outlier_p", "lidar_dropout_p"):
        p[name] = float(p[name]) * severity
        if not 0.0 <= p[name] <= 1.0:
            raise ValueError(f"{name} becomes invalid at {severity}x: {p[name]}")

    p["depth_regions"] = tuple(
        round_nonnegative_half_up(v * severity) for v in p["depth_regions"]
    )
    p["depth_region_density"] = tuple(
        float(v) * severity for v in p["depth_region_density"]
    )
    if not all(0.0 <= v <= 1.0 for v in p["depth_region_density"]):
        raise ValueError("Invalid scaled depth-region density")

    for name in ("imu_sd", "odom_sd"):
        p[name] = tuple(float(v) * severity for v in p[name])
    return p


def scaled_sampler_factory(nominal_sampler, severity):
    """Still samples *one* random profile per episode, then scales it."""
    def sample_scaled(rng):
        return scaled_profile(nominal_sampler(rng), severity)
    return sample_scaled


def load_goals():
    goals_path = HERE / "goals_100.npy"
    if not goals_path.is_file():
        raise FileNotFoundError(
            f"Missing {goals_path}. Keep the original test/goals_100.npy "
            "to ensure the same goals as your baseline eval.py."
        )
    goals = np.load(goals_path, allow_pickle=False)
    if goals.shape != (GOALS_PER_SEED, 2) or not np.all(np.isfinite(goals)):
        raise ValueError(f"Unexpected test-goal array: {goals.shape}")
    return goals


def read_episode_rows(csv_file):
    seen = {}
    if not csv_file.exists():
        return seen
    with csv_file.open("r", newline="") as f:
        r = csv.DictReader(f)
        if tuple(r.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected columns in {csv_file}: {r.fieldnames}")
        for item in r:
            scale = float(item["severity"])
            seed = int(item["seed"])
            episode = int(item["episode"])
            success = int(item["success"])
            if success not in (0, 1):
                raise ValueError(f"Invalid success value: {success}")
            key = (round(scale, 6), seed, episode)
            if key in seen:
                raise ValueError(f"Duplicate episode found: {key}")
            seen[key] = success
    return seen


def get_completed_rates(rows, episodes):
    """Only return rates for fully evaluated severity/seed combinations."""
    by_key = {}
    for (scale, seed, episode), success in rows.items():
        if 0 <= episode < episodes:
            by_key.setdefault((scale, seed), {})[episode] = success
    rates = {}
    for scale in SCALES:
        for seed in SEEDS:
            vals = by_key.get((round(scale, 6), seed), {})
            if len(vals) == episodes and all(i in vals for i in range(episodes)):
                rates[(scale, seed)] = 100.0 * sum(vals.values()) / episodes
    return rates


def write_summary_and_plot(rows, episodes, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rates = get_completed_rates(rows, episodes)
    missing = [(s, seed) for s in SCALES for seed in SEEDS if (s, seed) not in rates]
    if missing:
        print("Not plotting incomplete data; missing severity/seed pairs:", missing)
        return False

    arr = np.asarray([[rates[(s, seed)] for s in SCALES] for seed in SEEDS], dtype=float)
    avg = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=1)
    with (out_dir / "severity_success_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["severity", "seed_12_SR", "seed_42_SR", "seed_123_SR", "mean_SR", "sd_SR"])
        for i, scale in enumerate(SCALES):
            w.writerow([f"{scale:.1f}", *[f"{arr[j, i]:.6f}" for j in range(3)],
                        f"{avg[i]:.6f}", f"{sd[i]:.6f}"])

    fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
    for j, seed in enumerate(SEEDS):
        ax.plot(SCALES, arr[j], marker="o", markersize=3.5,
                linewidth=1.2, alpha=0.75, label=f"Seed {seed}")
    ax.fill_between(SCALES, avg - sd, avg + sd, alpha=0.16,
                    color="gray", label="Mean $\\pm$ SD")
    ax.plot(SCALES, avg, marker="s", markersize=4, linewidth=2.2,
            color="black", label="Mean SR")
    ax.axvline(1.0, linewidth=1.0, linestyle="--", color="gray")
    ax.set_xticks(SCALES)
    ax.set_xticklabels([f"{s:.1f}" for s in SCALES], fontsize=9)
    ax.set_xlim(min(SCALES) - 0.03, max(SCALES) + 0.03)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Corruption severity (multiplier of nominal profile)")
    ax.set_ylabel("Success rate (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", fontsize=9, frameon=False, ncol=2)
    out_png = out_dir / "jkn_severity_success_rate.png"
    out_pdf = out_dir / "jkn_severity_success_rate.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")
    print("\nSeverity      Mean SR +/- SD (across 3 independently trained seeds)")
    for s, m, d in zip(SCALES, avg, sd):
        print(f"  {s:.1f}x           {m:6.2f} +/- {d:.2f} %")
    return True


def patch_student_loader():
    """Apply the same portable PPO-loading patches used by test/eval.py."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    from nets_student2 import StudentExtractor, StudentFusion
    import nets_teacher  # noqa: F401 - make custom classes available to deserialization

    def portable_student(self, space, student_ckpt=None, features_dim=64):
        BaseFeaturesExtractor.__init__(self, space, features_dim)
        self.student = StudentFusion(
            z_dim=features_dim,
            lidar_size=space["lidar"].shape[0],
            prop_size=space["prop"].shape[0],
        )
    StudentExtractor.__init__ = portable_student

    orig_load_optimizer = torch.optim.Optimizer.load_state_dict
    def load_optimizer(self, state):
        try:
            return orig_load_optimizer(self, state)
        except ValueError:
            # Same compatibility workaround as the original evaluator.
            return None
    torch.optim.Optimizer.load_state_dict = load_optimizer
    return PPO


def evaluate():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=GOALS_PER_SEED,
                        help="Number of shared goals per seed/level, maximum 100 (default: 100)")
    parser.add_argument("--output-dir", type=Path, default=HERE / "severity_results",
                        help="Where to save resumable data and the figure")
    parser.add_argument("--plot-only", action="store_true",
                        help="Regenerate figure from already collected CSV (requires no ROS/Gazebo)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Start over; delete the previous per-episode severity CSV")
    args = parser.parse_args()

    if not (1 <= args.episodes <= GOALS_PER_SEED):
        parser.error("--episodes must be between 1 and 100")
    if args.overwrite and args.plot_only:
        parser.error("--overwrite cannot be used with --plot-only")
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "severity_per_episode.csv"
    if args.overwrite and csv_path.exists():
        csv_path.unlink()
    rows = read_episode_rows(csv_path)
    if args.plot_only:
        if not write_summary_and_plot(rows, args.episodes, out_dir):
            raise SystemExit(2)
        return

    # Only the real Gazebo evaluation path imports ROS and Stable-Baselines3.
    sys.path[:0] = [str(ROOT / "JKN")]
    os.environ.setdefault("ROS_DOMAIN_ID", "21")
    os.environ.setdefault("GAZEBO_MASTER_URI", "http://127.0.0.1:11346")

    import env_core
    from env_teacher import RosNavEnv
    from env_utils import sample_depth_aug as nominal_sampler

    model_paths = {
        seed: ROOT / "JKN" / "models" / f"seed_{seed}" / "PPO_student_best.zip"
        for seed in SEEDS
    }
    missing_paths = [str(p) for p in model_paths.values() if not p.is_file()]
    if missing_paths:
        raise FileNotFoundError("Missing JKN-DRL final models:\n" + "\n".join(missing_paths))

    goals = load_goals()[:args.episodes]
    PPO = patch_student_loader()
    models = {
        seed: PPO.load(str(path), device="cpu", print_system_info=False)
        for seed, path in model_paths.items()
    }

    env = RosNavEnv(use_corruption=True)
    try:
        if not env.core.reset_cli.wait_for_service(timeout_sec=10):
            raise RuntimeError("Gazebo /reset_world service unavailable. Start the test Gazebo world first.")

        new_file = not csv_path.exists()
        with csv_path.open("a", newline="", buffering=1) as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()

            for scale in SCALES:
                # env_core uses 'from env_utils import *'; this is the active
                # function reference looked up in new_episode_randomization().
                env_core.sample_depth_aug = scaled_sampler_factory(nominal_sampler, scale)

                for seed in SEEDS:
                    model = models[seed]
                    remaining = [i for i in range(len(goals)) if (round(scale, 6), seed, i) not in rows]
                    print(f"{scale:.1f}x | seed {seed}: {len(remaining)} of {len(goals)} episodes remaining",
                          flush=True)
                    for i in remaining:
                        obs, _ = env.reset(seed=10000 + i, options={"goal": goals[i]})
                        while True:
                            action, _ = model.predict(obs, deterministic=True)
                            obs, _reward, done, truncated, info = env.step(action)
                            if done or truncated:
                                break
                        success = int(bool(info["is_success"]))
                        key = (round(scale, 6), seed, i)
                        writer.writerow(dict(severity=f"{scale:.1f}", seed=seed,
                                             episode=i, success=success))
                        file.flush()  # resume after interruption without losing a full level
                        rows[key] = success
                        if (i + 1) % 10 == 0 or (i + 1) == len(goals):
                            print(f"    completed goal {i + 1}/{len(goals)}", flush=True)
    finally:
        env.close()
        # Always try to plot if the full sweep is now present.
        write_summary_and_plot(rows, args.episodes, out_dir)


if __name__ == "__main__":
    evaluate()

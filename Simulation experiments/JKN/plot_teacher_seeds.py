#!/usr/bin/env python3
"""Plot PPO teacher training stability from multiple TensorBoard seed runs.

Usage:
    python plot_teacher_seeds.py --input tb.zip --outdir teacher_seed_figures
    python plot_teacher_seeds.py --input tb/ --outdir teacher_seed_figures

Requires numpy, matplotlib and either tensorboard or tensorboardX.
"""
import argparse
import csv
import io
import re
import struct
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAGS = [
    ('rollout/ep_rew_mean', 'Mean episode reward'),
    ('rollout/ep_len_mean', 'Mean episode length (steps)'),
    ('rollout/success_rate', 'Training success rate (%)'),
]

def records_from_bytes(raw):
    try:
        from tensorboard.compat.proto import event_pb2
    except ImportError:
        from tensorboardX.proto import event_pb2
    f = io.BytesIO(raw)
    values = defaultdict(dict)
    while True:
        header = f.read(8)
        if not header:
            break
        if len(header) != 8:
            raise ValueError('Truncated TensorBoard event header')
        length = struct.unpack('<Q', header)[0]
        f.read(4)  # TFRecord header CRC
        content = f.read(length)
        f.read(4)  # TFRecord data CRC
        if len(content) != length:
            raise ValueError('Truncated TensorBoard event record')
        ev = event_pb2.Event()
        ev.ParseFromString(content)
        if ev.HasField('summary'):
            for v in ev.summary.value:
                if v.tag in dict(TAGS) and v.HasField('simple_value'):
                    values[v.tag][int(ev.step)] = float(v.simple_value)
    return values

def load_runs(path):
    sources = []
    if path.is_file() and path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if 'events.out.tfevents.' in name and not name.endswith('/'):
                    sources.append((name, z.read(name)))
    elif path.is_dir():
        for p in sorted(path.rglob('events.out.tfevents.*')):
            sources.append((str(p), p.read_bytes()))
    else:
        raise FileNotFoundError(f'No TensorBoard ZIP or directory found: {path}')
    runs = {}
    for filename, raw in sources:
        m = re.search(r'PPO_teacher_seed_(\d+)', filename)
        if not m:
            continue
        seed = int(m.group(1))
        if seed in runs:
            raise ValueError(f'Multiple event files found for seed {seed}; merge these before plotting.')
        runs[seed] = records_from_bytes(raw)
    if len(runs) < 2:
        raise ValueError('At least two independent seed runs are needed for an SD.')
    return dict(sorted(runs.items()))

def rolling_mean(y, window):
    # Each seed is smoothed separately; SD is then computed ACROSS seeds.
    if window <= 1:
        return y.copy()
    return np.convolve(np.pad(y, (window-1, 0), mode='edge'),
                       np.ones(window)/window, mode='valid')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('tb.zip'))
    parser.add_argument('--outdir', type=Path, default=Path('teacher_seed_figures'))
    parser.add_argument('--smooth', type=int, default=7,
                        help='Rolling-window smoothing, applied independently to each seed')
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.input)
    print('Training seeds:', ', '.join(map(str, runs)))

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 15,
        'axes.labelsize': 16,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 12,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.1), constrained_layout=True)
    stats = []
    for ax, (tag, ylabel) in zip(axes, TAGS):
        common = sorted(set.intersection(*(set(r[tag]) for r in runs.values())))
        if not common:
            raise ValueError(f'No shared training steps for metric {tag}')
        steps = np.asarray(common)
        raw = np.array([[r[tag][step] for step in common] for r in runs.values()])
        if tag == 'rollout/success_rate':
            # SB3 typically logs training success as a fraction (0..1).
            if np.nanmax(raw) <= 1:
                raw = raw * 100
        curves = np.array([rolling_mean(y, args.smooth) for y in raw])
        mean = curves.mean(axis=0)
        sd = curves.std(axis=0, ddof=1)
        ax.plot(steps, mean, linewidth=2.5, color='#205C9B', label='Mean')
        ax.fill_between(steps, mean-sd, mean+sd, color='#205C9B', alpha=0.22,
                        linewidth=0, label=r'Mean $\pm$ SD')
        ax.set_xlabel(r'Training steps ($\times 10^3$)')
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, steps[-1])
        ax.set_xticks([0, 100000, 200000, 300000, 400000])
        ax.set_xticklabels(['0', '100', '200', '300', '400'])
        ax.grid(alpha=0.18, linewidth=0.8)
        # Cross-seed summary of the final logged measurement (not a held-out test).
        final = raw[:, -1]
        stats.append((tag, len(common), steps[-1], float(final.mean()),
                      float(final.std(ddof=1)), float(final.min()), float(final.max())))
        if tag == 'rollout/success_rate':
            ax.set_ylim(bottom=0)
    axes[0].legend(loc='best', frameon=False)
    fig.savefig(args.outdir/'teacher_training_stability.pdf', bbox_inches='tight')
    fig.savefig(args.outdir/'teacher_training_stability.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    with open(args.outdir/'final_logged_seed_statistics.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'n_logged_points', 'final_step', 'mean', 'sample_sd', 'min', 'max'])
        w.writerows(stats)
    with open(args.outdir/'per_seed_final_values.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed'] + [tag for tag, _ in TAGS])
        for seed, r in runs.items():
            row = [seed]
            for tag, _ in TAGS:
                final_step = max(r[tag])
                value = r[tag][final_step]
                if tag == 'rollout/success_rate' and value <= 1:
                    value *= 100
                row.append(value)
            w.writerow(row)
    for tag, npoints, final_step, mean, sd, minimum, maximum in stats:
        print(f'{tag}: final logged value at step {final_step}: '
              f'{mean:.3f} ± {sd:.3f} (across {len(runs)} seeds; min={minimum:.3f}, max={maximum:.3f})')
    print('Output:', args.outdir)

if __name__ == '__main__':
    main()

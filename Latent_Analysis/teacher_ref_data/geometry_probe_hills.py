"""Frozen linear geometry-proxy probes from ref_hills(2).npz.
Run: pip install numpy scikit-learn matplotlib
     python geometry_probe_hills.py
The clean targets are normalized sensor summaries, NOT metric ground truth.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error

DATA = next((p for p in [Path(__file__).with_name('ref_hills.npz'), Path(__file__).with_name('ref_hills(2).npz')] if p.exists()), Path(__file__).with_name('ref_hills.npz'))
OUT = Path(__file__).with_name('geometry_probe_results_updated')
OUT.mkdir(exist_ok=True)
d = np.load(DATA, allow_pickle=False)

# One row corresponds to the same simulator observation across all three models.
X = {'PPO-T* (clean)': d['teacher_z'],
     'JKN-DRL (corrupt)': d['jkn_z'],
     'PPO-S (corrupt)': d['student_z']}
names = d['stat_names'].tolist()
target_names = ['lidar_min', 'depth_std']
Y = d['clean_stats'][:, [names.index(t) for t in target_names]]
n = len(Y)
assert all(len(x) == n for x in X.values())
assert np.isfinite(Y).all() and all(np.isfinite(x).all() for x in X.values())

# Chronological holdout with a 10% unused buffer to reduce adjacent-frame leakage.
train = np.arange(0, int(.70*n))
test = np.arange(int(.80*n), n)
np.savez_compressed(OUT/'hills_probe_dataset.npz',
    teacher_z=X['PPO-T* (clean)'], jkn_z=X['JKN-DRL (corrupt)'],
    ppo_s_z=X['PPO-S (corrupt)'], clean_targets=Y,
    target_names=np.array(target_names), train_idx=train, test_idx=test)

rows = []
predictions = {}
for name, features in X.items():
    probe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    probe.fit(features[train], Y[train])  # same procedure for each frozen encoder
    predicted = probe.predict(features[test])
    predictions[name] = predicted
    for j, target in enumerate(target_names):
        rows.append([name, target,
                     round(r2_score(Y[test, j], predicted[:, j]), 4),
                     round(mean_absolute_error(Y[test, j], predicted[:, j]), 4),
                     len(train), len(test)])

with open(OUT/'geometry_probe_metrics.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['model','clean_target','R2_higher_better',
                     'MAE_lower_better','train_rows','test_rows'])
    writer.writerows(rows)

# Figure 1: R² and MAE side by side (separate scales, no overall title).
plt.rcParams.update({'font.size': 16, 'axes.labelsize': 17,
                     'xtick.labelsize': 15, 'ytick.labelsize': 15})
models = list(X)
labels = ['Minimum clean LiDAR\n(normalized)',
          'Clean depth standard deviation']
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), dpi=220)
xx = np.arange(len(target_names))
for ax, metric_idx, ylabel, max_y in [
        (axes[0], 2, r'Held-out $R^2$ (higher is better)', 1.0),
        (axes[1], 3, 'Held-out MAE (lower is better)', 0.33)]:
    scores = np.array([[next(r[metric_idx] for r in rows if r[0] == model and r[1] == target)
                        for target in target_names] for model in models])
    for i, model in enumerate(models):
        bars = ax.bar(xx + (i-1)*0.24, scores[i], 0.23, label=model)
        for bar in bars:
            ax.annotate(f'{bar.get_height():.3f}',
                        (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 4), textcoords='offset points',
                        ha='center', va='bottom', fontsize=15)
    ax.set_xticks(xx, labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max_y)
    ax.grid(axis='y', alpha=0.2)
    ax.set_axisbelow(True)
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, fontsize=16, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
fig.subplots_adjust(left=.065, right=.99, top=.86, bottom=.19, wspace=.23)
fig.savefig(OUT / 'geometry_probe_R2_MAE.png', dpi=240)
plt.close(fig)

# Figure 2: predicted-versus-reference scatter (no overall title).
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0), dpi=220)
rng = np.random.default_rng(7)
sel = rng.choice(len(test), min(1200, len(test)), replace=False)
for j, target in enumerate(target_names):
    truth = Y[test, j]
    for i, model in enumerate(models):
        ax = axes[j, i]
        prediction = predictions[model][:, j]
        lo, hi = min(truth.min(), prediction.min()), max(truth.max(), prediction.max())
        ax.scatter(truth[sel], prediction[sel], s=10, alpha=.24)
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1.4)
        ax.set_title(f'{model}\n$R^2$={r2_score(truth, prediction):.3f}; '
                     f'MAE={mean_absolute_error(truth, prediction):.3f}',
                     fontsize=17, pad=10)
        ax.set_xlabel('Clean reference (normalized)', fontsize=16)
        ax.set_ylabel('Predicted (normalized)', fontsize=16)
        ax.tick_params(labelsize=15)
        if i == 0:
            ax.annotate('Minimum LiDAR range' if j == 0 else 'Depth standard deviation',
                        xy=(-.36, .5), xycoords='axes fraction',
                        rotation=90, va='center', ha='center', fontsize=16)
fig.subplots_adjust(left=.09, right=.995, top=.89, bottom=.085,
                    wspace=.46, hspace=.50)
fig.savefig(OUT / 'geometry_probe_predictions.png', dpi=240)
plt.close(fig)

print('Saved', OUT)
for row in rows: print(*row[:4], sep=' | ')
print('LIMIT: clean lidar_min and depth_std are normalized sensor summaries, not terrain height/clearance in metres.')
print('LIMIT: episode IDs are missing, so this chronological split is not a verified held-out-episode split.')

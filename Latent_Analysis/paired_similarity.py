"""Offline paired teacher/JKN/PPO-S analysis. Run: python paired_similarity.py"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'paired_results'
OUT.mkdir(exist_ok=True)


def cka(x, y):
    x = x.astype(np.float64) - x.mean(axis=0)
    y = y.astype(np.float64) - y.mean(axis=0)
    return float(np.sum((x.T @ y)**2) /
                 np.sqrt(np.sum((x.T @ x)**2) * np.sum((y.T @ y)**2)))


def metrics(t, j, s):
    cos = np.sum(t*j, axis=1) / (np.linalg.norm(t, axis=1)*np.linalg.norm(j, axis=1) + 1e-12)
    return [cka(t, j), cka(t, s), float(np.mean(cos)),
            float(np.sqrt(np.sum((t-j)**2) / np.sum(t**2)))]


rows, probes, branches = [], [], []
for scene in ['open', 'hills']:
    with np.load(ROOT / 'teacher_ref_data' / f'ref_{scene}.npz') as data:
        t, j, s = (data[f'{model}_z'] for model in ['teacher', 'jkn', 'student'])
        depth_mae = data['clean_corrupt_absdiff'][:, 0]
        edges = np.quantile(depth_mae, [0, 1/3, 2/3, 1])
        for i, name in enumerate(['All', 'Low', 'Medium', 'High']):
            mask = np.ones(len(t), dtype=bool) if i == 0 else (
                (depth_mae >= edges[i-1]) &
                ((depth_mae <= edges[i]) if i == 3 else (depth_mae < edges[i])))
            a, b, cos, err = metrics(t[mask], j[mask], s[mask])
            rows.append(dict(Scene=scene, Severity=name, N=int(mask.sum()),
                             Depth_MAE=float(depth_mae[mask].mean()),
                             CKA_JKN=a, CKA_PPOS=b, CKA_gain=a-b,
                             Cosine_JKN=cos, NRMSE_JKN=err))
        # Clean-sensor geometric PROXIES, not independent Gazebo geometry truth.
        # Open-scene LiDAR minimum is constant, hence evaluate hills only.
        if scene == 'hills':
            for feature, label in [('fd', 'Depth'), ('fl', 'LiDAR'), ('fp', 'Proprioception')]:
                teacher = data[f'teacher_{feature}']
                branches.append(dict(Feature=label, CKA_JKN=cka(teacher, data[f'jkn_{feature}']),
                                     CKA_PPOS=cka(teacher, data[f'student_{feature}'])))
            cut = int(0.8 * len(t))  # chronological, not random frame split
            for col, target_name in [(3, 'clean_lidar_min'), (1, 'clean_depth_std')]:
                y = data['clean_stats'][:, col]
                for label, x in [('PPO-T*', t), ('JKN-DRL', j), ('PPO-S', s)]:
                    probe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
                    probe.fit(x[:cut], y[:cut])
                    probes.append(dict(Target=target_name, Model=label,
                                       Heldout_R2=float(r2_score(y[cut:], probe.predict(x[cut:])))))


def write_csv(path, data):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)


write_csv(OUT / 'paired_similarity.csv', rows)
write_csv(OUT / 'clean_sensor_probes.csv', probes)
write_csv(OUT / 'hills_branch_cka.csv', branches)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
for ax, scene in zip(axes, ['open', 'hills']):
    q = [r for r in rows if r['Scene'] == scene and r['Severity'] != 'All']
    for column, label in [('CKA_JKN', 'Teacher–JKN-DRL'), ('CKA_PPOS', 'Teacher–PPO-S')]:
        ax.plot([r['Severity'] for r in q], [r[column] for r in q], 'o-', label=label)
    ax.set(title=scene.capitalize(), xlabel='Depth corruption severity (within-scene terciles)', ylim=(0, 1.03))
    ax.grid(alpha=.25)
axes[0].set_ylabel('Linear CKA ↑')
axes[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 'cka_by_severity.png', dpi=220); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
for scene in ['open', 'hills']:
    q = [r for r in rows if r['Scene'] == scene and r['Severity'] != 'All']
    x = [r['Severity'] for r in q]
    axes[0].plot(x, [r['Cosine_JKN'] for r in q], 'o-', label=scene)
    axes[1].plot(x, [r['NRMSE_JKN'] for r in q], 'o-', label=scene)
axes[0].set(title='Paired teacher–JKN cosine ↑', ylabel='Mean cosine similarity', ylim=(0.97, 1.002))
axes[1].set(title='Paired teacher–JKN error ↓', ylabel='Relative latent RMSE')
for ax in axes:
    ax.set_xlabel('Depth corruption severity (within-scene terciles)')
    ax.grid(alpha=.25)
axes[0].legend()
fig.tight_layout(); fig.savefig(OUT / 'jkn_paired_alignment.png', dpi=220); plt.close(fig)

print('ALL-sample CKA and aligned JKN scores:')
for r in rows:
    if r['Severity'] == 'All':
        print(f"{r['Scene']:5} (N={r['N']:,}): CKA JKN={r['CKA_JKN']:.4f}, PPO-S={r['CKA_PPOS']:.4f}, "
              f"JKN cosine={r['Cosine_JKN']:.4f}, NRMSE={r['NRMSE_JKN']:.4f}")
print('Hills clean-sensor proxy R² (teacher / JKN / PPO-S):')
for target in ['clean_lidar_min', 'clean_depth_std']:
    print(target, [round(p['Heldout_R2'], 3) for p in probes if p['Target'] == target])
print('Saved to', OUT)

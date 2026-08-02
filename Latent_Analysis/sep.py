#!/usr/bin/env python3
"""
Z-only separability test for real reference data saved by collect_teacher_ref_strict.py.

This replaces the synthetic-data main.py workflow with real .npz reference files.
It follows the same input rule used during collection:
  - teacher_z is the teacher representation from clean observations
  - student_z is the PPO-student representation from paired corrupted observations
  - jkn_z is the JKN representation from paired corrupted observations

The script does NOT corrupt observations again. Corruption is already encoded in the
saved arrays produced by collect_teacher_ref_strict.py.

Default comparison:
  class 0 = open reference file
  class 1 = hills reference file

Example:
  python separability_ref_npz_z_main.py \
      --open teacher_ref_data/ref_open.npz \
      --hills teacher_ref_data/ref_hills.npz \
      --out-dir separability_results_z \
    --tsne
"""


import argparse
import os
import warnings
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.linalg import pinvh
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, silhouette_samples
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

plt.rcParams["font.size"] = 10
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["figure.dpi"] = 300

MODELS = OrderedDict([
    ("teacher", "PPO-T*"),
    ("student", "PPO-S"),
    ("jkn", "JKN-DRL"),
])

CLASS_NAMES = {0: "open", 1: "hills"}
FEATURE = "z"
FEATURE_LABEL = "fused z64"


def load_npz(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    if not hasattr(data, "files"):
        raise ValueError(f"Expected an .npz file from collect_teacher_ref_strict.py, got: {path}")
    return data


def scalar_from_npz(npz, key, default="NA"):
    if key not in npz.files:
        return default
    value = npz[key]
    if getattr(value, "shape", None) == ():
        return value.item()
    return value


def check_required_keys(data):
    missing = [f"{model}_{FEATURE}" for model in MODELS if f"{model}_{FEATURE}" not in data.files]
    if missing:
        raise KeyError(f"Missing keys in npz file: {missing}")


def balanced_indices(n_open, n_hills, seed=42, n=None):
    rng = np.random.default_rng(seed)
    m = min(n_open, n_hills) if n is None else min(int(n), n_open, n_hills)
    if m < 2:
        raise ValueError(f"Need at least 2 samples per class, got {m}.")
    i_open = rng.choice(n_open, m, replace=False)
    i_hills = rng.choice(n_hills, m, replace=False)
    return i_open, i_hills


def make_xy(open_npz, hills_npz, model, i_open, i_hills):
    """
    Build a two-class dataset from z features only:
      y=0 -> open
      y=1 -> hills

    Clean/corrupt rule is already encoded by the collector:
      teacher_z = clean observation teacher features
      student_z = corrupted observation PPO-student features
      jkn_z     = corrupted observation JKN features
    """
    key = f"{model}_{FEATURE}"
    x0 = np.asarray(open_npz[key][i_open], dtype=np.float32)
    x1 = np.asarray(hills_npz[key][i_hills], dtype=np.float32)
    X = np.vstack([x0, x1]).astype(np.float32)
    y = np.r_[np.zeros(len(x0), dtype=int), np.ones(len(x1), dtype=int)]
    return X, y


def standardize_for_descriptive_metrics(X):
    return StandardScaler().fit_transform(X.astype(np.float64))


def compute_fisher_score(X, y):
    """Average Fisher Discriminant Ratio across z dimensions."""
    classes = np.unique(y)
    mean_overall = np.mean(X, axis=0)
    within_var = np.zeros(X.shape[1], dtype=np.float64)
    between_var = np.zeros(X.shape[1], dtype=np.float64)

    for c in classes:
        Xc = X[y == c]
        if len(Xc) < 2:
            return np.nan
        mean_c = np.mean(Xc, axis=0)
        within_var += np.var(Xc, axis=0, ddof=1)
        between_var += len(Xc) * (mean_c - mean_overall) ** 2

    fdr_per_dim = between_var / (within_var + 1e-12)
    return float(np.mean(fdr_per_dim))


def compute_mahalanobis(X, y, eps=1e-6):
    """Mahalanobis distance between class means using Ledoit-Wolf pooled covariance."""
    X0 = X[y == 0]
    X1 = X[y == 1]
    if len(X0) < 2 or len(X1) < 2:
        return np.nan

    mean0 = np.mean(X0, axis=0)
    mean1 = np.mean(X1, axis=0)
    cov0 = LedoitWolf().fit(X0).covariance_
    cov1 = LedoitWolf().fit(X1).covariance_
    d = X.shape[1]
    cov0 = cov0 + eps * np.eye(d)
    cov1 = cov1 + eps * np.eye(d)
    pooled = (cov0 * (len(X0) - 1) + cov1 * (len(X1) - 1)) / (len(X) - 2)

    try:
        diff = mean0 - mean1
        inv_pooled = pinvh(pooled)
        dist2 = float(diff.T @ inv_pooled @ diff)
        return float(np.sqrt(max(dist2, 0.0)))
    except Exception:
        return np.nan


def compute_bhattacharyya_split(X, y, eps=1e-6):
    """
    Stable Bhattacharyya distance split into two interpretable terms.

    total = mean_term + covariance_term

    mean_term measures separation between the two class means under the average
    covariance. covariance_term measures the mismatch between the two class
    covariance shapes/volumes. The covariance term can dominate in 64D, so the
    split is safer than reporting only the total.
    """
    X0 = X[y == 0]
    X1 = X[y == 1]
    if len(X0) < 2 or len(X1) < 2:
        return np.nan, np.nan, np.nan

    mean0 = np.mean(X0, axis=0)
    mean1 = np.mean(X1, axis=0)
    diff = mean0 - mean1

    d = X.shape[1]
    cov0 = LedoitWolf().fit(X0).covariance_ + eps * np.eye(d)
    cov1 = LedoitWolf().fit(X1).covariance_ + eps * np.eye(d)
    cov_avg = 0.5 * (cov0 + cov1)

    try:
        inv_cov_avg = pinvh(cov_avg)
        mean_term = 0.125 * float(diff.T @ inv_cov_avg @ diff)

        sign_avg, logdet_avg = np.linalg.slogdet(cov_avg)
        sign0, logdet0 = np.linalg.slogdet(cov0)
        sign1, logdet1 = np.linalg.slogdet(cov1)
        if sign_avg <= 0 or sign0 <= 0 or sign1 <= 0:
            return np.nan, np.nan, np.nan

        covariance_term = 0.5 * (logdet_avg - 0.5 * (logdet0 + logdet1))
        total = mean_term + covariance_term
        return float(total), float(mean_term), float(covariance_term)
    except Exception:
        return np.nan, np.nan, np.nan


def compute_effective_rank(X, y):
    """
    Effective rank of between-class scatter.

    For two classes, this is expected to be near 1, because between-class scatter
    has rank at most C-1 = 1. It is kept only to match the original metric set.
    """
    classes = np.unique(y)
    mean_overall = np.mean(X, axis=0)
    S_b = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)

    for c in classes:
        Xc = X[y == c]
        mean_c = np.mean(Xc, axis=0)
        diff = mean_c - mean_overall
        S_b += len(Xc) * np.outer(diff, diff)

    eigenvalues = np.linalg.eigvalsh(S_b)
    eigenvalues = eigenvalues[eigenvalues > 1e-10]
    if len(eigenvalues) == 0:
        return 0.0

    probs = eigenvalues / np.sum(eigenvalues)
    entropy = -np.sum(probs * np.log(probs + 1e-12))
    return float(np.exp(entropy))


def n_splits_for_y(y, requested=5):
    n0 = int(np.sum(y == 0))
    n1 = int(np.sum(y == 1))
    return min(int(requested), n0, n1)


def compute_lda_metrics(X, y, folds=5, seed=42):
    """Cross-validated LDA accuracy and AUC. Scaling is fitted inside each fold."""
    nfold = n_splits_for_y(y, folds)
    if nfold < 2:
        return np.nan, np.nan, np.nan, np.nan

    cv = StratifiedKFold(n_splits=nfold, shuffle=True, random_state=seed)
    clf = make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )

    acc_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

    auc_scores = []
    for train_idx, test_idx in cv.split(X, y):
        clf.fit(X[train_idx], y[train_idx])
        scores = clf.decision_function(X[test_idx])
        try:
            auc_scores.append(roc_auc_score(y[test_idx], scores))
        except Exception:
            auc_scores.append(0.5)

    return (
        float(np.mean(acc_scores)),
        float(np.std(acc_scores)),
        float(np.mean(auc_scores)),
        float(np.std(auc_scores)),
    )


def compute_pca3_acc(X, y, folds=5, seed=42):
    """
    Cross-validated logistic-regression accuracy using only the first 3 PCA components.

    Scaling and PCA are fitted inside each CV training fold to avoid leakage.
    """
    nfold = n_splits_for_y(y, folds)
    if nfold < 2:
        return np.nan, np.nan

    cv = StratifiedKFold(n_splits=nfold, shuffle=True, random_state=seed)
    clf = make_pipeline(
        StandardScaler(),
        PCA(n_components=min(3, X.shape[1]), random_state=seed),
        LogisticRegression(max_iter=3000, class_weight="balanced"),
    )
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return float(np.mean(scores)), float(np.std(scores))


def compute_all_metrics(X, y, folds=5, seed=42):
    Xs = standardize_for_descriptive_metrics(X)
    bh_total, bh_mean, bh_cov = compute_bhattacharyya_split(Xs, y)
    acc_mean, acc_std, auc_mean, auc_std = compute_lda_metrics(X, y, folds=folds, seed=seed)
    pca3_mean, pca3_std = compute_pca3_acc(X, y, folds=folds, seed=seed)

    return {
        "Fisher Score": compute_fisher_score(Xs, y),
        "Mahalanobis": compute_mahalanobis(Xs, y),
        "Bhattacharyya Total": bh_total,
        "Bhattacharyya Mean Term": bh_mean,
        "Bhattacharyya Cov Term": bh_cov,
        "Effective Rank": compute_effective_rank(Xs, y),
        "LDA Accuracy Mean": acc_mean,
        "LDA Accuracy Std": acc_std,
        "LDA AUC Mean": auc_mean,
        "LDA AUC Std": auc_std,
        "PCA3Acc Mean": pca3_mean,
        "PCA3Acc Std": pca3_std,
    }


def format_mean_std(mean, std):
    if np.isnan(mean):
        return "nan"
    return f"{mean:.3f} ± {std:.3f}"


def sample_for_plot(X, y, max_per_class=1500, seed=42):
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        m = min(len(idx), int(max_per_class))
        keep.append(rng.choice(idx, m, replace=False))
    keep = np.concatenate(keep)
    rng.shuffle(keep)
    return X[keep], y[keep]


def add_class_scatter(ax, X2, y, point_size=18):
    ax.scatter(X2[y == 0, 0], X2[y == 0, 1], alpha=0.60, s=point_size, label=CLASS_NAMES[0])
    ax.scatter(X2[y == 1, 0], X2[y == 1, 1], alpha=0.60, s=point_size, label=CLASS_NAMES[1])


def save_pca_figure(datasets, results_df, out_dir, max_plot_per_class, seed):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, (model, label) in zip(axes, MODELS.items()):
        X, y = datasets[model]["X"], datasets[model]["y"]
        Xp, yp = sample_for_plot(X, y, max_plot_per_class, seed)
        Xp = StandardScaler().fit_transform(Xp)
        pca = PCA(n_components=2, random_state=seed)
        X2 = pca.fit_transform(Xp)
        add_class_scatter(ax, X2, yp)
        metric = results_df.loc[results_df["Model"] == model, "PCA3Acc Mean"].iloc[0]
        ax.set_title(
            f"{label}\nPCA3Acc={metric:.3f}; explained={pca.explained_variance_ratio_[0]:.2f},{pca.explained_variance_ratio_[1]:.2f}"
        )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    for ext in ["png", "eps"]:
        path = os.path.join(out_dir, f"fig_pca.{ext}")
        plt.savefig(path, format=ext if ext == "eps" else None, bbox_inches="tight", dpi=300)
    plt.close()


def save_lda_figure(datasets, out_dir, max_plot_per_class, seed):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, (model, label) in zip(axes, MODELS.items()):
        X, y = datasets[model]["X"], datasets[model]["y"]
        Xp, yp = sample_for_plot(X, y, max_plot_per_class, seed)
        clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=1))
        X_lda = clf.fit_transform(Xp, yp).ravel()
        ax.hist(X_lda[yp == 0], bins=30, alpha=0.60, density=True, label=CLASS_NAMES[0])
        ax.hist(X_lda[yp == 1], bins=30, alpha=0.60, density=True, label=CLASS_NAMES[1])
        ax.set_title(f"{label} - LDA projection")
        ax.set_xlabel("LDA component")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    for ext in ["png", "eps"]:
        path = os.path.join(out_dir, f"fig_lda.{ext}")
        plt.savefig(path, format=ext if ext == "eps" else None, bbox_inches="tight", dpi=300)
    plt.close()


def save_silhouette_figure(datasets, out_dir, max_plot_per_class, seed):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, (model, label) in zip(axes, MODELS.items()):
        X, y = datasets[model]["X"], datasets[model]["y"]
        Xp, yp = sample_for_plot(X, y, max_plot_per_class, seed)
        Xp = StandardScaler().fit_transform(Xp)
        X2 = PCA(n_components=2, random_state=seed).fit_transform(Xp)
        sil_vals = silhouette_samples(X2, yp)

        y_lower = 10
        for class_label in [0, 1]:
            class_sil = np.sort(sil_vals[yp == class_label])
            y_upper = y_lower + len(class_sil)
            ax.fill_betweenx(np.arange(y_lower, y_upper), 0, class_sil, alpha=0.70)
            ax.text(-0.08, y_lower + 0.5 * len(class_sil), CLASS_NAMES[class_label])
            y_lower = y_upper + 10

        ax.axvline(x=np.mean(sil_vals), linestyle="--")
        ax.set_title(f"{label}\nSilhouette={np.mean(sil_vals):.3f}")
        ax.set_xlabel("Silhouette coefficient")
        ax.set_ylabel("Sample index")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    for ext in ["png", "eps"]:
        path = os.path.join(out_dir, f"fig_sil.{ext}")
        plt.savefig(path, format=ext if ext == "eps" else None, bbox_inches="tight", dpi=300)
    plt.close()


def save_tsne_figure(datasets, out_dir, max_tsne_per_class, seed):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, (model, label) in zip(axes, MODELS.items()):
        X, y = datasets[model]["X"], datasets[model]["y"]
        Xp, yp = sample_for_plot(X, y, max_tsne_per_class, seed)
        Xp = StandardScaler().fit_transform(Xp)
        n_pca = min(20, Xp.shape[1], Xp.shape[0] - 1)
        Xp = PCA(n_components=n_pca, random_state=seed).fit_transform(Xp)
        perplexity = min(30, max(5, (len(Xp) - 1) // 3))
        X2 = TSNE(
            n_components=2,
            random_state=seed,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
        ).fit_transform(Xp)
        add_class_scatter(ax, X2, yp)
        ax.set_title(f"{label} - t-SNE")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    for ext in ["png", "eps"]:
        path = os.path.join(out_dir, f"fig_tse.{ext}")
        plt.savefig(path, format=ext if ext == "eps" else None, bbox_inches="tight", dpi=300)
    plt.close()


def save_latex_table(results_df, out_path):
    latex = []
    latex.append(r"\begin{table*}[htbp]")
    latex.append(r"\centering")
    latex.append(r"\caption{Class separability metrics for real teacher reference data using fused z features. Bhattacharyya distance is decomposed into mean-separation and covariance-shape terms.}")
    latex.append(r"\label{tab:ref_separability_z}")
    latex.append(r"\begin{tabular}{lcccccccc}")
    latex.append(r"\toprule")
    latex.append(r"Model & Fisher & Mahalanobis & Bhatt. Mean & Bhatt. Cov. & Eff. Rank & LDA Acc. & LDA AUC & PCA3Acc \\")
    latex.append(r"\midrule")

    for _, row in results_df.iterrows():
        latex.append(
            f"{row['Model Label']} & "
            f"{row['Fisher Score']:.3f} & "
            f"{row['Mahalanobis']:.3f} & "
            f"{row['Bhattacharyya Mean Term']:.3f} & "
            f"{row['Bhattacharyya Cov Term']:.3f} & "
            f"{row['Effective Rank']:.2f} & "
            f"{format_mean_std(row['LDA Accuracy Mean'], row['LDA Accuracy Std'])} & "
            f"{format_mean_std(row['LDA AUC Mean'], row['LDA AUC Std'])} & "
            f"{format_mean_std(row['PCA3Acc Mean'], row['PCA3Acc Std'])} \\\\" 
        )

    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table*}")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(latex) + "\n")


def print_reference_info(open_npz, hills_npz):
    print("\n" + "=" * 70)
    print("REFERENCE FILE INFO")
    print("=" * 70)
    for label, data in [("open", open_npz), ("hills", hills_npz)]:
        print(
            f"{label}: name={scalar_from_npz(data, 'name')}, "
            f"drive={scalar_from_npz(data, 'drive')}, "
            f"seconds={scalar_from_npz(data, 'seconds')}, "
            f"episodes={scalar_from_npz(data, 'episodes')}"
        )
        print(f"  note: {scalar_from_npz(data, 'note')}")

    drive_open = scalar_from_npz(open_npz, "drive")
    drive_hills = scalar_from_npz(hills_npz, "drive")
    if drive_open != drive_hills:
        print("\nWARNING: open and hills were collected with different drive policies.")
        print("The classifier may separate trajectory distribution, not only environment/representation.")


def run(open_npz, hills_npz, args):
    check_required_keys(open_npz)
    check_required_keys(hills_npz)

    n_open = len(open_npz[f"teacher_{FEATURE}"])
    n_hills = len(hills_npz[f"teacher_{FEATURE}"])
    i_open, i_hills = balanced_indices(n_open, n_hills, seed=args.seed, n=args.n)
    samples_per_class = len(i_open)

    datasets = OrderedDict()
    rows = []

    for model, label in MODELS.items():
        X, y = make_xy(open_npz, hills_npz, model, i_open, i_hills)
        datasets[model] = {"X": X, "y": y}
        metrics = compute_all_metrics(X, y, folds=args.folds, seed=args.seed)
        rows.append({
            "Feature": FEATURE,
            "Feature Label": FEATURE_LABEL,
            "Model": model,
            "Model Label": label,
            "Samples/Class": samples_per_class,
            "Dimensions": X.shape[1],
            **metrics,
        })

    results_df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)

    csv_path = os.path.join(args.out_dir, "separability_metrics_z.csv")
    tex_path = os.path.join(args.out_dir, "separability_table_z.tex")
    results_df.to_csv(csv_path, index=False)
    save_latex_table(results_df, tex_path)

    if not args.no_figures:
        save_pca_figure(datasets, results_df, args.out_dir, args.max_plot_per_class, args.seed)
        save_lda_figure(datasets, args.out_dir, args.max_plot_per_class, args.seed)
        save_silhouette_figure(datasets, args.out_dir, args.max_plot_per_class, args.seed)
        if args.tsne:
            save_tsne_figure(datasets, args.out_dir, args.max_tsne_per_class, args.seed)

    print("\n" + "=" * 70)
    print(f"RESULTS FOR FEATURE: {FEATURE} ({FEATURE_LABEL})")
    print("=" * 70)
    for _, row in results_df.iterrows():
        print(f"\n{row['Model Label']}")
        print(f"  Samples/class: {row['Samples/Class']} | Dimensions: {row['Dimensions']}")
        print(f"  Fisher Score:         {row['Fisher Score']:.4f}")
        print(f"  Mahalanobis:          {row['Mahalanobis']:.4f}")
        print(f"    Mean term:          {row['Bhattacharyya Mean Term']:.4f}")
        print(f"    Covariance term:    {row['Bhattacharyya Cov Term']:.4f}")
        print(f"  EffectiveRank:        {row['Effective Rank']:.4f}")
        print(f"  LDA Accuracy:         {format_mean_std(row['LDA Accuracy Mean'], row['LDA Accuracy Std'])}")
        print(f"  LDA AUC:              {format_mean_std(row['LDA AUC Mean'], row['LDA AUC Std'])}")
        print(f"  PCA3Acc:              {format_mean_std(row['PCA3Acc Mean'], row['PCA3Acc Std'])}")

    print(f"\nSaved CSV:   {csv_path}")
    print(f"Saved LaTeX: {tex_path}")
    if not args.no_figures:
        print(f"Saved z-only figures in: {args.out_dir}")

    return results_df


def parse_args():
    ap = argparse.ArgumentParser(
        description="Z-only separability metrics for collect_teacher_ref_strict.py .npz files"
    )
    ap.add_argument("--open", default="teacher_ref_data/ref_open.npz", help="Path to ref_open.npz")
    ap.add_argument("--hills", default="teacher_ref_data/ref_hills.npz", help="Path to ref_hills.npz")
    ap.add_argument("--out-dir", default="separability_results_z", help="Output directory")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for balancing and plotting samples")
    ap.add_argument("--n", type=int, default=None, help="Optional samples per class. Default uses min(len(open), len(hills)).")
    ap.add_argument("--folds", type=int, default=5, help="CV folds for LDA and PCA3Acc")
    ap.add_argument("--max-plot-per-class", type=int, default=1500, help="Max samples per class used in plots/silhouette only")
    ap.add_argument("--tsne", action="store_true", help="Also save t-SNE figures. Can be slow.")
    ap.add_argument("--max-tsne-per-class", type=int, default=750, help="Max samples per class for t-SNE only")
    ap.add_argument("--no-figures", action="store_true", help="Only compute metrics and tables")
    return ap.parse_args()


def main():
    args = parse_args()
    open_npz = load_npz(args.open)
    hills_npz = load_npz(args.hills)
    print_reference_info(open_npz, hills_npz)
    run(open_npz, hills_npz, args)


if __name__ == "__main__":
    main()

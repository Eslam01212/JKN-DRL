import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.spatial.distance import mahalanobis
from scipy.linalg import pinv
import seaborn as sns
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

# Set style for publication
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 300


# ============================================
# 1. GENERATE THREE SYNTHETIC DATASETS
# ============================================

def generate_dataset(n_samples=200, dim=64, separation='low'):
    """Generate 64D two-class dataset with controlled separability"""
    np.random.seed(42)
    n_half = n_samples // 2

    # Base mean and covariance
    mean_base = np.zeros(dim)
    cov = np.eye(dim) * 0.5

    # Add correlated structure to make it realistic
    for i in range(dim - 1):
        cov[i, i + 1] = 0.3
        cov[i + 1, i] = 0.3

    # Different class means based on separation level
    if separation == 'low':
        shift = 0.3
        noise_scale = 1.0
    elif separation == 'medium':
        shift = 0.8
        noise_scale = 0.8
    else:  # high
        shift = 1.8
        noise_scale = 0.5

    # Class 0
    mean0 = mean_base.copy()
    mean0[:10] = shift * np.random.randn(10) * 0.5

    # Class 1 (shifted in different dimensions)
    mean1 = mean_base.copy()
    mean1[10:20] = shift * np.random.randn(10) * 0.5 + shift * 0.8

    # Generate data
    X0 = np.random.multivariate_normal(mean0, cov * noise_scale, n_half)
    X1 = np.random.multivariate_normal(mean1, cov * noise_scale, n_half)

    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(n_half), np.ones(n_half)])

    # Shuffle
    idx = np.random.permutation(n_samples)
    return X[idx], y[idx]


# Generate datasets
datasets = {}
for sep in ['low', 'medium', 'high']:
    X, y = generate_dataset(separation=sep)
    datasets[sep] = {'X': X, 'y': y}


# ============================================
# 2. SEPARABILITY METRICS
# ============================================

def compute_fisher_score(X, y):
    """Compute average Fisher Discriminant Ratio across dimensions"""
    classes = np.unique(y)
    mean_overall = np.mean(X, axis=0)
    within_var = 0
    between_var = 0

    for c in classes:
        Xc = X[y == c]
        mean_c = np.mean(Xc, axis=0)
        within_var += np.sum((Xc - mean_c) ** 2) / (len(Xc) - 1)
        between_var += len(Xc) * (mean_c - mean_overall) ** 2

    # Average FDR per dimension
    fdr_per_dim = between_var / (within_var + 1e-10)
    return np.mean(fdr_per_dim)


def compute_mahalanobis(X, y):
    """Compute Mahalanobis distance between class means"""
    X0 = X[y == 0]
    X1 = X[y == 1]
    mean0 = np.mean(X0, axis=0)
    mean1 = np.mean(X1, axis=0)

    # Pooled covariance
    cov0 = np.cov(X0.T)
    cov1 = np.cov(X1.T)
    pooled_cov = (cov0 * (len(X0) - 1) + cov1 * (len(X1) - 1)) / (len(X) - 2)

    try:
        inv_cov = pinv(pooled_cov)
        dist = mahalanobis(mean0, mean1, inv_cov)
        return dist
    except:
        return np.nan


def compute_classification_metrics(X, y):
    """Compute accuracy and AUC using LDA with cross-validation"""
    lda = LinearDiscriminantAnalysis()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Cross-validated accuracy
    acc_scores = cross_val_score(lda, X, y, cv=cv, scoring='accuracy')
    acc_mean = np.mean(acc_scores)
    acc_std = np.std(acc_scores)

    # AUC with cross-validation
    auc_scores = []
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        lda.fit(X_train, y_train)
        y_pred_proba = lda.decision_function(X_test)
        try:
            auc = roc_auc_score(y_test, y_pred_proba)
            auc_scores.append(auc)
        except:
            auc_scores.append(0.5)

    auc_mean = np.mean(auc_scores)
    auc_std = np.std(auc_scores)

    return acc_mean, acc_std, auc_mean, auc_std


def compute_bhattacharyya(X, y):
    """Compute Bhattacharyya distance"""
    X0 = X[y == 0]
    X1 = X[y == 1]
    mean0 = np.mean(X0, axis=0)
    mean1 = np.mean(X1, axis=0)
    cov0 = np.cov(X0.T)
    cov1 = np.cov(X1.T)

    # Average covariance
    cov_avg = (cov0 + cov1) / 2

    try:
        inv_cov_avg = pinv(cov_avg)
        # Bhattacharyya distance
        diff = mean0 - mean1
        mahal = np.sqrt(diff @ inv_cov_avg @ diff)
        # For multivariate normal: (1/8)*mahalanobis² + (1/2)*log(det(cov_avg)/sqrt(det(cov0)*det(cov1)))
        term1 = 0.125 * mahal ** 2
        term2 = 0.5 * np.log(np.linalg.det(cov_avg) / np.sqrt(np.linalg.det(cov0) * np.linalg.det(cov1) + 1e-10))
        return term1 + term2
    except:
        return np.nan


def compute_effective_rank(X, y):
    """Compute effective rank of between-class scatter"""
    classes = np.unique(y)
    mean_overall = np.mean(X, axis=0)
    S_b = np.zeros((X.shape[1], X.shape[1]))

    for c in classes:
        Xc = X[y == c]
        mean_c = np.mean(Xc, axis=0)
        diff = mean_c - mean_overall
        S_b += len(Xc) * np.outer(diff, diff)

    eigenvalues = np.linalg.eigvalsh(S_b)
    eigenvalues = eigenvalues[eigenvalues > 1e-10]

    if len(eigenvalues) == 0:
        return 0

    # Effective rank using entropy
    probs = eigenvalues / np.sum(eigenvalues)
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    return np.exp(entropy)


# ============================================
# 3. COMPUTE ALL METRICS
# ============================================

results = {}
for sep, data in datasets.items():
    X, y = data['X'], data['y']

    metrics = {}
    metrics['Fisher Score'] = compute_fisher_score(X, y)
    metrics['Mahalanobis'] = compute_mahalanobis(X, y)
    metrics['Bhattacharyya'] = compute_bhattacharyya(X, y)
    metrics['Effective Rank'] = compute_effective_rank(X, y)

    acc_mean, acc_std, auc_mean, auc_std = compute_classification_metrics(X, y)
    metrics['Accuracy'] = f"{acc_mean:.3f} ± {acc_std:.3f}"
    metrics['AUC'] = f"{auc_mean:.3f} ± {auc_std:.3f}"

    results[sep] = metrics

# ============================================
# 4. GENERATE LATEX TABLE
# ============================================

latex_table = r"""
\begin{table}[htbp]
\centering
\caption{Class separability metrics for 64D synthetic datasets}
\label{tab:separability}
\begin{tabular}{lcccccc}
\toprule
Dataset & Fisher Score & Mahalanobis & Bhattacharyya & Effective Rank & Accuracy & AUC \\
\midrule
"""

for sep in ['low', 'medium', 'high']:
    m = results[sep]
    row = f"{sep.capitalize()} & "
    row += f"{m['Fisher Score']:.3f} & "
    row += f"{m['Mahalanobis']:.1f} & "
    row += f"{m['Bhattacharyya']:.3f} & "
    row += f"{m['Effective Rank']:.2f} & "
    row += f"{m['Accuracy']} & "
    row += f"{m['AUC']} \\\\"
    latex_table += row + "\n"

latex_table += r"""
\bottomrule
\end{tabular}
\end{table}
"""

print("\n" + "=" * 60)
print("LATEX TABLE (copy this into your paper):")
print("=" * 60)
print(latex_table)

# Also save to file
with open('separability_table.tex', 'w') as f:
    f.write(latex_table)


# ============================================
# 5. VISUALIZATIONS (EPS format)
# ============================================

def create_visualizations(datasets):
    """Create and save all visualizations as EPS"""

    # Figure 1: PCA projections
    fig1, axes1 = plt.subplots(1, 3, figsize=(12, 4))
    for idx, (sep, data) in enumerate(datasets.items()):
        X, y = data['X'], data['y']

        # PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)

        ax = axes1[idx]
        scatter = ax.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1],
                             c='blue', alpha=0.6, s=30, label='Class 0')
        scatter = ax.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1],
                             c='red', alpha=0.6, s=30, label='Class 1')
        ax.set_title(
            f'{sep.capitalize()} Separation\n(Explained: {pca.explained_variance_ratio_[0]:.2f}, {pca.explained_variance_ratio_[1]:.2f})')
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('pca_projections.eps', format='eps', bbox_inches='tight', dpi=300)
    plt.savefig('pca_projections.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: pca_projections.eps")

    # Figure 2: LDA projections (1D histograms)
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4))
    for idx, (sep, data) in enumerate(datasets.items()):
        X, y = data['X'], data['y']

        # LDA projection
        lda = LinearDiscriminantAnalysis(n_components=1)
        X_lda = lda.fit_transform(X, y).flatten()

        ax = axes2[idx]
        ax.hist(X_lda[y == 0], bins=20, alpha=0.6, color='blue', label='Class 0', density=True)
        ax.hist(X_lda[y == 1], bins=20, alpha=0.6, color='red', label='Class 1', density=True)
        ax.set_title(f'{sep.capitalize()} Separation (LDA)')
        ax.set_xlabel('LDA Component')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lda_projections.eps', format='eps', bbox_inches='tight', dpi=300)
    plt.savefig('lda_projections.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: lda_projections.eps")

    # Figure 3: t-SNE projections
    fig3, axes3 = plt.subplots(1, 3, figsize=(12, 4))
    for idx, (sep, data) in enumerate(datasets.items()):
        X, y = data['X'], data['y']

        # PCA first to 20D for speed
        pca = PCA(n_components=20)
        X_pca = pca.fit_transform(X)

        # t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_tsne = tsne.fit_transform(X_pca)

        ax = axes3[idx]
        ax.scatter(X_tsne[y == 0, 0], X_tsne[y == 0, 1],
                   c='blue', alpha=0.6, s=30, label='Class 0')
        ax.scatter(X_tsne[y == 1, 0], X_tsne[y == 1, 1],
                   c='red', alpha=0.6, s=30, label='Class 1')
        ax.set_title(f'{sep.capitalize()} Separation (t-SNE)')
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('tsne_projections.eps', format='eps', bbox_inches='tight', dpi=300)
    plt.savefig('tsne_projections.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: tsne_projections.eps")

    # Figure 4: Feature importance (Top 10 FDR)
    fig4, axes4 = plt.subplots(1, 3, figsize=(12, 4))
    for idx, (sep, data) in enumerate(datasets.items()):
        X, y = data['X'], data['y']

        # Compute FDR per feature
        fdr_per_dim = []
        for dim in range(X.shape[1]):
            X_dim = X[:, dim]
            mean0 = np.mean(X_dim[y == 0])
            mean1 = np.mean(X_dim[y == 1])
            var0 = np.var(X_dim[y == 0])
            var1 = np.var(X_dim[y == 1])
            fdr = (mean0 - mean1) ** 2 / (var0 + var1 + 1e-10)
            fdr_per_dim.append(fdr)

        fdr_per_dim = np.array(fdr_per_dim)
        top_indices = np.argsort(fdr_per_dim)[-10:]
        top_values = fdr_per_dim[top_indices]

        ax = axes4[idx]
        ax.barh(np.arange(len(top_indices)), top_values, color='green', alpha=0.7)
        ax.set_yticks(np.arange(len(top_indices)))
        ax.set_yticklabels([f'Dim {i}' for i in top_indices])
        ax.set_title(f'{sep.capitalize()} - Top 10 Features by FDR')
        ax.set_xlabel('Fisher Discriminant Ratio')
        ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig('feature_importance.eps', format='eps', bbox_inches='tight', dpi=300)
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: feature_importance.eps")

    # Figure 5: Silhouette plots
    from sklearn.metrics import silhouette_samples

    fig5, axes5 = plt.subplots(1, 3, figsize=(12, 4))
    for idx, (sep, data) in enumerate(datasets.items()):
        X, y = data['X'], data['y']

        # PCA to 2D for silhouette
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)

        silhouette_vals = silhouette_samples(X_2d, y)

        ax = axes5[idx]
        y_lower = 10
        for class_label in [0, 1]:
            class_sil = silhouette_vals[y == class_label]
            class_sil.sort()
            size_cluster = len(class_sil)
            y_upper = y_lower + size_cluster

            color = 'blue' if class_label == 0 else 'red'
            ax.fill_betweenx(np.arange(y_lower, y_upper), 0, class_sil,
                             facecolor=color, alpha=0.7)
            ax.text(-0.05, y_lower + 0.5 * size_cluster, str(class_label))
            y_lower = y_upper + 10

        ax.axvline(x=np.mean(silhouette_vals), color="black", linestyle="--")
        ax.set_title(f'{sep.capitalize()} - Silhouette Score: {np.mean(silhouette_vals):.3f}')
        ax.set_xlabel('Silhouette Coefficient')
        ax.set_ylabel('Sample Index')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('silhouette_plots.eps', format='eps', bbox_inches='tight', dpi=300)
    plt.savefig('silhouette_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: silhouette_plots.eps")


# Generate all visualizations
print("\n" + "=" * 60)
print("GENERATING VISUALIZATIONS...")
print("=" * 60)
create_visualizations(datasets)

# ============================================
# 6. SUMMARY STATISTICS
# ============================================

print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
for sep in ['low', 'medium', 'high']:
    X = datasets[sep]['X']
    y = datasets[sep]['y']
    print(f"\n{sep.upper()} SEPARATION:")
    print(f"  Samples: {len(X)} (Class0: {sum(y == 0)}, Class1: {sum(y == 1)})")
    print(f"  Dimensions: {X.shape[1]}")
    print(f"  Fisher Score: {results[sep]['Fisher Score']:.3f}")
    print(f"  Mahalanobis: {results[sep]['Mahalanobis']:.1f}")
    print(f"  Accuracy: {results[sep]['Accuracy']}")
    print(f"  AUC: {results[sep]['AUC']}")

print("\n" + "=" * 60)
print("✓ All EPS figures saved successfully!")
print("✓ LaTeX table saved to: separability_table.tex")
print("=" * 60)
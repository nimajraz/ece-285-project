"""
Evaluation metrics for comparing real and generated load trajectories.
Includes distributional, temporal, and diversity metrics.
Supports per-regime conditional evaluation.
"""
import numpy as np
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


def compute_mmd(X, Y, bandwidth=None):
    """
    Maximum Mean Discrepancy (MMD^2) with Gaussian RBF kernel.
    Bandwidth selected by median heuristic if not provided.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    if bandwidth is None:
        XY = np.vstack([X[:min(500, len(X))], Y[:min(500, len(Y))]])
        dists = cdist(XY, XY, metric='sqeuclidean')
        bandwidth = np.median(dists[dists > 0])
        if bandwidth == 0:
            bandwidth = 1.0

    gamma = 1.0 / (2.0 * bandwidth)
    K_XX = np.exp(-gamma * cdist(X, X, metric='sqeuclidean'))
    K_YY = np.exp(-gamma * cdist(Y, Y, metric='sqeuclidean'))
    K_XY = np.exp(-gamma * cdist(X, Y, metric='sqeuclidean'))

    n, m = len(X), len(Y)
    mmd = ((K_XX.sum() - np.trace(K_XX)) / (n * (n - 1))
           + (K_YY.sum() - np.trace(K_YY)) / (m * (m - 1))
           - 2 * K_XY.mean())
    return max(mmd, 0.0)


def compute_wasserstein(X, Y):
    """Wasserstein-1 distance between marginal distributions."""
    return wasserstein_distance(X.flatten(), Y.flatten())


def compute_autocorrelation(trajectories, max_lag=None):
    """Average autocorrelation function over trajectories."""
    N, T = trajectories.shape
    if max_lag is None:
        max_lag = T // 2
    acf = np.zeros(max_lag)
    mu = trajectories.mean(axis=1, keepdims=True)
    var = np.var(trajectories, axis=1)
    var = np.where(var == 0, 1e-8, var)
    for lag in range(max_lag):
        x1 = trajectories[:, :T - lag] - mu
        x2 = trajectories[:, lag:] - mu
        corr = np.mean(x1 * x2, axis=1) / var
        acf[lag] = np.mean(corr)
    return acf


def compute_autocorrelation_error(X, Y, max_lag=None):
    """MAE between autocorrelation functions."""
    acf_real = compute_autocorrelation(X, max_lag)
    acf_gen = compute_autocorrelation(Y, max_lag)
    return np.mean(np.abs(acf_real - acf_gen))


def compute_daily_profile_rmse(X, Y):
    """RMSE between average daily load profiles."""
    return np.sqrt(np.mean((X.mean(axis=0) - Y.mean(axis=0)) ** 2))


def compute_intra_class_variance_ratio(X_real, X_gen, ctx_real, ctx_gen):
    """
    Compare intra-class variance between real and generated data.
    Uses categorical context columns for class definition.
    """
    unique_classes = set(map(tuple, ctx_real))
    ratios = []
    for cls in unique_classes:
        mask_r = np.all(ctx_real == cls, axis=1)
        mask_g = np.all(ctx_gen == cls, axis=1)
        if mask_r.sum() < 2 or mask_g.sum() < 2:
            continue
        vr = np.var(X_real[mask_r])
        vg = np.var(X_gen[mask_g])
        if vr > 1e-8:
            ratios.append(vg / vr)
        elif vg > 1e-8:
            ratios.append(float('inf'))
        else:
            ratios.append(1.0)
    return np.mean(ratios) if ratios else 0.0


def compute_coverage(X_real, X_gen, n_clusters=10):
    """Fraction of real data clusters represented in generated set."""
    n_clusters = min(n_clusters, len(X_real) // 2, len(X_gen) // 2)
    if n_clusters < 2:
        return 1.0
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(X_real)
    gen_labels = kmeans.predict(X_gen)
    return len(set(gen_labels)) / n_clusters


def evaluate_all(X_real, X_gen, cat_ctx_real=None, cat_ctx_gen=None,
                 verbose=True):
    """
    Run all evaluation metrics.

    Returns:
        metrics: dict of metric values
    """
    metrics = {}

    if verbose:
        print("Computing MMD...")
    metrics['mmd'] = compute_mmd(X_real, X_gen)

    if verbose:
        print("Computing Wasserstein distance...")
    metrics['wasserstein'] = compute_wasserstein(X_real, X_gen)

    if verbose:
        print("Computing autocorrelation error...")
    metrics['acf_error'] = compute_autocorrelation_error(X_real, X_gen)

    if verbose:
        print("Computing daily profile RMSE...")
    metrics['profile_rmse'] = compute_daily_profile_rmse(X_real, X_gen)

    if verbose:
        print("Computing coverage...")
    metrics['coverage'] = compute_coverage(X_real, X_gen)

    if cat_ctx_real is not None and cat_ctx_gen is not None:
        if verbose:
            print("Computing variance ratio...")
        # Use day_type and season columns (0, 1) for class definition
        metrics['variance_ratio'] = compute_intra_class_variance_ratio(
            X_real, X_gen, cat_ctx_real[:, :2], cat_ctx_gen[:, :2]
        )

    if verbose:
        print("\n=== Evaluation Results ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.6f}")

    return metrics


def evaluate_per_regime(X_real, X_gen, cat_ctx_real, cat_ctx_gen,
                        regime_column=1, regime_names=None):
    """
    Evaluate metrics separately per context regime (e.g., per season).

    Args:
        regime_column: column index in cat_ctx for grouping (1=season)
        regime_names: dict mapping regime value -> name

    Returns:
        regime_metrics: dict mapping regime_name -> metrics dict
    """
    if regime_names is None:
        regime_names = {1: "winter", 2: "spring", 3: "summer", 4: "fall"}

    regime_metrics = {}
    unique_regimes = np.unique(cat_ctx_real[:, regime_column])

    for regime_val in unique_regimes:
        mask_r = cat_ctx_real[:, regime_column] == regime_val
        mask_g = cat_ctx_gen[:, regime_column] == regime_val

        if mask_r.sum() < 10 or mask_g.sum() < 10:
            continue

        name = regime_names.get(regime_val, str(regime_val))
        print(f"\n--- Regime: {name} (n_real={mask_r.sum()}, n_gen={mask_g.sum()}) ---")
        regime_metrics[name] = evaluate_all(
            X_real[mask_r], X_gen[mask_g], verbose=False
        )
        for k, v in regime_metrics[name].items():
            print(f"  {k}: {v:.6f}")

    return regime_metrics

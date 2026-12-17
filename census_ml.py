"""census_ml.py - our own linear regression and KMeans (adapted from the class notebooks).

Only numpy is used here. scikit-learn appears only in test_census_ml.py, to check us.

Linear regression: normal equation  w = (XᵀX)⁻¹ Xᵀy  with a column of 1s for the intercept
(solved with np.linalg.lstsq, which is the same equation but stable when XᵀX is close to singular).
KMeans: random initial centroids taken from the data, assign → update until the centroids move
less than tol or max_iter is reached, repeated n_init times, the lowest inertia wins.
"""
import numpy as np


# ----------------------------------------------------------------------------- helpers
def _as_2d(X):
    X = np.asarray(X, dtype=float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


# ----------------------------------------------------------------------------- linear regression
def train_test_split(X, y, test_size=0.2, seed=42):
    """Shuffle the row indices with a fixed seed, keep the last test_size share for the test set.
    Returns X_train, X_test, y_train, y_test."""
    X = _as_2d(X)
    y = np.asarray(y, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = max(1, int(round(n * test_size)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def fit_linear_regression(X, y):
    """Normal equation. Returns intercept (float) and coefs (1-D array), in the units of X and y."""
    X = _as_2d(X)
    y = np.asarray(y, dtype=float)
    Xb = np.column_stack([np.ones(len(X)), X])           # add the bias column
    # w = (XbᵀXb)⁻¹ Xbᵀ y   — lstsq solves exactly this least-squares problem
    w, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return float(w[0]), w[1:]


def predict(X, intercept, coefs):
    return intercept + _as_2d(X) @ np.asarray(coefs, dtype=float)


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ----------------------------------------------------------------------------- KMeans
def zscore(X):
    """Scale every column to mean 0, std 1. Returns X_scaled, means, stds."""
    X = _as_2d(X)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)                 # constant column: avoid /0
    return (X - means) / stds, means, stds


def _kmeans_once(X, k, rng, max_iter, tol):
    # 1. random initial centroids: k distinct rows of the data
    centroids = X[rng.choice(len(X), size=k, replace=False)].copy()
    for _ in range(max_iter):
        # 2. assign every point to its nearest centroid
        d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        # 3. update: each centroid becomes the mean of its points
        new = centroids.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members):
                new[j] = members.mean(axis=0)
            else:                                         # empty cluster: restart it on the farthest point
                new[j] = X[d2.min(axis=1).argmax()]
        shift = np.sqrt(((new - centroids) ** 2).sum(axis=1)).max()
        centroids = new
        if shift < tol:                                   # 4. stop when the centroids barely move
            break
    d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    inertia = float(d2[np.arange(len(X)), labels].sum())
    return labels, centroids, inertia


def kmeans(X, k, seed=42, n_init=10, max_iter=300, tol=1e-4):
    """Run KMeans n_init times from different random starts and keep the lowest inertia.
    X should already be scaled (zscore). Returns labels, centroids, inertia."""
    X = _as_2d(X)
    if not 1 <= k <= len(X):
        raise ValueError(f"k must be between 1 and {len(X)}")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        result = _kmeans_once(X, k, rng, max_iter, tol)
        if best is None or result[2] < best[2]:
            best = result
    labels, centroids, inertia = best
    # renumber clusters by size (largest = 0) so the numbers are stable between runs
    order = np.argsort(-np.bincount(labels, minlength=k), kind="stable")
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return remap[labels], centroids[order], inertia


def elbow(X, ks=range(2, 9), seed=42):
    """Inertia for each k. Returns {k: inertia}."""
    return {int(k): kmeans(X, int(k), seed=seed)[2] for k in ks}


def pick_elbow(inertia_by_k):
    """Our elbow rule (question M4), the "knee" rule:
    1. scale k and inertia to 0-1,
    2. draw a straight line from the first point (k=2) to the last point (k=8),
    3. pick the k whose point lies farthest below that line.
    That is where the curve bends most: before it, each new cluster removes a lot of
    inertia; after it, each new cluster removes about the same small amount."""
    ks = np.array(sorted(inertia_by_k), dtype=float)
    ys = np.array([inertia_by_k[int(k)] for k in ks], dtype=float)
    if len(ks) < 3:
        return int(ks[0])
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (ys - ys.min()) / (ys.max() - ys.min() or 1.0)
    line = 1.0 - x                       # the chord from (0, 1) to (1, 0)
    return int(ks[np.argmax(line - y)])

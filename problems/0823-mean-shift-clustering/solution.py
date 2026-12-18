import numpy as np

def mean_shift(X, bandwidth, max_iter=300, tol=1e-3):
    """
    Cluster points using Mean Shift with a flat kernel.

    Args:
        X: array-like of shape (n_samples, n_features)
        bandwidth: float, neighborhood radius
        max_iter: int, maximum iterations per point
        tol: float, convergence tolerance on shift step

    Returns:
        list of int cluster labels of length n_samples
    """

    X = np.asarray(X, dtype=float)
    n = len(X)
    if n == 0:
        return []
    # 1. Shifting: converge each point to its local mode
    shifted = X.copy()
    for i in range(n):
        pos = shifted[i]
        for _ in range(max_iter):
            dists = np.linalg.norm(X - pos, axis=1)
            new_pos = X[dists <= bandwidth].mean(axis=0)
            if np.linalg.norm(new_pos - pos) < tol:
                pos = new_pos
                break
            pos = new_pos
        shifted[i] = pos

    # 2. Labelling: group converged points within bandwidth of existing centers
    centers = []
    labels = []
    for pos in shifted:
        for cid, center in enumerate(centers):
            if np.linalg.norm(pos - center) <= bandwidth:
                labels.append(cid)
                break
        else:
            labels.append(len(centers))
            centers.append(pos)

    return labels

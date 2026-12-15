import numpy as np
from collections import deque

def dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """
    Implement DBSCAN clustering algorithm.
    
    Parameters:
    - X: 2D numpy array of shape (n_samples, n_features)
    - eps: Maximum distance between two samples to be considered neighbors
    - min_samples: Minimum number of samples in a neighborhood for a core point
    
    Returns:
    - labels: 1D numpy array of cluster labels (-1 for noise points)
    """
    n = len(X)
    # Pairwise Euclidean distance matrix & boolean adjacency (distance <= eps)
    dists = np.linalg.norm(X[:, None] - X[None, :], axis=-1)
    adj = dists <= eps
    is_core = adj.sum(axis=-1) >= min_samples


    labels = np.full(n, -1, dtype=int)
    cluster_id = 0

    for i in range(n):
        # Start a new cluster only from an unvisited core point
        if not is_core[i] or labels[i] != -1:
            continue

        labels[i] = cluster_id
        queue = deque([i])

        while queue:
            curr = queue.popleft()
            for nb in np.where(adj[curr])[0]:
                if labels[nb] == -1:
                    labels[nb] = cluster_id
                    if is_core[nb]:
                        queue.append(nb)

        cluster_id += 1

    return labels
    
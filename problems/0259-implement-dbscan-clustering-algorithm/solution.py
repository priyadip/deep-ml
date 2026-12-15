import torch
from collections import deque

def dbscan(X: torch.Tensor, eps: float, min_samples: int) -> torch.Tensor:
    """
    Implement DBSCAN clustering algorithm.
    
    Parameters:
    - X: 2D torch tensor of shape (n_samples, n_features)
    - eps: Maximum distance between two samples to be considered neighbors
    - min_samples: Minimum number of samples in a neighborhood for a core point
    
    Returns:
    - labels: 1D torch tensor of cluster labels (-1 for noise points)
    """
    n = X.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=X.device)

    # Pairwise Euclidean distance matrix & boolean adjacency (distance <= eps)
    dists = torch.cdist(X, X, p=2)
    adj = dists <= eps
    is_core = adj.sum(dim=1) >= min_samples

    labels = torch.full((n,), -1, dtype=torch.long, device=X.device)
    cluster_id = 0

    for i in range(n):
        if not is_core[i] or labels[i] != -1:
            continue

        labels[i] = cluster_id
        queue = deque([i])

        while queue:
            curr = queue.popleft()
            for nb in torch.where(adj[curr])[0].tolist():
                if labels[nb] == -1:
                    labels[nb] = cluster_id
                    if is_core[nb]:
                        queue.append(nb)

        cluster_id += 1

    return labels
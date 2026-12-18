import torch

"""deque (pronounced "deck", short for double-ended queue) from Python's built-in collections module is a list-like container optimized for $O(1)$ (constant-time) insertions and removals from both ends."""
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
        return torch.empty(0, dtype=torch.long, device = X.device) #it is an empty 1D tensor of length 0 (tensor([], dtype=torch.int64))
    
    dist = torch.cdist(X,X,p=2) #d_p(x, y) = (sum_{k=1}^{d}|x_k-y_k|^p) ^ (1/p)
    adj = dist <= eps
    is_core = adj.sum(dim=-1)>=min_samples

    labels = torch.full((n,), -1, dtype=torch.long, device=X.device)
    cluster_id = 0

    for i in range(n):
        if labels[i] != -1 or not is_core[i]:
            continue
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




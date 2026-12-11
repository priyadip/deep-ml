import numpy as np

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Calculate the Silhouette Score for clustering evaluation.
    
    X: shape (n_samples, n_features) - data points
    labels: shape (n_samples,) - cluster label for each point
    
    Returns: silhouette score (float between -1 and 1)
    """
    unique = np.unique(labels)
    if len(unique) <= 1 or len(unique) == len(X):
        return 0.0

    dist = np.linalg.norm(X[:, None] - X[None, :], axis=-1) #(n,d) -> (n,n)
    #(n,1,d) - (1,n,d) -> (n,n,d)
    scores = []

    for i, lbl in enumerate(labels):
        same = (labels == lbl)
        if same.sum() == 1:
            scores.append(0.0)
            continue

        same[i] = False
        a = dist[i, same].mean() #same becomes filter here
        b = min(dist[i, labels == o].mean() for o in unique if o != lbl)
        scores.append((b - a) / max(a, b))

    return round(float(np.mean(scores)), 4)
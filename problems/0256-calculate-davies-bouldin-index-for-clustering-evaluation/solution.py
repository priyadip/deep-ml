import numpy as np

def davies_bouldin_index(X, labels):
    """
    Calculate the Davies-Bouldin Index for clustering evaluation.
    
    Parameters:
    X: numpy array of shape (n_samples, n_features) - data points
    labels: numpy array of shape (n_samples,) - cluster labels
    
    Returns:
    float: Davies-Bouldin Index rounded to 4 decimal places
    """
    # Your code here
    X, labels = np.asarray(X, dtype=float), np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) <= 1:
        return 0.0

    centroids = np.array([X[labels == c].mean(axis=0) for c in unique])
    scatter = np.array([np.linalg.norm(X[labels == c] - mu, axis=1).mean()
                        for c, mu in zip(unique, centroids)])

    M = np.linalg.norm(centroids[:, None] - centroids[None, :], axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        R = (scatter[:, None] + scatter[None, :]) / M
    np.fill_diagonal(R, -np.inf)

    return round(float(R.max(axis=1).mean()), 4)
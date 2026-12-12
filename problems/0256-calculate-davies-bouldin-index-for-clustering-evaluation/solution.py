import numpy as np

def davies_bouldin_index(X, labels):
    """
    Calculate the Davies-Bouldin Index for clustering evaluation.
    
    Parameters:
    X: numpy array of shape (n_samples, n_features) - data points (n,d)
    labels: numpy array of shape (n_samples,) - cluster labels (n,)
    
    Returns:
    float: Davies-Bouldin Index rounded to 4 decimal places
    """
    # Your code here
    X = np.asarray(X, float)
    labels = np.asarray(labels)
    clusters = np.unique(labels)
    k = len(clusters)

    if k == 1:
        return 0.0

    centroids = np.array([X[labels == c].mean(axis=0) for c in clusters]) #(k,d)

    scatter = np.array([np.linalg.norm(X[labels == c] - centroids[i], axis=-1).mean()
                for i, c in enumerate(clusters)]) #(k,)

    D = np.linalg.norm(centroids[:, None] - centroids[None, :], axis=-1) #(k,k)

    R = (scatter[:, None] + scatter[None, :]) / np.where(D == 0, np.inf, D) #(k,k)
    np.fill_diagonal(R, -np.inf)
    return round(float(np.mean(np.max(R, axis=1))), 4)

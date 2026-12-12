import numpy as np
def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
  """
    Calculate the Silhouette Score for clustering evaluation.
    
    X: shape (n_samples, n_features) - data points
    labels: shape (n_samples,) - cluster label for each point
    
    Returns: silhouette score (float between -1 and 1)
    """
  X = np.asarray(X, float)
  labels = np.asarray(labels)
  n = len(X)

  clusters = np.unique(labels)
  #edge case: if there is only one cluster or each point is its own cluster, return 0.0.
  if len(clusters) == 1 or len(clusters) == n:
      return 0.0

  D = np.linalg.norm(X[:, None] - X[None, :], axis=-1) #(n,n)
  scores = []

  for i in range(n):
      same = labels == labels[i]
      same[i] = False
     #edge case: A sample that is the only member of its cluster has s(i) = 0.
      if not np.any(same):
          scores.append(0.0)
          continue

      a = D[i, same].mean()
      b = min(D[i, labels == c].mean() for c in clusters if c != labels[i])

      scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)

  return round(float(np.mean(scores)), 4)
import numpy as np
def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
  """
    Calculate the Silhouette Score for clustering evaluation.
    
    X: shape (n_samples, n_features) - data points
    labels: shape (n_samples,) - cluster label for each point
    
    Returns: silhouette score (float between -1 and 1)
    """
  x = np.asarray(X, float)
  labels = np.asarray(labels)
  n = len(x)

  clusters = np.unique(labels)
  #edge case
  if len(clusters) == 1 or len(clusters) == n:
    return 0.0

  D = np.linalg.norm(x[:,None] - x[None, :], axis = -1) # main base calculation(Pairwise distance matrix)
  scores = []

  for i in range(n):
    same = labels == labels[i]
    same[i] = False
    #edge case
    if not any(same):
      scores.append(0.0)
      continue #important here

    a = D[i, same].mean()
    b = min(D[i, labels == c].mean() for c in clusters if c != labels[i])

    scores.append((b-a)/max(a,b) if max(a,b) > 0 else 0.0)
  return round(float(np.mean(scores)), 4) #list does not have .mean() method
    

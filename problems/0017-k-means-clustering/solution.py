import numpy as np


def k_means_clustering(
    points: list[tuple[float, ...]],
    k: int,
    initial_centroids: list[tuple[float, ...]],
    max_iterations: int,
) -> list[tuple[float, ...]]:
  # 1. Initialization: Convert inputs to NumPy float arrays
  centroids = np.array(initial_centroids, dtype=float)

  if not points:
    return [tuple(round(float(coord), 4) for coord in c) for c in centroids]

  pts = np.array(points, dtype=float)

  # 4. Iteration
  for _ in range(max_iterations):
    # 2. Assignment Step (Vectorized Euclidean distance)
    # pts[:, np.newaxis] has shape (n, 1, d); centroids has shape (k, d)
    # Broadcasting produces pairwise differences of shape (n, k, d)
    distances = np.linalg.norm(pts[:, np.newaxis] - centroids, axis=2)

    # Nearest centroid index for each point, shape (n,)
    labels = np.argmin(distances, axis=1)

    # 3. Update Step
    new_centroids = centroids.copy()
    for idx in range(k):
      cluster_points = pts[labels == idx]
      if len(cluster_points) > 0:
        # Compute component-wise mean across axis 0
        new_centroids[idx] = cluster_points.mean(axis=0)
      # If empty, new_centroids[idx] naturally retains centroids[idx]

    centroids = new_centroids

  # 5. Result: Round to 4 decimals and convert back to list[tuple[float, ...]]
  final_centroids = [
      tuple(round(float(coord), 4) for coord in c) for c in centroids
  ]

  return final_centroids
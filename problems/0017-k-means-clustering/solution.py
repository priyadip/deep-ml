import math
def euclidean_distance(point1: tuple[float, ...], point2: tuple[float, ...]) -> float:
  """Calculates the Euclidean distance between two n-dimensional points."""
  return math.sqrt(sum((a - b) ** 2 for a, b in zip(point1, point2)))


def k_means_clustering(
    points: list[tuple[float, ...]],
    k: int,
    initial_centroids: list[tuple[float, ...]],
    max_iterations: int,
) -> list[tuple[float, ...]]:

  # 1. Initialization
  centroids = [tuple(c) for c in initial_centroids]

  if not points:
    return [tuple(round(coord, 4) for coord in c) for c in centroids]

  dimensions = len(points[0])

  # 4. Iteration
  for _ in range(max_iterations):
    # Initialize k empty buckets for cluster assignments
    clusters: list[list[tuple[float, ...]]] = [[] for _ in range(k)]

    # 2. Assignment Step
    for point in points:
      # Find the index of the nearest centroid
      closest_idx = min(
          range(k), key=lambda idx: euclidean_distance(point, centroids[idx])
      )
      clusters[closest_idx].append(point)

    # 3. Update Step
    new_centroids: list[tuple[float, ...]] = []
    for idx in range(k):
      cluster_points = clusters[idx]
      if cluster_points:
        # Compute the component-wise mean across all points in the cluster
        mean_point = tuple(
            sum(p[dim] for p in cluster_points) / len(cluster_points)
            for dim in range(dimensions)
        )
        new_centroids.append(mean_point)
      else:
        # Retain the previous centroid if the cluster is empty
        new_centroids.append(centroids[idx])

    centroids = new_centroids

  # 5. Result: Round each coordinate to the nearest fourth decimal
  final_centroids = [
      tuple(round(coord, 4) for coord in centroid) for centroid in centroids
  ]

  return final_centroids
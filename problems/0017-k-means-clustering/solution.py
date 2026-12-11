import numpy as np
def k_means_clustering(
    points: list[tuple[float, ...]], #(n,d)
    k: int,
    initial_centroids: list[tuple[float, ...]],
    max_iterations: int,
) -> list[tuple[float, ...]]:
    centroids = np.asarray(initial_centroids, float)
    if not points:
        return [tuple(round(coord, 4) for coord in c) for c in centroids]

    pts = np.asarray(points, float)

    for _ in range(max_iterations):
        # we need (n,k) so (n,1,d)-(k,d)->(n,k,d)->(n,k)
        distances = np.linalg.norm(pts[:,np.newaxis]-centroids, axis = -1) 
        labels = np.argmin(distances, axis = -1)

        new_centroids = centroids.copy()
        for idx in range(k):
            cluster_points = pts[labels==idx] # apply on axis 0 (row)
            if len(cluster_points) > 0:
                new_centroids[idx] = cluster_points.mean(axis=0)
        if np.allclose(centroids,new_centroids):
            break
            centroids = new_centroids
    return [tuple(round(coord, 4) for coord in c) for c in new_centroids]
    
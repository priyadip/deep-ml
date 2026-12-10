import numpy as np
def k_means_clustering(
    points: list[tuple[float, ...]], #(n,d)
    k: int,
    initial_centroids: list[tuple[float, ...]],
    max_iterations: int,
) -> list[tuple[float, ...]]:
    centroids = np.array(initial_centroids, float)
    if not points:
        return [tuple(round(float(coord), 4) for coord in c) for c in centroids]
    pts = np.array(points, float)

    for _ in range(max_iterations):
        distances = np.linalg.norm(pts[:,np.newaxis]-centroids, axis = -1) #(n,1,d)-(k,d)
        labels = np.argmin(distances, axis = -1 ) #(n,k)

        new_centroids = centroids.copy()

        for idx in range(k):
            cluster_points = pts[labels == idx]
            if len(cluster_points)>0:
                new_centroids[idx] = cluster_points.mean(axis=0)
        if np.allclose(centroids, new_centroids):
            break
        
    final_centroids = [tuple(round(float(coord), 4)for coord in c) for c in new_centroids]

    return final_centroids


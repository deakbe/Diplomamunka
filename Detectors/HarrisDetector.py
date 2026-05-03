import open3d as o3d
import numpy as np


def adaptive_radius1(pcd, radius):
    distances = pcd.compute_nearest_neighbor_distance()
    resolution = np.mean(distances)

    radius = radius * resolution

    return radius


class HarrisDetector:

    pcd = None

    def __init__(self, pcd):
        self.pcd = pcd
    #radius 0.05
    def harris_keypoints(self, radius=6, k=0.04):
        points = np.asarray(self.pcd.points)
        tree = o3d.geometry.KDTreeFlann(self.pcd)

        adaptive_radius = adaptive_radius1(self.pcd, radius)

        responses = np.zeros(len(points))

        for i, p in enumerate(points):
            k_nn, idx, _ = tree.search_radius_vector_3d(p, adaptive_radius)
            idx = idx[1:]  # idx tartalmazza magát a pontot is, azt ki kell szerdni???

            if k_nn < 6:
                continue

            neighbors = points[idx]

            centroid = np.mean(neighbors, axis=0)
            diff = neighbors - centroid

            # kovariancia jellegű mátrix
            C = diff.T @ diff / len(neighbors)

            # Harris 3d
            detC = np.linalg.det(C)
            traceC = np.trace(C)

            responses[i] = detC - k * (traceC ** 2)
            #responses[i] = detC / (traceC ** 2 + 1e-12) #?
            #responses[i] = detC - k * traceC            #?

        # küszöb + lokális maximum keresés
        keypoints = []

        threshold = np.percentile(responses, 95)
        for i in range(len(points)):
            if responses[i] < threshold:
                continue

            p = points[i]
            k_nn, idx, _ = tree.search_radius_vector_3d(p, adaptive_radius)
            idx = idx[1:] #idx tartalmazza magát apontot is, azt ki kell szerdni???

            # non-maximum suppression
            if all(responses[i] >= responses[j] for j in idx):
                keypoints.append(i)

        print(f"Harris keypoints: {len(keypoints)}")
        return keypoints
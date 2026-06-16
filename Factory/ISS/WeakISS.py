import open3d as o3d
import numpy as np

from Factory.ISS.IssBase import IssBase
from Factory import HelperMethods

class WeakISS(IssBase):

    def __init__(self, salient_radius, min_neighbors):
        super().__init__()
        self._salient_radius = salient_radius
        self._min_neighbors = min_neighbors

    def detect(self, pcd, gamma21, gamma32):
        points = np.asarray(pcd.points)
        tree = o3d.geometry.KDTreeFlann(pcd)

        keypoints = []
        adaptive_radius = HelperMethods.adaptive_radius(pcd, self._salient_radius)

        for i, p in enumerate(points):
            [k, idx, _] = tree.search_radius_vector_3d(p, adaptive_radius)
            idx = idx[1:]  # idx tartalmazza magát apontot is, azt ki kell szerdni???
            if k < self._min_neighbors:
                continue

            neighbors = points[idx]
            cov = self.compute_covariance(neighbors)
            eigenvalues = np.linalg.eigvalsh(cov)
            eigenvalues = np.sort(eigenvalues)[::-1]

            eps = 1e-12
            if eigenvalues[0] < eps or eigenvalues[1] < eps:
                continue

            if (eigenvalues[1] / eigenvalues[0] < gamma21) and (eigenvalues[2] / eigenvalues[1] < gamma32):
                keypoints.append(i)
        return pcd.select_by_index(keypoints)
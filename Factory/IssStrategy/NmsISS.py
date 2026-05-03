import open3d as o3d
import numpy as np

from Factory.IssStrategy.IssStrategy import IssStrategy

class NmsISS(IssStrategy):

    def __init__(self, salient_radius, non_max_radius, min_neighbors):
        super().__init__()
        self._salient_radius = salient_radius
        self._non_max_radius = non_max_radius
        self._min_neighbors = min_neighbors

    def detect(self, pcd, gamma21, gamma32):
        points = np.asarray(pcd.points)
        tree = o3d.geometry.KDTreeFlann(pcd)  # szomszédkeresés KD-fa?

        n_points = len(points)

        eigenvalues_list = []
        saliency = np.zeros(n_points)

        adaptive_salient_radius = self.adaptive_radius(pcd, self._salient_radius)
        adaptive_non_max_radius = self.adaptive_radius(pcd, self._non_max_radius)

        # Sajátértékek
        for i in range(n_points):
            point = points[i]

            [k, idx, _] = tree.search_radius_vector_3d(point, adaptive_salient_radius)  # Minden pont környezete egy sugaron belül
            idx = idx[1:]  # idx tartalmazza magát apontot is, azt ki kell szerdni???
            # Kevés pont van, akkor kihagyjuk
            if k < self._min_neighbors:
                eigenvalues_list.append(None)
                continue

            neighbors = points[idx]
            cov = self.compute_covariance(neighbors)

            eigenvalues, _ = np.linalg.eig(cov)

            # csökkenő sorrend
            eigenvalues = np.sort(eigenvalues)[::-1]
            eigenvalues_list.append(eigenvalues)

            # saliency (ISS-ben λ3)???
            saliency[i] = eigenvalues[2]
            # saliency[i] = eigenvalues[2] / eigenvalues[0]  #Ezt is lehet, ha λ3 túl zajos lenne???

        # Kandidátus pontok kiválasztása
        candidates = []

        for i in range(n_points):
            eigenvalues = eigenvalues_list[i]

            if eigenvalues is None:
                continue

            l1, l2, l3 = eigenvalues

            if l1 == 0 or l2 == 0:
                continue

            if (l2 / l1 < gamma21) and (l3 / l2 < gamma32):
                candidates.append(i)

        # print(f"Kandidátus pontok: {len(candidates)}")

        # Non-Maximum Suppression (NMS) ???
        keypoints = []
        suppressed = np.zeros(n_points, dtype=bool)

        for i in sorted(candidates, key=lambda x: saliency[x], reverse=True):
            if suppressed[i]:
                continue

            keypoints.append(i)

            point = points[i]
            [k, idx, _] = tree.search_radius_vector_3d(point, adaptive_non_max_radius)
            idx = idx[1:]  # idx tartalmazza magát apontot is, azt ki kell szerdni???
            for j in idx:
                if j != i:  # így biztosnágosabb, h abenne van ez a feltétel???
                    suppressed[j] = True

        # print(f"Végső kulcspontok: {len(keypoints)}")

        # return keypoints
        return pcd.select_by_index(keypoints)
import open3d as o3d
import numpy as np

from Factory.ISS.IssBase import IssBase
import Factory.HelperMethods as HelperMethods

class NmsISS(IssBase):

    def __init__(self, salient_radius, non_max_radius, min_neighbors):
        super().__init__()
        self._salient_radius = salient_radius
        self._non_max_radius = non_max_radius
        self._min_neighbors = min_neighbors

    def detect(self, pcd, gamma21, gamma32):

        """
        Open3d - numpy konverzió
        float32 → kevesebb memória bandwidth
        C-contiguous → CPU cache barát
        """
        points = np.asarray(pcd.points, dtype=np.float32, order="C")

        # A KDTree egy gyors lokális szomszédkeresés
        tree = o3d.geometry.KDTreeFlann(pcd)

        n_points = len(points)

        adaptive_salient_radius = HelperMethods.adaptive_radius(pcd, self._salient_radius)
        adaptive_non_max_radius = HelperMethods.adaptive_radius(pcd, self._non_max_radius)

        # ---------
        # Prealloc
        # ---------
        #Minden ponthoz 3 PCA sajátérték
        eigenvalues = np.full((n_points, 3), np.nan)
        #NMS sorrendezéshez
        saliency = np.zeros(n_points)
        # Ne számoljuk újra a szomszédokat NMS-nél
        neighbors_cache = [None] * n_points

        # ---------
        # 1. Neighbors + eigenvalues (EGYBEN)
        # ---------
        for i in range(n_points):
            p = points[i]

            # Szomszéd keresés
            k, idx, _ = tree.search_radius_vector_3d(p, adaptive_salient_radius)

            # Ha túl kevés a szomszéd, akkor kilép
            if k < self._min_neighbors:
                continue

            # AZ Open3d magát a pontot is vissza adja
            idx = idx[1:]

            # Későbbi NMS gyorsítás
            neighbors_cache[i] = idx  # cache!!

            # Lokáslis pontok (k, 3) mátrix
            neighbors = points[idx]

            # Kovariancia
            centroid = neighbors.mean(axis=0)
            diff = neighbors - centroid
            cov = diff.T @ diff / len(neighbors)

            # gyorsabb
            ev = np.linalg.eigvalsh(cov)
            ev.sort()
            ev = ev[::-1]


            eigenvalues[i] = ev
            saliency[i] = ev[2]

        # ---------
        # 2. Candidate filtering (vectorized-ish)
        # ---------

        #NaN-ok kiszedése
        valid = ~np.isnan(eigenvalues[:, 0])

        l1 = eigenvalues[:, 0]
        l2 = eigenvalues[:, 1]
        l3 = eigenvalues[:, 2]

        # Ez az ISS feltétele
        mask = (
            valid &
            (l1 != 0) &
            (l2 != 0) &
            (l2 / l1 < gamma21) & # λ2 / λ1 → mennyire “laposodik” 1 irányban
            (l3 / l2 < gamma32)   # λ3 / λ2 → további degeneráció
        )

        # ISS pont, ahol nincs erős domináns irány
        candidates = np.where(mask)[0]

        # ---------
        # 3. NMS - redundancia eltávolítása
        # ---------
        suppressed = np.zeros(n_points, dtype=bool)
        keypoints = []

        # Sorbarendezés fontosság szerint, csökkenő saliency
        order = np.argsort(-saliency[candidates])
        sorted_candidates = candidates[order]

        # Greedy kiválasztás
        for i in sorted_candidates:
            if suppressed[i]:
                continue

            keypoints.append(i)

            # Az elmentett KDTree újra felhasználása
            idx = neighbors_cache[i]

            if idx is None:
                continue

            # Közeli pontokat eldobjuk, h kevesebb legyen a végleges kulcspontok száma
            for j in idx:
                suppressed[j] = True

        return pcd.select_by_index(keypoints)
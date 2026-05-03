import open3d as o3d
import numpy as np


def compute_covariance(neighbors):
    centroid = np.mean(neighbors, axis=0)
    cov = np.zeros((3, 3))

    #for p in neighbors:
    #    diff = p - centroid
    #    cov += np.outer(diff, diff)

    #cov /= len(neighbors) # population covariance
    #cov /= (len(neighbors) - 1)  # sample covariance

    diff = neighbors - centroid
    cov = diff.T @ diff / len(neighbors)

    return cov

def adaptive_radius(pcd, num):
    distances = pcd.compute_nearest_neighbor_distance()
    resolution = np.mean(distances)

    radius = num * resolution

    return radius


class ISSDetector:

    def __init__(self, pcd = None, salient_radius = 4, non_max_radius = 6, method = ISSMethods.OPEN3D):
        self._pcd = pcd
        self._salient_radius = salient_radius
        self._non_max_radius = non_max_radius
        self._method = method

    def detect_iss_keypoints(self, gamma_21, gamma_32, min_neighbors):
        if self._method == ISSMethods.WEAK:
            return self.iss_keypoints_weak(gamma_21, gamma_32, min_neighbors)

        elif self._method == ISSMethods.NMS:
            return self.iss_keypoints_nms(gamma_21, gamma_32, min_neighbors)

        elif self._method == ISSMethods.OPEN3D:
            return self.iss_keypoints_open3d(gamma_21, gamma_32)

        else:
            raise ValueError("Unknown ISS method")

    def iss_keypoints_weak(self, gamma21, gamma32, min_neighbors):
        points = np.asarray(self._pcd.points)
        tree = o3d.geometry.KDTreeFlann(self._pcd)

        keypoints = []
        adapative_radius = adaptive_radius(self._pcd, self._salient_radius)

        for i, p in enumerate(points):
            [k, idx, _] = tree.search_radius_vector_3d(p, adapative_radius)
            idx = idx[1:] #idx tartalmazza magát apontot is, azt ki kell szerdni???
            if k < min_neighbors:
                continue

            neighbors = points[idx]
            cov = compute_covariance(neighbors)
            eigenvalues = np.linalg.eigvalsh(cov)
            eigenvalues = np.sort(eigenvalues)[::-1]

            eps = 1e-12
            if eigenvalues[0] < eps or eigenvalues[1] < eps:
                continue

            if (eigenvalues[1] / eigenvalues[0] < gamma21) and (eigenvalues[2] / eigenvalues[1] < gamma32):
                keypoints.append(i)
        return self._pcd.select_by_index(keypoints)
        #return keypoints

    def iss_keypoints_nms(self, # kulcspont sűrűség
                      gamma_21,
                      gamma_32,
                      min_neighbors):

        points = np.asarray(self._pcd.points)
        tree = o3d.geometry.KDTreeFlann(self._pcd) # szomszédkeresés KD-fa?

        n_points = len(points)

        eigenvalues_list = []
        saliency = np.zeros(n_points)

        adaptive_salient_radius = adaptive_radius(self._pcd, self._salient_radius)
        adaptive_non_max_radius = adaptive_radius(self._pcd, self._non_max_radius)

        #Sajátértékek
        for i in range(n_points):
            point = points[i]

            [k, idx, _] = tree.search_radius_vector_3d(point, adaptive_salient_radius) #Minden pont környezete egy sugaron belül
            idx = idx[1:]  # idx tartalmazza magát apontot is, azt ki kell szerdni???
            #Kevés pont van, akkor kihagyjuk
            if k < min_neighbors:
                eigenvalues_list.append(None)
                continue

            neighbors = points[idx]
            cov = compute_covariance(neighbors)

            eigenvalues, _ = np.linalg.eig(cov)

            #csökkenő sorrend
            eigenvalues = np.sort(eigenvalues)[::-1]
            eigenvalues_list.append(eigenvalues)

            # saliency (ISS-ben λ3)???
            saliency[i] = eigenvalues[2]
            #saliency[i] = eigenvalues[2] / eigenvalues[0]  #Ezt is lehet, ha λ3 túl zajos lenne???

        #Kandidátus pontok kiválasztása
        candidates = []

        for i in range(n_points):
            eigenvalues = eigenvalues_list[i]

            if eigenvalues is None:
                continue

            l1, l2, l3 = eigenvalues

            if l1 == 0 or l2 == 0:
                continue

            if (l2 / l1 < gamma_21) and (l3 / l2 < gamma_32):
                candidates.append(i)

        #print(f"Kandidátus pontok: {len(candidates)}")

        #Non-Maximum Suppression (NMS) ???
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
                if j != i: #így biztosnágosabb, h abenne van ez a feltétel???
                    suppressed[j] = True

        #print(f"Végső kulcspontok: {len(keypoints)}")

        #return keypoints
        return self._pcd.select_by_index(keypoints)

    def iss_keypoints_open3d(self, gamma_21 = 0.975, gamma_32 = 0.975):

        adaptive_salient_radius = adaptive_radius(self._pcd, self._salient_radius)
        adaptive_non_max_radius = adaptive_radius(self._pcd, self._non_max_radius)

        keypoints = o3d.geometry.keypoint.compute_iss_keypoints(
            self._pcd,
            adaptive_salient_radius,
            adaptive_non_max_radius,
            gamma_21,
            gamma_32
        )
        #print(f"Végső kulcspontok: {len(keypoints.points)}")
        return keypoints



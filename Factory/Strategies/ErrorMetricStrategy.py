import open3d as o3d
import numpy as np
import copy

class ErrorMetric:

    def __init__(self, method, A_kp, B_kp, T = None, max_dist = 0.05):
        self._method = method
        self._A_kp = A_kp
        self._B_kp = B_kp
        self._T = T
        self._max_dist = max_dist

    def compute_error(self):
        if self._method == "ground_truth_metric":
            return self.ground_truth_metric()
        elif self._method == "icp_metric":
            return self.icp_metric()
        else:
            raise NotImplementedError


    def ground_truth_metric(self):
        if len(self._A_kp.points) < 5 or len(self._B_kp.points) < 5:
            return np.nan

        tree = o3d.geometry.KDTreeFlann(self._B_kp)
        distances = []

        for p in self._A_kp.points:
            p = np.asarray(p)

            # ground truth transzformáció
            p_hat = self._T[:3, :3] @ p + self._T[:3, 3]

            _, idx, d = tree.search_knn_vector_3d(p_hat, 1)
            dist = np.sqrt(d[0])

            if dist < self._max_dist:
                distances.append(dist)

        if len(distances) == 0:
            return np.nan

        return np.mean(distances)

    def icp_metric(self):
        if len(self._A_kp.points) < 5 or len(self._B_kp.points) < 5:
            return np.nan

        reg = o3d.pipelines.registration.registration_icp(
            self._B_kp, self._A_kp,
            0.1,
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )

        B_aligned = copy.deepcopy(self._B_kp)
        B_aligned.transform(reg.transformation)

        # nearest neighbor távolság
        tree = o3d.geometry.KDTreeFlann(self._A_kp)
        distances = []

        for p in B_aligned.points:
            _, _, d = tree.search_knn_vector_3d(p, 1)
            distances.append(np.sqrt(d[0]))

        return np.mean(distances)
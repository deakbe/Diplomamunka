import open3d as o3d
import numpy as np
from Factory.ErrorMetricsStrategy.ErrorMetric import ErrorMetric


class GroundTruthMetric(ErrorMetric):
    def compute(self, A_kp, B_kp, T_gt, max_dist = 0.05):

        if len(A_kp.points) < 5 or len(B_kp.points) < 5:
            return np.nan

        tree = o3d.geometry.KDTreeFlann(B_kp)
        distances = []

        for p in A_kp.points:
            p = np.asarray(p)

            # ground truth transzformáció
            p_hat = T_gt[:3, :3] @ p + T_gt[:3, 3]

            _, idx, d = tree.search_knn_vector_3d(p_hat, 1)
            dist = np.sqrt(d[0])

            if dist < max_dist:
                distances.append(dist)

        if len(distances) == 0:
            return np.nan

        return np.mean(distances)
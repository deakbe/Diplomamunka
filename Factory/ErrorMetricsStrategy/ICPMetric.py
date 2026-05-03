import open3d as o3d
import numpy as np
import copy
from Factory.ErrorMetricsStrategy.ErrorMetric import ErrorMetric


class ICPMetric(ErrorMetric):
    def compute(self, A_kp, B_kp, T = None, max_dist = None):

        if len(A_kp.points) < 5 or len(B_kp.points) < 5:
            return np.nan

        reg = o3d.pipelines.registration.registration_icp(
            B_kp, A_kp,
            0.1,
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )

        B_aligned = copy.deepcopy(B_kp)
        B_aligned.transform(reg.transformation)

        # nearest neighbor távolság
        tree = o3d.geometry.KDTreeFlann(A_kp)
        distances = []

        for p in B_aligned.points:
            _, _, d = tree.search_knn_vector_3d(p, 1)
            distances.append(np.sqrt(d[0]))

        return np.mean(distances)

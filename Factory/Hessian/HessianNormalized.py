import numpy as np
from scipy.spatial import KDTree
from numpy.linalg import eigvals

from Factory.Hessian.HessianBase import HessianBase
from Factory.Strategies.ThresholdStrategy import ThresholdStrategy
import Helper


class HessianNormalized(HessianBase):

    def __init__(self,
                 point_cloud,
                 threshold_method = Helper.threshold_method,
                 radius = Helper.salient_radius,
                 min_neighbors = Helper.min_neighbors,
                 eigen_ratio_threshold = Helper.eigen_ratio_threshold,
                 nms_radius = Helper.non_max_radius):
        super().__init__(point_cloud, threshold_method, radius, min_neighbors, eigen_ratio_threshold, nms_radius)

    """
    Pontfelhő normalizálás
    """
    def normalize_point_cloud(self):
        points = np.asarray(self._point_cloud.points)

        center = np.mean(points, axis=0)
        points = points - center

        scale = np.max(np.linalg.norm(points, axis=1))

        points = points / scale

        return points


    """
    Hessian Keypoint Detector
    """
    def detect_hessian_keypoints(self):

        points = np.asarray(self._point_cloud.points)

        """
        Pontfelhő normalizálása
        """
        points = self.normalize_point_cloud()

        print("Voxel points:", len(points))

        tree = KDTree(points)

        candidate_points = []
        responses = []

        for i, p in enumerate(points):

            """
            Neighborhood
            """
            idx = tree.query_ball_point(p, self._radius)

            if len(idx) < self._min_neighbors:
                continue

            neighbors = points[idx]

            centered = neighbors - p

            """
             PCA lokális koordinátarendszer
            """
            cov = np.cov(centered.T)

            eigvals_cov, eigvecs = np.linalg.eigh(cov)

            normal = eigvecs[:, 0]

            t1 = eigvecs[:, 1]
            t2 = eigvecs[:, 2]

            local_points = []

            for q in centered:
                x = np.dot(q, t1)
                y = np.dot(q, t2)
                z = np.dot(q, normal)

                local_points.append([x, y, z])

            local_points = np.array(local_points)

            """
            Kvadratikus felület illesztés
            """
            coeffs = self.fit_quadratic_surface(local_points)

            """
            Hessian
            """
            H = self.compute_hessian(coeffs)

            eigs = np.abs(eigvals(H))

            eigs = np.sort(eigs)

            lambda_min = eigs[0]
            lambda_max = eigs[1]

            """
            Eigenvalue ratio
            """
            if lambda_min < 1e-9:
                continue

            ratio = lambda_max / lambda_min

            if ratio > self._eigen_ratio_threshold:
                continue

            """
            Hessian determinant response
            """
            response = abs(np.linalg.det(H))

            candidate_points.append(p)
            responses.append(response)

        candidates = np.array(candidate_points)
        responses = np.array(responses)

        print("Before threshold:", len(candidates))

        """
        Threshold
        """
        thresholdStrategy = ThresholdStrategy(self._threshold_method, responses)
        threshold = thresholdStrategy.compute_threshold()

        print("Threshold:", threshold)

        mask = responses >= threshold

        candidates = candidates[mask]
        responses = responses[mask]

        print("After threshold:", len(candidates))


        print(f"Candidates before NMS: {len(candidate_points)}")

        """
        NMS
        """
        adaptive_non_max_radius = self.adaptive_radius(self._nms_radius)
        keypoints, final_responses = self.non_maximum_suppression(
            candidates,
            responses,
            adaptive_non_max_radius
        )

        print(f"Final keypoints after NMS: {len(keypoints)}")

        return keypoints
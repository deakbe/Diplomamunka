import numpy as np

from scipy.spatial import KDTree
from numpy.linalg import eigvals

from Factory.Hessian.HessianBase import HessianBase
from Factory.Strategies.ThresholdStrategy import ThresholdStrategy
import Helper

class HessianVoxel(HessianBase):

    def __init__(self,
                 point_cloud,
                 threshold_method = Helper.threshold_method,
                 radius = Helper.salient_radius,
                 min_neighbors = Helper.min_neighbors,
                 eigen_ratio_threshold = Helper.eigen_ratio_threshold,
                 nms_radius = Helper.non_max_radius,
                 voxel_size = Helper.voxel_size):
        super().__init__(point_cloud, threshold_method, radius, min_neighbors, eigen_ratio_threshold, nms_radius)
        self._voxel_size = voxel_size

    """
    Voxel grid sampling
    """
    def voxel_downsample(self, points):

        voxel_dict = {}

        for p in points:

            key = tuple((p / self._voxel_size).astype(np.int32))

            if key not in voxel_dict:
                voxel_dict[key] = []

            voxel_dict[key].append(p)

        voxels = []
        voxel_centers = []

        for k, pts in voxel_dict.items():
            pts = np.array(pts)

            center = np.mean(pts, axis=0)

            voxel_centers.append(center)
            voxels.append(pts)

        return np.array(voxel_centers)

    """
    Deterctor Voxel alapon
    """
    def detect_hessian_keypoints(self):

        points = np.asarray(self._point_cloud.points)

        """
        Voxelizalas
        """
        points = self.voxel_downsample(points)

        print("Voxel points:", len(points))

        tree = KDTree(points)

        candidates = []
        responses = []

        """
        Detect
        """
        for i, p in enumerate(points):

            idx = tree.query_ball_point(p, self._radius)

            if len(idx) < self._min_neighbors:
                continue

            neigh = points[idx]
            centered = neigh - p

            cov = np.cov(centered.T)
            eigvals_cov, eigvecs = np.linalg.eigh(cov)

            normal = eigvecs[:, 0]
            t1 = eigvecs[:, 1]
            t2 = eigvecs[:, 2]

            local = []

            for q in centered:
                local.append([
                    np.dot(q, t1),
                    np.dot(q, t2),
                    np.dot(q, normal)
                ])

            local = np.array(local)

            coeffs = self.fit_quadratic_surface(local)
            H = self.compute_hessian(coeffs)

            eigs = np.sort(np.abs(eigvals(H)))

            if eigs[0] < 1e-9:
                continue

            ratio = eigs[1] / eigs[0]

            if ratio > self._eigen_ratio_threshold:
                continue

            response = abs(np.linalg.det(H))

            candidates.append(p)
            responses.append(response)

        candidates = np.array(candidates)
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

        """
        NMS
        """
        adaptive_non_max_radius = self.adaptive_radius(self._nms_radius)
        keypoints, final_responses = self.non_maximum_suppression(
            candidates,
            responses,
            adaptive_non_max_radius
        )

        print("Final keypoints:", len(keypoints))

        return keypoints
from abc import abstractmethod

import numpy as np

from scipy.spatial import KDTree
import Helper
import Factory.HelperMethods as HelperMethods

class HessianBase:
    def __init__(self,
                 point_cloud,
                 threshold_method = Helper.threshold_method,
                 radius = Helper.salient_radius,
                 min_neighbors = Helper.min_neighbors,
                 eigen_ratio_threshold = Helper.eigen_ratio_threshold,
                 nms_radius = Helper.non_max_radius
                 ):
        self._point_cloud = point_cloud
        self._threshold_method = threshold_method
        self._radius = HelperMethods.adaptive_radius(self._point_cloud, radius)
        self._min_neighbors = min_neighbors
        self._eigen_ratio_threshold = eigen_ratio_threshold
        self._nms_radius = nms_radius

    """ 
    Lokális kvadratikus felület illesztés
    z = ax² + by² + cxy + dx + ey + f
    """
    @staticmethod
    def fit_quadratic_surface(points):

        X = points[:, 0]
        Y = points[:, 1]
        Z = points[:, 2]

        A = np.column_stack([
            X**2,
            Y**2,
            X * Y,
            X,
            Y,
            np.ones(len(points))
        ])

        coeffs, _, _, _ = np.linalg.lstsq(A, Z, rcond=None)

        return coeffs

    """
    Hessian mátrix
    """
    @staticmethod
    def compute_hessian(coeffs):

        a, b, c, d, e, f = coeffs

        H = np.array([
            [2 * a, c],
            [c, 2 * b]
        ])

        return H



    """
    Non Maximum Suppression
    """
    @staticmethod
    def non_maximum_suppression(points,
                                responses,
                                radius):

        print("points:", len(points))
        print("responses:", len(responses))

        tree = KDTree(points)

        keep = []

        for i, p in enumerate(points):

            idx = tree.query_ball_point(p, radius)

            local_responses = responses[idx]

            if responses[i] >= np.max(local_responses):
                keep.append(i)

        return points[keep], responses[keep]


    """
    Hessian Keypoint Detector
    """
    @abstractmethod
    def detect_hessian_keypoints(self):
        pass
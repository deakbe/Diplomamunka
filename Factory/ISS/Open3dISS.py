import open3d as o3d

from Factory.ISS.IssBase import IssBase
from Factory import HelperMethods

class Open3dISS(IssBase):

    def __init__(self, salient_radius, non_max_radius, min_neighbors):
        super().__init__()
        self._salient_radius = salient_radius
        self._non_max_radius = non_max_radius
        self._min_neighbors = min_neighbors

    def detect(self, pcd, gamma21, gamma32):

        adaptive_salient_radius = HelperMethods.adaptive_radius(pcd, self._salient_radius)
        adaptive_non_max_radius = HelperMethods.adaptive_radius(pcd, self._non_max_radius)

        return o3d.geometry.keypoint.compute_iss_keypoints(
            pcd,
            adaptive_salient_radius,
            adaptive_non_max_radius,
            gamma21,
            gamma32
        )
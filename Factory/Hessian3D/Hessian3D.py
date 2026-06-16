import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree

import Factory.HelperMethods as HelperMethods

import Helper

class Hessian3D:
    def __init__(self, point_cloud, voxel_size=Helper.voxel_size, sigma=Helper.sigma, response_threshold=Helper.response_threshold, radius=Helper.non_max_radius):
        self._point_cloud = point_cloud
        self._voxel_size = voxel_size
        self._sigma = sigma
        self._response_threshold = response_threshold
        self._radius = HelperMethods.adaptive_radius(self._point_cloud, radius)

    # =========================================================
    # 1. VOXEL DENSITY FIELD
    # =========================================================
    def build_voxel_grid(self):

        points = np.asarray(self._point_cloud.points)

        min_p = np.min(points, axis=0)
        max_p = np.max(points, axis=0)

        dims = np.ceil((max_p - min_p) / self._voxel_size).astype(int) + 1

        grid = np.zeros(dims, dtype=np.float32)

        indices = ((points - min_p) / self._voxel_size).astype(int)

        for idx in indices:
            grid[tuple(idx)] += 1

        return grid, min_p

    # =========================================================
    # 2. 3D GAUSSIAN SMOOTHING (SCALE SPACE)
    # =========================================================

    def smooth_volume(self, grid):
        return gaussian_filter(grid, sigma=self._sigma)


    # =========================================================
    # 3. 3D FINITE DIFFERENCE HESSIAN
    # =========================================================
    @staticmethod
    def compute_hessian_3d(volume, i, j, k):

        def f(x, y, z):
            if (
                x < 1 or y < 1 or z < 1 or
                x >= volume.shape[0] - 1 or
                y >= volume.shape[1] - 1 or
                z >= volume.shape[2] - 1
                ):
                return 0.0
            return volume[x, y, z]

        f_xx = f(i+1,j,k) - 2*f(i,j,k) + f(i-1,j,k)
        f_yy = f(i,j+1,k) - 2*f(i,j,k) + f(i,j-1,k)
        f_zz = f(i,j,k+1) - 2*f(i,j,k) + f(i,j,k-1)

        f_xy = (f(i+1,j+1,k) - f(i+1,j-1,k) -
                f(i-1,j+1,k) + f(i-1,j-1,k)) / 4.0

        f_xz = (f(i+1,j,k+1) - f(i+1,j,k-1) -
                f(i-1,j,k+1) + f(i-1,j,k-1)) / 4.0

        f_yz = (f(i,j+1,k+1) - f(i,j+1,k-1) -
                f(i,j-1,k+1) + f(i,j-1,k-1)) / 4.0

        H = np.array([
            [f_xx, f_xy, f_xz],
            [f_xy, f_yy, f_yz],
            [f_xz, f_yz, f_zz]
        ])

        return H


    # =========================================================
    # 4. KEYPOINT DETECTION
    # =========================================================

    def detect_hessian_3d(self):

        points = np.asarray(self._point_cloud.points)

        grid, origin = self.build_voxel_grid()
        smoothed = self.smooth_volume(grid)

        keypoints = []
        responses = []   # 🔥 NMS-hez kell

        for i in range(1, smoothed.shape[0] - 1):
            for j in range(1, smoothed.shape[1] - 1):
                for k in range(1, smoothed.shape[2] - 1):

                    H = self.compute_hessian_3d(smoothed, i, j, k)

                    response = abs(np.linalg.det(H))

                    if response > self._response_threshold:

                        x = origin[0] + i * self._voxel_size
                        y = origin[1] + j * self._voxel_size
                        z = origin[2] + k * self._voxel_size

                        keypoints.append([x, y, z])
                        responses.append(response)

        return np.array(keypoints), np.array(responses)


    # =========================================================
    # 5. 🔥 VOXEL NMS (ÚJ RÉSZ)
    # =========================================================

    def voxel_nms(self, keypoints, responses):

        if len(keypoints) == 0:
            return np.array([])

        tree = KDTree(keypoints)
        keep = np.ones(len(keypoints), dtype=bool)

        for i, p in enumerate(keypoints):

            if not keep[i]:
                continue

            idx = tree.query_ball_point(p, self.radius)

            for j in idx:
                if responses[j] < responses[i]:
                    keep[j] = False

        return keypoints[keep]




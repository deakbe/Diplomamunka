import open3d as o3d
import numpy as np

from Factory.Strategies.ErrorMetricStrategy import ErrorMetric
from Factory.ErrorSurface.ErrorSurfaceBase import ErrorSurfaceBase

def load_point_cloud():
    pcd_data = o3d.data.PCDPointCloud()
    A = o3d.io.read_point_cloud(pcd_data.path)
    return A

class ErrorSurfaceISS(ErrorSurfaceBase):
    # Constructor
    def __init__(self, original_pcd, error_metric, voxel_size, iss_method, gamma21_vals, gamma32_vals):
        super().__init__(original_pcd, error_metric, voxel_size)
        self._iss_method = iss_method
        self._gamma21_vals = gamma21_vals
        self._gamma32_vals = gamma32_vals

    def compute_surface(self):

        if self._voxel_size == 0.0:
            a = self._original_pcd
        else:
            a = self._original_pcd.voxel_down_sample(self._voxel_size)

        b, t = self.create_transformed_cloud(a)

        Z = np.zeros((len(self._gamma21_vals), len(self._gamma32_vals)))

        for i, g21 in enumerate(self._gamma21_vals):
            for j, g32 in enumerate(self._gamma32_vals):
                err = self.robust_error(a, b, t, g21, g32, 5)

                Z[i, j] = err

                print(f"g21={g21:.3f}, g32={g32:.3f}, err={err:.5f}")

        return self._gamma21_vals, self._gamma32_vals, Z

    def robust_error(self,a, b, t, g21, g32, runs=5):
        errors = []

        for _ in range(runs):
            a_kp = self._iss_method.detect(a, g21, g32)
            b_kp = self._iss_method.detect(b, g21, g32)

            error_metric = ErrorMetric(self._error_metric, a_kp, b_kp, t, 0.05)
            err = error_metric.compute_error()

            if not np.isnan(err):
                errors.append(err)

        return np.mean(errors) if errors else np.nan



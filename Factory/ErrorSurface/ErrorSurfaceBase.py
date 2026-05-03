import open3d as o3d
import numpy as np
import copy

class ErrorSurfaceBase:
    def __init__(self, original_pcd, error_metric, voxel_size):
        self._original_pcd = original_pcd
        self._error_metric = error_metric
        self._voxel_size = voxel_size

    def error_surface(self): pass

    @staticmethod
    def create_transformed_cloud(a):
        b = copy.deepcopy(a)

        angles = np.deg2rad([30, 10, 5])
        rotation = b.get_rotation_matrix_from_xyz(angles)
        transform = np.array([0.5, 0.2, 0.3])

        transformation_matrix = np.eye(4)
        transformation_matrix[:3, :3] = rotation
        transformation_matrix[:3, 3] = transform

        b.transform(transformation_matrix)

        # zaj
        noise = np.random.normal(0, 0.002, size=np.asarray(b.points).shape)
        b.points = o3d.utility.Vector3dVector(np.asarray(b.points) + noise)

        return b, transformation_matrix


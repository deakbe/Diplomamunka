class ErrorSurfaceBuilderBase:
    def __init__(self):
        self._pcd = None
        self._voxel_size = 0.0
        self._metric = None

    def set_pcd(self, pcd):
        self._pcd = pcd
        return self

    def set_voxel_size(self, voxel_size):
        self._voxel_size = voxel_size
        return self

    def set_metric(self, metric):
        self._metric = metric
        return self
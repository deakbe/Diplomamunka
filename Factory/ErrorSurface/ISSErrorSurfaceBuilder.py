import numpy as np

from Factory.ErrorSurface.ErrorSurfaceBuilderBase import ErrorSurfaceBuilderBase
from Factory.ErrorSurface.ErrorSurfaceISS import ErrorSurfaceISS

class ISSErrorSurfaceBuilder(ErrorSurfaceBuilderBase):
    def __init__(self):
        super().__init__()
        self._method = None
        self._gamma21 = None
        self._gamma32 = None

    def set_method(self, method):
        self._method = method
        return self

    def set_gamma21(self, start, stop, step):
        self._gamma21 = np.linspace(start, stop, step)
        return self

    def set_gamma32(self, start, stop, step):
        self._gamma32 = np.linspace(start, stop, step)
        return self

    def build_iss(self):
        return ErrorSurfaceISS(
            original_pcd = self._pcd,
            error_metric = self._metric,
            voxel_size = self._voxel_size,
            iss_method= self._method,
            gamma21_vals = self._gamma21,
            gamma32_vals = self._gamma32,
        )
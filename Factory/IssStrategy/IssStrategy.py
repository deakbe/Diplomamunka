from abc import abstractmethod
import numpy as np

class IssStrategy:
    def __init__(self):
        pass

    @abstractmethod
    def detect(self, pcd, gamma21, gamma32):
        pass

    @staticmethod
    def adaptive_radius(pcd, num):
        distances = pcd.compute_nearest_neighbor_distance()
        resolution = np.mean(distances)

        radius = num * resolution

        return radius

    @staticmethod
    def compute_covariance(neighbors):
        centroid = np.mean(neighbors, axis=0)
        cov = np.zeros((3, 3))

        diff = neighbors - centroid
        cov = diff.T @ diff / len(neighbors)

        return cov
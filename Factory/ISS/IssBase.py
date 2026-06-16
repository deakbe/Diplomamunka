from abc import abstractmethod
import numpy as np

class IssBase:
    def __init__(self):
        pass

    @abstractmethod
    def detect(self, pcd, gamma21, gamma32):
        pass

    """
    Ez a függvény a pontfelhő lokális 3D eloszlását egy PCA (principal component analysis - főkomponens anaéízis)-kovariancia mátrixba sűríti, amelyből a geometriai struktúra (él / sík / sarok) megkülönböztethető.
    A sajátértékek:
        Síkszerű pontok: λ1 ≫ λ2 ≫ λ3
        Élszerű pontok: λ1 ≫ λ2 ≈ λ3
        Sarok/ keypoint: λ1 ≈ λ2 ≈ λ3 (minden irányban változik)
    """
    @staticmethod
    def compute_covariance(neighbors):
        # Geometriai súlypont. A kovariancia mindig eltolásfüggetlen
        centroid = np.mean(neighbors, axis=0)

        # A kovariancia mátrix egy 3x3-as szimmetrikus mátrix
        cov = np.zeros((3, 3))

        # Áthelyezzük a lokális koordináta rszt. az origóba
        diff = neighbors - centroid
        cov = diff.T @ diff / len(neighbors)

        return cov
import numpy as np

import Helper

class ThresholdStrategy:
    def __init__(self, method, responses, fixed = Helper.fixed_threshold, percentile = Helper.percentile_threshold, k = Helper.k_threshold):
        self._method = method
        self._responses = responses
        self._fixed = fixed
        self._percentile = percentile
        self._k = k

    def compute_threshold(self):
        if self._method == "percentile":
            return self.threshold_percentile()
        elif self._method == "mean_std":
            return self.threshold_mean_std()
        else:
            return self.fixed_threshold()

    def threshold_percentile(self):
        """
        Csak a legfelső X%-ot tartjuk meg.
        Stabil, skála-invariáns.
        """

        T = np.percentile(self._responses, self._percentile)
        return T

    def threshold_mean_std(self):
        """
        T = μ + kσ
        Klasszikus statisztikai küszöb.
        Zajos adatoknál robusztus.
        """

        mu = np.mean(self._responses)
        sigma = np.std(self._responses)

        T = mu + self._k * sigma
        return T


    def fixed_threshold(self):
        return self._fixed

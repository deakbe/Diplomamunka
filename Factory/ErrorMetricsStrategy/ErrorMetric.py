from abc import abstractmethod

class ErrorMetric:
    @abstractmethod
    def compute(self, A_kp, B_kp, T, max_dist):
        pass

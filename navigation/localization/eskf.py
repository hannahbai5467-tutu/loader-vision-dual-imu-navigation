"""Public estimator protocol and implemented joint dual-IMU backend."""
from abc import ABC,abstractmethod


class EstimatorBackend(ABC):
    @abstractmethod
    def initialize(self,reference,calibration): ...

    @abstractmethod
    def predict(self,aligned_imu): ...

    @abstractmethod
    def correct_visual(self,observation): ...

    @abstractmethod
    def update_zero_velocity(self,time_host_s,stationary_evidence): ...

    @abstractmethod
    def estimate(self): ...


from .joint_eskf import DualImuESKF

"""WORLD: metres / radians / seconds; position reference is the hinge pivot."""
from dataclasses import dataclass
from math import isfinite, pi
from typing import Optional


def wrap(value):
    return (value + pi) % (2 * pi) - pi


def finite_vector(value, length, name):
    if len(value) != length or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x) for x in value):
        raise ValueError(name + ' must contain finite numeric values')
    return tuple(float(x) for x in value)


@dataclass(frozen=True)
class ImuSample:
    sensor: str
    sequence: int
    boot_id: int
    mcu_uart_rx_time_us: int
    host_received_monotonic_s: float
    accel_sensor_m_s2: tuple
    gyro_sensor_rad_s: tuple
    euler_sensor_rad: tuple
    # UART completion and host receipt are NOT interchangeable sample times.


@dataclass(frozen=True)
class AlignedImu:
    sample: ImuSample
    time_host_s: float
    source_unwrapped_us: int
    sequence_gap: int


@dataclass(frozen=True)
class VisualObservation:
    capture_time_host_s: float
    received_time_host_s: float
    pivot_world_m: tuple
    front_yaw_rad: Optional[float]
    rear_yaw_rad: Optional[float]
    frame_id: str
    # Only actual vision headings belong here; IMU-derived heading is not vision.


@dataclass(frozen=True)
class WorldReference:
    time_host_s: float
    pivot_world_m: tuple
    front_yaw_rad: float
    rear_yaw_rad: float
    front_imu_yaw_rad: float
    rear_imu_yaw_rad: float
    gyro_static_mean_sensor_rad_s: dict
    accel_static_reference_sensor_m_s2: dict
    source: str = 'stationary_visual_imu_initialization'

    @property
    def heading_offsets_rad(self):
        return {'front': wrap(self.front_yaw_rad-self.front_imu_yaw_rad),
                'rear': wrap(self.rear_yaw_rad-self.rear_imu_yaw_rad)}


@dataclass(frozen=True)
class WorldEstimate:
    time_host_s: float
    pivot_world_m: tuple
    velocity_world_m_s: tuple
    front_yaw_rad: float
    rear_yaw_rad: float
    valid: bool
    source: str = 'visual_initialized_dual_imu_eskf'

    def navigation_state(self):
        p = finite_vector(self.pivot_world_m, 3, 'pivot')
        yaw = finite_vector((self.front_yaw_rad,self.rear_yaw_rad),2,'headings')
        return (p[0],p[1],wrap(yaw[0]),wrap(yaw[0]-yaw[1]))

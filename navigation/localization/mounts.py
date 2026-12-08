"""Apply a measured mounting rotation. Never default to identity."""
import numpy as np


class SensorMount:
    def __init__(self, rotation_body_from_sensor, sensor_from_pivot_body_m):
        if rotation_body_from_sensor is None or sensor_from_pivot_body_m is None:
            raise ValueError('Mount rotation and measured lever arm are required')
        self.rotation=np.asarray(rotation_body_from_sensor,dtype=float)
        self.lever_arm=np.asarray(sensor_from_pivot_body_m,dtype=float)
        if self.rotation.shape!=(3,3) or self.lever_arm.shape!=(3,):raise ValueError('Invalid mount dimensions')
        if not np.isfinite(self.rotation).all() or not np.isfinite(self.lever_arm).all():raise ValueError('Nonfinite mount')
        if not np.allclose(self.rotation@self.rotation.T,np.eye(3),atol=1e-6,rtol=0) or abs(np.linalg.det(self.rotation)-1)>1e-6:
            raise ValueError('Mount rotation must be a right-handed orthonormal matrix')

    def rotate(self,vector):
        v=np.asarray(vector,dtype=float)
        if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError('Invalid sensor vector')
        return tuple(self.rotation@v)

    # Rotating acceleration does not yet perform gravity or lever-arm correction.

"""Build a WORLD reference from a simultaneous, externally confirmed static set.

Stationary confirmation is input evidence for calibration, not a vehicle-stop
rule. No new time/velocity thresholds are imposed on navigation.
"""
import math
from .contracts import WorldReference, finite_vector


def mean3(samples,key):
    rows=[finite_vector(getattr(s.sample,key),3,key) for s in samples]
    return tuple(sum(row[i] for row in rows)/len(rows) for i in range(3))


def build_reference(vision, aligned_samples, stationary_confirmed):
    if stationary_confirmed is not True:raise ValueError('Reference requires confirmed stationary data')
    if vision.front_yaw_rad is None or vision.rear_yaw_rad is None:
        raise ValueError('Initialization needs actual WORLD front and rear headings')
    headings=finite_vector((vision.front_yaw_rad,vision.rear_yaw_rad),2,'WORLD headings')
    pivot=finite_vector(vision.pivot_world_m,3,'WORLD pivot')
    if not math.isfinite(vision.capture_time_host_s):raise ValueError('Invalid visual capture time')
    groups={name:sorted([s for s in aligned_samples if s.sample.sensor==name],key=lambda s:s.time_host_s)
            for name in ('front','rear')}
    if any(not g for g in groups.values()):raise ValueError('Both IMUs are required')
    boots={s.sample.boot_id for group in groups.values() for s in group}
    if len(boots)!=1:raise ValueError('Reference cannot span MCU boots')
    for group in groups.values():
        if len({(s.sample.sequence,s.source_unwrapped_us) for s in group})!=len(group):
            raise ValueError('Duplicate initialization samples')
    start=max(g[0].time_host_s for g in groups.values())
    end=min(g[-1].time_host_s for g in groups.values())
    if not start<=vision.capture_time_host_s<=end:
        raise ValueError('Vision capture must overlap both IMU sample windows')
    nearest={name:min(group,key=lambda s:abs(s.time_host_s-vision.capture_time_host_s)) for name,group in groups.items()}
    return WorldReference(vision.capture_time_host_s,pivot,*headings,
        nearest['front'].sample.euler_sensor_rad[2],nearest['rear'].sample.euler_sensor_rad[2],
        {n:mean3(g,'gyro_sensor_rad_s') for n,g in groups.items()},
        {n:mean3(g,'accel_sensor_m_s2') for n,g in groups.items()})

"""Navigation localization entry. Existing control policies stay in core.py.

During the framework stage, no backend is attached and the existing measured
pose passes through unchanged. A concrete backend can later provide WORLD
pivot x/y plus front/rear headings through this same main navigation entry.
"""
import copy
import math
import threading
from dataclasses import asdict
import numpy as np
from .initialization import build_reference


class WorldPositionProvider:
    def __init__(self):
        self.lock=threading.RLock()
        self.backend=None;self.reference=None;self.last_estimate=None
        self.error=None;self.imu_count={'front':0,'rear':0};self.visual_count=0
        self.source='existing_visual_position_with_world_imu_heading'

    def attach_backend(self,backend):
        with self.lock:
            if self.reference is not None:raise ValueError('Reset reference before replacing estimator')
            self.backend=backend;self.last_estimate=None;self.error=None

    def initialize(self,vision,samples,stationary_confirmed,calibration):
        with self.lock:
            reference=build_reference(vision,samples,stationary_confirmed)
            if self.backend is None:raise ValueError('Concrete estimator backend is not installed')
            self.reference=None;self.last_estimate=None
            self.backend.initialize(reference,calibration)
            self.reference=reference;self.last_estimate=None;self.error=None
            return reference

    def ingest_imu(self,aligned_sample):
        with self.lock:
            if self.reference is None:raise ValueError('Initialize WORLD reference first')
            self.backend.predict(aligned_sample)
            self.imu_count[aligned_sample.sample.sensor]+=1

    def ingest_visual(self,observation):
        with self.lock:
            if self.reference is None:raise ValueError('Initialize WORLD reference first')
            self.backend.correct_visual(observation);self.visual_count+=1

    def observe_stationary(self,time_host_s,evidence):
        """Caller supplies physical evidence; a STOP command is not evidence."""
        with self.lock:
            if self.reference is None:raise ValueError('Initialize WORLD reference first')
            self.backend.update_zero_velocity(time_host_s,evidence)

    def resolve(self,existing_result,now_mono,imu_snapshot):
        """Called AFTER existing vision/IMU checks; no changes to stop policies.

        Missing/invalid estimator outputs explicitly fall back to the already
        validated existing result. Never renew stale estimates with poll time.
        """
        with self.lock:
            self.source='existing_visual_position_with_world_imu_heading'
            if self.backend is None or self.reference is None:return existing_result
            try:
                estimate=self.backend.estimate()
                if estimate is None or not estimate.valid:raise ValueError('Estimator has no valid WORLD position')
                if not math.isfinite(estimate.time_host_s) or estimate.time_host_s>now_mono:
                    raise ValueError('Estimator time is invalid/future')
                # Reuse the current measurement timestamp; no new age limit.
                sample_time=imu_snapshot.get('sample_monotonic_s')
                if sample_time is None or estimate.time_host_s<sample_time:
                    raise ValueError('Estimator has not propagated to current IMU measurement')
                state=np.asarray(estimate.navigation_state(),dtype=float)
                self.last_estimate=estimate;self.error=None;self.source=estimate.source
                _,loader,front,rear=existing_result
                front=copy.deepcopy(front);rear=copy.deepcopy(rear)
                front['heading_deg']=math.degrees(estimate.front_yaw_rad)
                rear['heading_deg']=math.degrees(estimate.rear_yaw_rad)
                return state,loader,front,rear
            except Exception as exc:
                self.error=str(exc)
                return existing_result

    def status(self):
        with self.lock:
            return {'stage':'framework','navigation_position_source':self.source,
                    'backend_attached':self.backend is not None,'world_reference_initialized':self.reference is not None,
                    'reference':None if self.reference is None else asdict(self.reference),
                    'last_estimate':None if self.last_estimate is None else asdict(self.last_estimate),
                    'imu_samples_consumed':dict(self.imu_count),'visual_updates':self.visual_count,
                    'error':self.error,'stop_policy_owner':'existing_core_unchanged',
                    'pending':['concrete_dual_imu_eskf','full_rate_raw_imu_feed','measured_mounts_and_timing']}

"""Timestamped observation buffer; no nearest-frame substitution or extrapolation."""
from bisect import bisect_right
from collections import deque


class ObservationHistory:
    def __init__(self,capacity=4096):
        if not isinstance(capacity,int) or capacity<=0:raise ValueError('Positive buffer capacity required')
        self.samples=deque(maxlen=capacity)

    def append(self,sample):
        if self.samples and sample.time_host_s<self.samples[-1].time_host_s:
            raise ValueError('Merge sensor streams by aligned time before buffering')
        self.samples.append(sample)

    def split_at(self,time_host_s):
        rows=list(self.samples)
        if not rows or not rows[0].time_host_s<=time_host_s<=rows[-1].time_host_s:
            raise ValueError('Visual time is outside buffered history')
        index=bisect_right([s.time_host_s for s in rows],time_host_s)
        return rows[:index],rows[index:]

    # ESKF snapshot/rollback/replay belongs to the concrete backend, not here.

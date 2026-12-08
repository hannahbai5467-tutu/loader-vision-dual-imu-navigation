"""Measured fixed-offset mapper, with wrap/reboot detection, no auto clock guess.

There are no vehicle-stop thresholds here. A source reset invalidates the clock
mapping; consumers receive an explicit error, not a fabricated measurement.
Long-term drift/latency estimation is a separate, not-yet-implemented component.
"""
import math
from .contracts import AlignedImu


class SourceClock:
    def __init__(self, mcu_to_host_offset_s, *, source_time_only=False):
        if mcu_to_host_offset_s is None or not math.isfinite(mcu_to_host_offset_s):
            raise ValueError('Measured MCU-to-host clock offset required')
        self.offset=float(mcu_to_host_offset_s)
        self.source_time_only=source_time_only
        self.boot=None;self.watermark=None;self.previous={};self.requires_realign=False

    def align(self,sample):
        if self.requires_realign:raise ValueError('Source clock requires realignment')
        if self.boot is not None and sample.boot_id!=self.boot:
            self.requires_realign=True
            raise ValueError('MCU reboot: realign clock and reinitialize estimator')
        old=self.previous.get(sample.sensor)
        delta=1
        if old is not None:
            delta=(sample.sequence-old.sample.sequence)&0xffff
            if not 0<delta<0x8000:raise ValueError('Duplicate/out-of-order source sequence')
            gap=sample.host_received_monotonic_s-old.sample.host_received_monotonic_s
            if gap<0:raise ValueError('Host timestamps out of order')
            if gap>=2147.483648:
                self.requires_realign=True
                raise ValueError('Source wrap ambiguous after long silence; realign')
        value=sample.mcu_uart_rx_time_us
        if self.watermark is not None:
            value+=round((self.watermark-value)/(1<<32))*(1<<32)
        if old is not None and value<=old.source_unwrapped_us:raise ValueError('Source time did not advance')
        mapped=value/1e6+self.offset
        if not self.source_time_only and (mapped<0 or mapped>sample.host_received_monotonic_s):
            raise ValueError('Clock offset maps packet into future/negative host time')
        aligned=AlignedImu(sample,mapped,value,delta-1)
        self.boot=sample.boot_id;self.previous[sample.sensor]=aligned
        self.watermark=max(value,self.watermark if self.watermark is not None else value)
        return aligned

"""Bounded stationary steering pulses with delayed-sample settling checks."""
import math


class StoppedSteeringPulse:
    def __init__(self, config):
        self.cfg=dict(config.get('stop_turn_pulse',{}))
        self.reset(0.)

    def reset(self,now):
        self.phase='waiting_feedback';self.deadline=0.;self.output=0.
        self.observe_after=now;self.last_sample=-math.inf;self.previous_angle=None
        self.stable_samples=0;self.pulses=0;self.done=False;self.last_error=None
        self.pulse_sign=0;self.reversals=0

    def cutoff(self,now):
        if self.phase=='pulse' and now>=self.deadline:
            self.neutral(now)
        return self.output if self.phase=='pulse' else 0.

    def neutral(self,now):
        self.output=0.;self.phase='waiting_feedback'
        self.observe_after=now+self.cfg.get('settle_s',.35)
        self.stable_samples=0;self.previous_angle=None

    def update(self,now,angle,target,available_at,measured_at,rate,tolerance):
        self.cutoff(now)
        if not all(math.isfinite(x) for x in (now,angle,target,available_at,measured_at,rate)):
            if self.phase=='pulse':self.neutral(now)
            return 0.
        if available_at>now or now-available_at>self.cfg.get('feedback_max_age_s',2.5):
            if self.phase=='pulse':self.neutral(now)
            return 0.
        error=target-angle
        if not self.cfg.get('require_stable_feedback',True):
            # Use the currently valid feedback; no two-sample stability gate or
            # requirement that a sample was measured after the last pulse.
            if abs(error)<=tolerance:
                self.output=0.;self.done=True;self.phase='complete';return 0.
            if self.phase=='pulse':
                if error*self.pulse_sign<=0:self.neutral(now);return 0.
                return self.output
            if self.done:return 0.
            # A brief neutral interval separates distinct pulses. This is an
            # output interval, not a wait for a new IMU sample.
            if now<self.observe_after:return 0.
            return self.start_pulse(now,error)
        if self.phase=='pulse':
            # Stop early on an observed crossing, but never reverse this pulse.
            if available_at>self.last_sample and (abs(error)<=tolerance or error*self.pulse_sign<=0):
                self.last_sample=available_at;self.neutral(now);return 0.
            return self.output
        if self.done:return 0.
        if available_at<=self.last_sample:return 0.
        self.last_sample=available_at
        # Availability alone does not prove the measurement is post-actuation.
        if measured_at<=self.observe_after:return 0.
        stable_rate=abs(rate)<=math.radians(self.cfg.get('settled_rate_deg_s',3.))
        stable_angle=(self.previous_angle is None or abs(angle-self.previous_angle)<=math.radians(self.cfg.get('settled_delta_deg',.5)))
        self.previous_angle=angle
        self.stable_samples=self.stable_samples+1 if stable_rate and stable_angle else 0
        if self.stable_samples<max(2,int(self.cfg.get('confirm_samples',2))):return 0.
        if abs(error)<=tolerance:
            self.done=True;self.phase='complete';return 0.
        return self.start_pulse(now,error)

    def start_pulse(self,now,error):
        maximum_pulses=self.cfg.get('maximum_pulses',30)
        if maximum_pulses is not None and self.pulses>=maximum_pulses:
            raise ValueError('停车转向脉冲次数达到限制，仍未到位；已停止任务')
        if self.last_error is not None and error*self.last_error<0:self.reversals+=1
        degrees=abs(math.degrees(error))
        if degrees>10:duration,amplitude=self.cfg.get('far_seconds',.10),self.cfg.get('far_command',.30)
        elif degrees>4:duration,amplitude=self.cfg.get('medium_seconds',.075),self.cfg.get('medium_command',.18)
        else:duration,amplitude=self.cfg.get('near_seconds',.04),self.cfg.get('near_command',.08)
        # Crossing makes subsequent corrections gentler, without raising voltage.
        if 'fixed_seconds' in self.cfg:
            duration=max(.025,float(self.cfg['fixed_seconds']))
            amplitude=1.
        else:
            scale=max(.5,.75**self.reversals)
            duration=max(.025,min(.15,float(duration)*scale))
            amplitude=max(.02,min(.5,float(amplitude)*scale))
        self.last_error=error;self.pulse_sign=1 if error>0 else -1
        self.output=self.pulse_sign*amplitude;self.deadline=now+duration
        self.phase='pulse';self.pulses+=1;self.stable_samples=0
        return self.output

    def diagnostics(self):
        return {'phase':self.phase,'pulses':self.pulses,'stable_samples':self.stable_samples,
                'deadline':self.deadline,'observe_after':self.observe_after,'reversals':self.reversals}

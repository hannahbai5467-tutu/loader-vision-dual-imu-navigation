import numpy as np
from scipy.optimize import minimize
from .geometry import advance, footprint, wrap, boundary_excess
from .steering import SteeringFeedback
from .stopped_steering import StoppedSteeringPulse


class MPC:
    def __init__(self, cfg):
        self.cfg = cfg
        self.g, self.n = cfg["geometry"], cfg["navigation"]
        self.path = None
        self.index = 0
        self.warm = np.zeros((4, 2))
        self.last_result = {}
        self.steering = SteeringFeedback(cfg)
        self.tracking_deadband_rad = 0.
        self.stop_turn_target=None
        self.stop_turn_since=None
        self.stop_turn_stable_since=None
        self.stop_turn_phase='driving'
        self.stop_turn_pulse=StoppedSteeringPulse(self.n)

    def set_path(self, path):
        self.path = np.asarray(path)
        self.index = 0
        self.warm[:] = 0
        self.stop_turn_target=None
        self.stop_turn_phase='driving'
        self.stop_turn_pulse.reset(0.)

    def limit_stopped_turn_output(self,command,now):
        if self.stop_turn_target is None:return command
        output=self.stop_turn_pulse.cutoff(now)
        return np.array([0.,output])

    def stopped_turn(self,state,speed,now,target,sigma):
        """Freeze one path joint angle. Stop first, turn, then release travel."""
        restart=np.deg2rad(self.n.get('stop_turn_trigger_deg',self.n['steering']['angle_restart_deg']))
        if self.tracking_deadband_rad:
            restart = self.tracking_deadband_rad
        tolerance=np.deg2rad(self.n.get('stop_turn_complete_deg',self.n['steering']['angle_tolerance_deg']))
        if self.stop_turn_target is None:
            if abs(target-state[3])<=restart+1e-12:return None
            self.steering.tracking_deadband_rad = 0.
            self.stop_turn_target=float(target)
            self.stop_turn_since=now;self.stop_turn_stable_since=None
            confirm_stop = bool(self.tracking_deadband_rad) or self.n.get('stop_turn_confirm_stop',True)
            self.stop_turn_phase='waiting_stop' if confirm_stop else 'turning'
            self.stop_turn_pulse.reset(now)
            self.warm[:]=0
            if not confirm_stop:
                # Send neutral first, without waiting for a stationary estimate.
                self.last_result={'safe':True,'target_articulation_rad':target,'stop_turn_state':'stop_requested'}
                return np.zeros(2)
        target=self.stop_turn_target
        self.last_result={'safe':True,'target_articulation_rad':target,'stop_turn_state':self.stop_turn_phase}
        if now-self.stop_turn_since>self.n.get('stop_turn_timeout_s',90.):
            raise ValueError('停车调整转向超时，已停止任务')
        if self.stop_turn_phase=='waiting_stop':
            self.steering.target_angle=target;self.steering.angle_error=target-state[3]
            self.steering.angle_settled=False;self.steering.integral=0.
            self.steering.commands.append((now,0.))
            if abs(speed)>self.n.get('stop_turn_max_speed_m_s',.01):
                self.stop_turn_stable_since=None
            elif self.stop_turn_stable_since is None:self.stop_turn_stable_since=now
            elif now-self.stop_turn_stable_since>=self.n.get('stop_turn_settle_s',.3):
                self.stop_turn_phase='turning'
                self.stop_turn_pulse.reset(now)
            # This cycle is always neutral, including the stop-to-turn transition.
            return np.zeros(2)
        # Stationary articulation moves the pivot as well: check that prediction.
        s=np.array(state,dtype=float);dt=self.n['horizon_dt']
        rate_limit=np.deg2rad(self.n['max_steer_rate_deg'])
        margin=self.n['footprint_margin']+min(.06,2*sigma)
        boundary_tolerance=1e-9 if self.n.get('boundary_mode')=='pivot_path' else .002
        for _ in range(self.n['horizon_steps']):
            rate=np.clip((target-s[3])/dt,-rate_limit,rate_limit)
            s=advance(s,0.,rate,dt,self.g)
            if np.max(boundary_excess(s,self.cfg,margin))>boundary_tolerance:
                self.last_result={'safe':False,'reason':'停车转向的预测轨迹超出场地边界','stop_turn_state':'turning'}
                return np.zeros(2)
        steer=self.stop_turn_pulse.update(now,state[3],target,self.steering.observation_time,
            self.steering.measurement_time,self.steering.rate if self.steering.rate is not None else float('nan'),tolerance)
        self.steering.target_angle=target;self.steering.angle_error=target-state[3]
        self.steering.angle_settled=self.stop_turn_pulse.done
        self.steering.integral=0.;self.steering.previous_target=0.
        self.steering.last_control_time=now;self.steering.commands.append((now,steer))
        self.last_result['stop_turn_pulse']=self.stop_turn_pulse.diagnostics()
        self.last_result['stop_turn_state']='turning' if steer else (
            'waiting_turn_feedback' if self.stop_turn_pulse.cfg.get('require_stable_feedback',True) else 'pulse_neutral')
        if self.stop_turn_pulse.done:
            self.stop_turn_target=None;self.stop_turn_phase='driving';self.warm[:]=0
            # Fixed-voltage pulses use a different map from moving steering;
            # do not use their commands to learn moving-control gains.
            self.steering.commands.clear()
            self.last_result['stop_turn_state']='turn_complete'
        return np.array([0.,steer])

    def control(self, state, goal, speed, sigma, now):
        path = self.path
        direction = np.sign(path[min(self.index+1, len(path)-1), 4])
        phase_end = len(path)-1
        for j in range(self.index+2, len(path)):
            if path[j, 4]*direction < 0:
                phase_end = j-1
                break
        if phase_end < len(path)-1 and np.linalg.norm(state[:2]-path[phase_end, :2]) < .035 and abs(speed) < .025:
            self.index = phase_end+1
            direction = np.sign(path[self.index, 4])
            phase_end = len(path)-1
            for j in range(self.index+1, len(path)):
                if path[j, 4]*direction < 0:
                    phase_end = j-1
                    break
        end = min(phase_end+1, self.index+30)
        candidates = path[self.index:end]
        distances = np.sum((candidates[:, :2]-state[:2])**2, axis=1)+.006*wrap(candidates[:, 2]-state[2])**2
        self.index += int(np.argmin(distances))
        horizon, dt = self.n["horizon_steps"], self.n["horizon_dt"]
        maxv, maxr = self.n["max_speed"], np.deg2rad(self.n["max_steer_rate_deg"])
        remaining = phase_end-self.index
        final_phase = phase_end == len(path)-1
        target = goal if final_phase else path[phase_end, :3]
        terminal = remaining < 3 and np.linalg.norm(state[:2]-target[:2]) < .1
        stop_before_turn=bool(self.tracking_deadband_rad or self.n.get('stop_before_turn',False))
        moving_turn_allowed=bool(not stop_before_turn or self.n.get('allow_moving_turn',False))
        moving_tracking = bool(moving_turn_allowed and self.n.get('keep_moving_while_tracking',False) and not terminal and direction!=0)
        tracking_speed = direction*min(maxv,self.n['nominal_drive_speed'])
        refs = []
        for k in range(horizon):
            idx = min(phase_end, self.index+2+round((k+1)*dt/.1))
            refs.append(path[idx].copy())
        refs = np.asarray(refs)
        if terminal:
            refs[:, :3] = target[:3]
            refs[:, 4:6] = 0
        target_alpha=float(refs[0,3])
        if self.stop_turn_target is None:
            self.steering.tracking_deadband_rad = self.tracking_deadband_rad
        hold_steering = self.steering.within_tracking_deadband(target_alpha, state[3])
        if stop_before_turn and not hold_steering:
            stopped=self.stopped_turn(state,speed,now,target_alpha,sigma)
            if stopped is not None:return stopped
        margin = self.n["footprint_margin"]+min(.06, 2*sigma)
        def rollout(flat, return_path=False):
            controls = flat.reshape(4, 2)
            s = np.array(state)
            value = 0.
            out = []
            for k in range(horizon):
                u = controls[min(3, k*4//horizon)]
                proposed_alpha = s[3]+u[1]*dt
                limit = np.deg2rad(self.g["max_articulation_deg"])
                value += 50*(proposed_alpha-np.clip(proposed_alpha, -limit, limit))**2
                s = advance(s, u[0], u[1], dt, self.g)
                e = s[:2]-refs[k, :2]
                yaw = wrap(s[2]-refs[k, 2])
                value += (90 if terminal else 100)*np.dot(e, e)+(12.0 if terminal else 4.)*yaw*yaw
                if not terminal:
                    value += .5*(s[3]-refs[k, 3])**2+.3*(u[0]-refs[k, 4])**2
                value += .012*u[1]**2+.01*u[0]**2
                excess = boundary_excess(s, self.cfg, margin)
                value += 20000*np.sum(excess**2)
                out.append(s.copy())
            value += .02*np.sum(np.diff(controls, axis=0)**2)
            return np.asarray(out) if return_path else value
        if np.max(np.abs(self.warm)) < 1e-8 and not terminal:
            self.warm[:, 0] = refs[0, 4]
            self.warm[:, 1] = refs[0, 5]
        v_bounds = (-maxv, maxv) if terminal and final_phase else ((0, maxv) if direction >= 0 else (-maxv, 0))
        if moving_tracking:
            # Enforce travel inside the prediction/optimization, never insert a
            # drive command after collision checking a stationary prediction.
            v_bounds = (tracking_speed,tracking_speed)
        rate_bounds=(-maxr,maxr) if moving_turn_allowed else (0.,0.)
        bounds = [v_bounds, rate_bounds]*4
        if hold_steering:
            bounds[1] = (0., 0.)  # Predict the neutral steering output of this cycle.
        result = minimize(rollout, self.warm.ravel(), method="L-BFGS-B",
                          bounds=bounds,
                          options={"maxiter": 18, "ftol": 1e-5, "maxls": 12})
        self.warm = result.x.reshape(4, 2)
        desired_v, desired_r = self.warm[0]
        predicted = rollout(result.x, True)
        tolerance = 1e-9 if self.n.get('boundary_mode')=='pivot_path' else .002
        if any(np.max(boundary_excess(s,self.cfg,margin)) > tolerance for s in predicted):
            self.last_result = {"safe": False, "reason": "预测行驶轨迹超出场地边界"}
            return np.zeros(2)
        self.last_result = {"safe": True, "cost": float(result.fun), "optimizer_success": bool(result.success),
                            "moving_tracking":moving_tracking,"terminal":bool(terminal)}
        # Speed feedback is EKF-derived, never wheel/physics velocity.
        if moving_tracking:
            drive = tracking_speed/self.n['nominal_drive_speed']
        else:
            drive = (desired_v+.35*(desired_v-speed))/self.n["nominal_drive_speed"]
            if abs(drive) > .02:
                drive += np.sign(drive)*.025
        drive = np.clip(drive, -maxv/self.n["nominal_drive_speed"], maxv/self.n["nominal_drive_speed"])
        # Use an absolute target from the path, not alpha + rate*dt, which
        # would move the target each cycle and defeat an angle arrival check.
        self.last_result['target_articulation_rad']=target_alpha
        if not moving_turn_allowed:
            steer=0.
            self.last_result['stop_turn_state']='driving'
        else:
            steer = self.steering.control_angle(target_alpha, now, state[3])
            self.last_result['stop_turn_state']='moving_turn' if abs(steer)>1e-9 else 'driving'
        return np.clip([drive, steer], -1, 1)

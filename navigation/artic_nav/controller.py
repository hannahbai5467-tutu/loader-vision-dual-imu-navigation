import math
import numpy as np
from scipy.optimize import minimize
from .geometry import advance, footprint, wrap, boundary_excess
from .steering import SteeringFeedback
from .stopped_steering import StoppedSteeringPulse
from .preview import FrontPath
from .gear import ChangePoint, gear_span


class MPC:
    def __init__(self, cfg):
        self.cfg = cfg
        self.g, self.n = cfg["geometry"], cfg["navigation"]
        self.path = None
        self.index = 0
        self.warm = np.zeros((4, 2))
        self.cusp_stop = None
        self.managed_shifts = False
        self.reverse_ceiling = None
        self.last_result = {}
        self.forward_only = False
        self.steering = SteeringFeedback(cfg)
        self.stop_turn_threshold_rad = 0.
        self.stop_turn_target=None
        self.stop_turn_since=None
        self.stop_turn_stable_since=None
        self.stop_turn_phase='driving'
        self.stop_turn_pulse=StoppedSteeringPulse(self.n)

    def set_path(self, path):
        self.path = np.asarray(path)
        self.reverse_ceiling = None
        self.front_path = FrontPath(self.path,self.g['front_length'])
        self.cusp_stop = None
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
        if self.stop_turn_threshold_rad:
            restart = self.stop_turn_threshold_rad
        tolerance=np.deg2rad(self.n.get('stop_turn_complete_deg',self.n['steering']['angle_tolerance_deg']))
        if self.stop_turn_target is None:
            if abs(target-state[3])<=restart+1e-12:return None
            self.steering.tracking_deadband_rad = 0.
            self.stop_turn_target=float(target)
            self.stop_turn_since=now;self.stop_turn_stable_since=None
            confirm_stop = bool(self.stop_turn_threshold_rad) or self.n.get('stop_turn_confirm_stop',True)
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

    def fixed_forward_in_bounds(self,state,steer,sigma,ttl):
        """Check one actual forward command lease including early steer cutoff."""
        n = max(1,math.ceil(ttl/.05))
        margin = self.n['footprint_margin']+min(.06,2*sigma)
        tolerance = 1e-9 if self.n.get('boundary_mode')=='pivot_path' else .002
        rate = math.copysign(math.radians(self.n['max_steer_rate_deg']),steer)
        for turn in ((0.,rate) if steer else (0.,)):
            s = state
            for _ in range(n):
                s = advance(s,self.n['nominal_drive_speed'],turn,ttl/n,self.g)
                if not np.all(boundary_excess(s,self.cfg,margin)<=tolerance):
                    return False
        return True

    def change_point(self, state, span=None):
        return ChangePoint.near(self.path, self.front_path.arc, self.index, state, self.n, span=span)

    def finish_shift(self, end):
        if end != gear_span(self.path,self.index)[1] or end+1 >= len(self.path):
            raise ValueError('换向路径已变化，已停车')
        self.index = end+1
        self.reverse_ceiling = None
        self.cusp_stop = None
        self.warm[:] = 0.
        self.steering.integral = self.steering.previous_target = 0.
        self.steering.angle_settled = False
        self.steering.target_angle = self.steering.angle_error = None
        self.steering.commands.clear()
        self.stop_turn_target = None
        self.stop_turn_phase = 'driving'

    def control(self, state, goal, speed, sigma, now, *, simulate_drive=False):
        path = self.path
        # At a cusp the nearest row may already be the end of the current
        # gear. Do not select the next gear until the stop below is measured.
        direction, phase_end = gear_span(path,self.index)
        point = self.change_point(state,(direction,phase_end))
        # On the vehicle only Engine can release a change of direction, after
        # checking neutral SET receipts and independent post-stop observations.
        if (not self.managed_shifts and point and point.distance < point.RADIUS
                and (point.stop_due or self.cusp_stop == phase_end) and abs(speed)<.025):
            self.finish_shift(phase_end)
            direction, phase_end = gear_span(path,self.index)
        end = min(phase_end+1, self.index+30)
        candidates = path[self.index:end]
        distances = np.sum((candidates[:, :2]-state[:2])**2, axis=1)+.006*wrap(candidates[:, 2]-state[2])**2
        self.index += int(np.argmin(distances))
        point = self.change_point(state,(direction,phase_end))
        if point and ((self.managed_shifts and point.brake_now) or
                      (not self.managed_shifts and point.stop_due and point.distance >= point.RADIUS)):
            # Never solve an in-place steering manoeuvre against a missed cusp.
            self.last_result = dict(safe=True, shift_stop=True, stop_turn_state='waiting_shift',
                                    target_articulation_rad=float(state[3]), mpc_steering=False,
                                    **point.details())
            return np.zeros(2)
        horizon, dt = self.n["horizon_steps"], self.n["horizon_dt"]
        maxv, maxr = self.n["max_speed"], np.deg2rad(self.n["max_steer_rate_deg"])
        if point and direction < 0 and not simulate_drive and not point.brake_now:
            maxv = min(maxv, point.reverse_cap(self.n))
        if self.managed_shifts and direction < 0 and self.reverse_ceiling is not None:
            maxv = min(maxv,self.reverse_ceiling)
        remaining = phase_end-self.index
        final_phase = phase_end == len(path)-1
        target = goal if final_phase else path[phase_end, :3]
        terminal = remaining < 3 and np.linalg.norm(state[:2]-target[:2]) < .1
        stop_before_turn=bool(self.n.get('stop_before_turn',self.stop_turn_threshold_rad))
        moving_turn_allowed=bool(not stop_before_turn or self.n.get('allow_moving_turn',False))
        moving_tracking = bool(moving_turn_allowed and self.n.get('keep_moving_while_tracking',False) and not terminal and direction!=0)
        tracking_speed = direction*min(maxv,self.n['nominal_drive_speed'])
        reverse_hold = direction < 0 and self.stop_turn_threshold_rad > 0.
        first_block_steps = (horizon + 3) // 4
        preview = self.n.get('preview')
        preview_mode = bool(preview and not stop_before_turn and not reverse_hold
                            and self.n.get('keep_moving_while_tracking',False))
        use_preview = preview_mode and moving_tracking
        speed_step = (preview['acceleration_m_s2']/self.n['control_hz']
                      if preview_mode and simulate_drive else None)
        if speed_step and not final_phase and np.linalg.norm(state[:2]-target[:2])<.05:
            terminal = True
            use_preview = moving_tracking = False
        preview_info = {}
        stop_after = horizon
        if use_preview:
            refs,aim,look,left,tracking_speed,cap = self.front_path.preview(
                state,self.index,phase_end,speed,tracking_speed,dt,horizon,preview,speed_step)
            # A Hybrid A* endpoint can be up to 3.5 cm and 5 deg from the
            # actual goal. Steer toward the requested pose on final approach.
            if final_phase and left>0.:
                delta = np.array(target[:3])-path[phase_end,:3]
                delta[2] = wrap(delta[2])
                distance_to_end = left - abs(tracking_speed)*dt*np.arange(1,horizon+1)
                blend = np.clip(1.-distance_to_end/preview['max_m'],0.,1.)
                refs[:,:3] += blend[:,None]*delta
                f = max(0.,1.-(left-look)/preview['max_m'])
                old = aim[2]
                aim[:3] += f*delta
                aim[0] += self.g['front_length']*(math.cos(aim[2])-math.cos(old))
                aim[1] += self.g['front_length']*(math.sin(aim[2])-math.sin(old))
            # Interpolate the predicted front axle at the *same* arc distance
            # as the preview target. The target is never past the current gear.
            step = look / (abs(tracking_speed)*dt)
            preview_idx = min(horizon-1,int(step))
            fraction = step-preview_idx
            sn,cs = math.sin(aim[2]),math.cos(aim[2])
            lf = self.g['front_length']
            def lateral(x,y,theta):
                return cs*(y-aim[1])-sn*(x-aim[0])+lf*math.sin(theta-aim[2])
            preview_info = dict(preview_m=look, preview_xy_m=aim[:2].tolist(),
                                speed_ref_m_s=tracking_speed, curve_limit_m_s=cap,
                                remaining_m=left, simulated_drive=simulate_drive)
            # The approach ends in a stop, not 1.8 s of driving beyond it.
            # Never shorten the first commanded block or suppress its checks.
            if left>1e-6 and remaining>0:
                stop_after = max(first_block_steps,math.ceil(left/(abs(tracking_speed)*dt)))
        else:
            # Preserve absolute targets for stationary pulses and reverse holds.
            indices = [min(phase_end,self.index+2+round((k+1)*dt/.1)) for k in range(horizon)]
            refs = path[indices].copy()
        if terminal:
            refs[:, :3] = target[:3]
            refs[:, 4:6] = 0
        target_alpha=float(refs[0,3])
        if self.stop_turn_target is None:
            self.steering.tracking_deadband_rad = self.stop_turn_threshold_rad if direction < 0 else 0.
        if stop_before_turn:
            stopped=self.stopped_turn(state,speed,now,target_alpha,sigma)
            if stopped is not None:return stopped
        hold_steering = self.steering.within_tracking_deadband(target_alpha, state[3])
        margin = self.n["footprint_margin"]+min(.06, 2*sigma)
        limit = math.radians(self.g["max_articulation_deg"])
        if self.n.get('boundary_mode')=='pivot_path':
            # Convert the field polygon to half-spaces once per solve. Final
            # acceptance still runs the independent full boundary check below.
            poly = np.asarray(self.n['boundary_polygon_m'],float)
            edge = np.roll(poly,-1,axis=0)-poly
            normal = np.column_stack((-edge[:,1],edge[:,0]))/np.linalg.norm(edge,axis=1)[:,None]
            normal *= np.sign(np.sum(poly[:,0]*edge[:,1]-poly[:,1]*edge[:,0]))
            offset = np.sum(poly*normal,axis=1)
            def excess_at(s):
                return np.maximum(offset-normal@s[:2],0.)
        else:
            def excess_at(s):
                return boundary_excess(s,self.cfg,margin)
        def rollout(flat, return_path=False):
            controls = flat.reshape(4, 2)
            s = np.array(state)
            value = 0.
            out = []
            for k in range(horizon):
                u = controls[min(3, k*4//horizon)]
                proposed_alpha = s[3]+u[1]*dt
                value += 50*max(0.,abs(proposed_alpha)-limit)**2
                previous = s
                s = advance(s, u[0] if k<stop_after else 0., u[1], dt, self.g)
                if use_preview and k == preview_idx:
                    x,y = previous[:2]+fraction*(s[:2]-previous[:2])
                    theta = previous[2]+fraction*wrap(s[2]-previous[2])
                    ey = lateral(x,y,theta)
                    heading = wrap(theta-aim[2])
                    value += preview['lateral_weight']*ey**2+preview['heading_weight']*heading**2
                    if return_path:
                        preview_info.update(preview_error_m=float(ey),preview_yaw_rad=float(heading))
                e = s[:2]-refs[k, :2]
                yaw = wrap(s[2]-refs[k, 2])
                value += (90 if terminal else 100)*np.dot(e, e)+(12.0 if terminal else 4.)*yaw*yaw
                # At a direction change, the next segment also depends on
                # rear yaw. Track the planned joint through the stop, with
                # the same weight as the moving front heading.
                if not final_phase and moving_turn_allowed and not reverse_hold:
                    value += 4.*(s[3]-refs[k, 3])**2
                if not terminal:
                    value += .5*(s[3]-refs[k, 3])**2+.3*(u[0]-refs[k, 4])**2
                value += .012*u[1]**2+.01*u[0]**2
                excess = excess_at(s)
                value += 20000*np.dot(excess,excess)
                if return_path:
                    out.append(s)
            value += .02*np.sum(np.diff(controls, axis=0)**2)
            if use_preview:
                # Penalize an abrupt change relative to the previous requested
                # rate as well as changes between future blocks.
                value += preview['rate_change_weight']*(controls[0,1]-self.steering.previous_target)**2
            return np.asarray(out) if return_path else value
        if np.max(np.abs(self.warm)) < 1e-8 and not terminal:
            self.warm[:, 0] = refs[0, 4]
            self.warm[:, 1] = refs[0, 5]
        v_bounds = (0, maxv) if direction >= 0 else (-maxv, 0)
        if terminal and final_phase and not self.forward_only and not preview_mode:
            v_bounds = (-maxv, maxv)
        if moving_tracking:
            # Enforce travel inside the prediction/optimization, never insert a
            # drive command after collision checking a stationary prediction.
            v_bounds = (tracking_speed,tracking_speed)
        at_cusp = bool(not self.managed_shifts and point and point.distance < point.RADIUS and
                       (point.stop_due or self.cusp_stop == phase_end))
        if at_cusp:
            self.cusp_stop = phase_end
            v_bounds = (0.,0.)
            stop_after = 0
        else:
            self.cusp_stop = None
        # Once stopped inside the endpoint tolerance, finish yaw alignment
        # without restarting for sub-millimetre longitudinal corrections.
        align_only = (preview_mode and final_phase and terminal and simulate_drive
                      and abs(speed)<1e-6 and
                      np.linalg.norm(state[:2]-target[:2])<self.n['position_tolerance'])
        if align_only:
            v_bounds = (0.,0.)
        rate_bounds=(-maxr,maxr) if moving_turn_allowed else (0.,0.)
        bounds = [v_bounds, rate_bounds]*4
        if terminal and not (at_cusp or align_only) and speed_step is not None and direction:
            current = np.clip(direction*speed,0.,maxv)
            lo,hi = max(0.,current-speed_step),min(maxv,current+speed_step)
            bounds[0] = (lo,hi) if direction>0 else (-hi,-lo)
        if hold_steering:
            bounds[1] = (0., 0.)  # Predict the neutral steering output of this cycle.
        result = minimize(rollout, self.warm.ravel(), method="L-BFGS-B",
                          bounds=bounds,
                          options={"maxiter": 32, "ftol": 1e-5, "maxls": 12})
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            self.warm[:] = 0.
            self.last_result = {"safe": False, "reason": "MPC 控制结果非有限值"}
            return np.zeros(2)
        self.warm = result.x.reshape(4, 2)
        desired_v, desired_r = self.warm[0]
        predicted = rollout(result.x, True)
        tolerance = 1e-9 if self.n.get('boundary_mode')=='pivot_path' else .002
        if any(np.max(boundary_excess(s,self.cfg,margin)) > tolerance for s in predicted):
            self.last_result = {"safe": False, "reason": "预测行驶轨迹超出场地边界"}
            return np.zeros(2)
        self.last_result = {**preview_info,"safe": True, "cost": float(result.fun), "optimizer_success": bool(result.success),
                            "moving_tracking":moving_tracking,"terminal":bool(terminal)}
        if point:
            self.last_result.update(point.details())
            if direction < 0:
                self.last_result['reverse_limit_m_s'] = float(maxv)
        # Speed feedback is EKF-derived, never wheel/physics velocity.
        if moving_tracking:
            drive = tracking_speed/self.n['nominal_drive_speed']
        else:
            drive = (desired_v+.35*(desired_v-speed))/self.n["nominal_drive_speed"]
            if abs(drive) > .02:
                drive += np.sign(drive)*.025
        drive = np.clip(drive, -maxv/self.n["nominal_drive_speed"], maxv/self.n["nominal_drive_speed"])
        if at_cusp:
            drive = 0.
        elif terminal and (not final_phase or preview_mode):
            # Tiny alternating speed errors must not switch the DAC back
            # and forth between forward and reverse during final alignment.
            drive = desired_v/self.n['nominal_drive_speed']
        if self.forward_only:
            drive = max(0., drive)
        if terminal and drive>0 and not simulate_drive:
            # A tiny positive request is a whole forward tick on the DAC.
            # Hold neutral when it would overshoot the longitudinal target.
            along = np.dot(target[:2]-state[:2],[math.cos(state[2]),math.sin(state[2])])
            if along < .5*self.n['nominal_drive_speed']/self.n['control_hz']:
                drive = 0.
        # The first rate is held for a whole optimization block in rollout().
        # Use that block's absolute endpoint for the IMU cutoff and coast guard.
        # Retain the path-angle policy for stop turns and special reverse deadbands.
        self.last_result['path_articulation_rad'] = target_alpha
        self.last_result['mpc_rate_rad_s'] = float(desired_r)
        use_mpc = (moving_turn_allowed and (abs(drive) > 1e-9 or terminal)
                   and not reverse_hold and abs(state[3]) <= self.steering.limit
                   and result.success)
        if use_mpc:
            target_alpha = float(predicted[first_block_steps - 1, 3])
        self.last_result['mpc_steering'] = bool(use_mpc)
        self.last_result['target_articulation_rad']=target_alpha
        if not moving_turn_allowed:
            steer=0.
            self.last_result['stop_turn_state']='driving'
        else:
            steer = self.steering.control_angle(target_alpha, now, state[3],
                                                rate_request=desired_r if use_mpc else None)
            self.last_result['stop_turn_state']='moving_turn' if abs(steer)>1e-9 else 'driving'
        if drive>0 and not simulate_drive and not self.fixed_forward_in_bounds(state,steer,sigma,.25):
            self.last_result.update(safe=False,reason='固定前进档在指令有效期内可能越界')
            return np.zeros(2)
        return np.clip([drive, steer], -1, 1)

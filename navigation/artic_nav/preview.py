"""Metric preview for an articulated vehicle. All path rows still store the pivot."""
import math

import numpy as np


def front_xy(state, length):
    return np.array([state[0]+length*math.cos(state[2]),
                     state[1]+length*math.sin(state[2])])


class FrontPath:
    """Arc length at the front axle, whose longitudinal speed is the MPC input."""

    def __init__(self, path, length):
        self.length = length
        self.path = path
        self.yaw = np.unwrap(path[:, 2])
        self.xy = path[:, :2]+length*np.column_stack((np.cos(self.yaw),np.sin(self.yaw)))
        self.arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.xy,axis=0),axis=1))]

    def sample(self, distance, start, end):
        """Interpolate within one gear, with continuous yaw even across +/-pi."""
        arc = self.arc[start:end+1]
        rows = self.path[start:end+1]
        cols = [self.xy[start:end+1,0], self.xy[start:end+1,1],
                self.yaw[start:end+1],rows[:,3],rows[:,4],rows[:,5]]
        return np.column_stack([np.interp(distance,arc,col) for col in cols])

    def preview(self, state, index, end, speed, cruise, dt, horizon, options, speed_step):
        # The planner tags each row with the gear used to reach it. Include the
        # cusp itself, never the approach from the other direction.
        start = index
        if index and (index == end or self.path[index,4]*self.path[index+1,4] > 0):
            start -= 1
        point = front_xy(state,self.length)
        # Project only locally; a global nearest point can jump to a return leg.
        last = min(index+1,end)
        a,b = self.xy[start:last], self.xy[start+1:last+1]
        progress = self.arc[index]
        if len(a):
            delta = b-a
            fraction = np.clip(np.sum((point-a)*delta,axis=1) /
                               np.maximum(np.sum(delta*delta,axis=1),1e-14),0.,1.)
            j = np.argmin(np.sum((a+delta*fraction[:,None]-point)**2,axis=1))
            progress = self.arc[start+j]+fraction[j]*np.linalg.norm(delta[j])

        left = self.arc[end]-progress
        look = min(left, max(options['min_m'],min(options['max_m'],
                                                  abs(speed)*options['time_s'])))
        # Bound the simulated forward speed by front yaw and articulation
        # rate demand along the upcoming arc (d angle / ds times speed).
        upper = min(end, np.searchsorted(self.arc,progress+look,side='left'))
        lower = max(start,np.searchsorted(self.arc,progress,side='right')-1)
        vmax = abs(cruise)
        if upper>lower:
            window = slice(lower,upper+1)
            ds = np.maximum(np.diff(self.arc[window]),1e-8)
            curvature = np.abs(np.diff(self.yaw[window]))/ds
            slope = np.abs(np.diff(self.path[window,3]))/ds
            local = np.minimum(math.radians(options['yaw_deg_s'])/np.maximum(curvature,1e-8),
                               math.radians(options['joint_deg_s'])/np.maximum(slope,1e-8))
            # Keep enough distance for deceleration rather than alternating
            # between two speeds as a bend crosses the preview window.
            # Reserve a short lead before an upcoming rate limit. A short
            # gap between opposite steering primitives should not cause a
            # burst of acceleration immediately followed by braking.
            lead = options['speed_lead_s']*options['min_speed_m_s']
            distance = np.maximum(self.arc[lower:upper]-progress-lead,0.)
            vmax = min(vmax,np.sqrt(np.min(local**2+2*options['acceleration_m_s2']*distance)))
        cap = min(abs(cruise),max(options['min_speed_m_s'],min(vmax,left/options['approach_s'])))
        # A positive DAC command is a fixed gear. Never assume that reducing
        # its amplitude slows the physical vehicle or shortens its swept path.
        v = abs(cruise)
        if speed_step is not None:
            current = max(0.,speed*math.copysign(1.,cruise))
            v = min(v, max(current-speed_step,min(current+speed_step,cap)))
        travel = v*dt*np.arange(1,horizon+1)
        look = max(0., min(look,travel[-1]))
        rows = self.sample(progress+np.r_[travel,look],start,end)
        aim = rows[-1]
        # Return pivot references for the existing model, keep the extra
        # preview point in front-axle coordinates for the lateral residual.
        refs = rows[:-1]
        refs[:,0] -= self.length*np.cos(refs[:,2])
        refs[:,1] -= self.length*np.sin(refs[:,2])
        return refs,aim,float(look),float(left),math.copysign(v,cruise),float(cap)


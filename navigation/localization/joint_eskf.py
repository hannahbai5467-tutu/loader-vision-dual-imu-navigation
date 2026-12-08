"""30-error-state ESKF: two sensor positions/velocities, body attitudes and biases.
Right-local SO(3) errors; common hinge constraint; timestamped observation replay.
No actuator commands or navigation stopping policy in this module.
"""
import bisect
import copy
import math
import numpy as np
from .contracts import WorldEstimate, wrap
from .mounts import SensorMount

NAMES = ('front', 'rear')

# SPI commissioning may omit the unmeasured bias terms. These are model
# assumptions applied in memory, never measurements written to calibration.
SPI_OPTIONAL_BIASES = {'initial_std.accel_bias_m_s2'}
for side in NAMES:
    SPI_OPTIONAL_BIASES.update({
        side + '.accel_bias_sensor_m_s2',
        side + '.noise_parameters.accel_bias_walk',
        side + '.noise_parameters.gyro_bias_walk',
    })

def omit_missing_bias(cfg, path):
    return cfg.get('position_mode') == 'spi_after_reference' and path in SPI_OPTIONAL_BIASES

def model_std(cfg, value, path):
    if value is None and omit_missing_bias(cfg, path):
        return 0.
    return positive(value, path)

def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])

def exp_so3(v):
    a=np.linalg.norm(v);K=skew(v)
    if a<1e-8:return np.eye(3)+K+.5*K@K
    return np.eye(3)+math.sin(a)/a*K+(1-math.cos(a))/a**2*K@K

def right_jacobian(v):
    a=np.linalg.norm(v);K=skew(v)
    if a<1e-6:return np.eye(3)-.5*K+K@K/6
    return np.eye(3)-(1-math.cos(a))/a**2*K+(a-math.sin(a))/a**3*K@K

def positive(value,name):
    if value is None or isinstance(value,bool) or not np.isfinite(value) or value<=0:
        raise ValueError('Measured positive parameter required: '+name)
    return float(value)

class DualImuESKF:
    def __init__(self):self.initialized=False

    def initialize(self,reference,calibration):
        self.initialized=False;self.cfg=copy.deepcopy(calibration)
        self.mounts={};self.states=[];self.held=[];self.noises=[]
        self.gravity=np.array([0.,0.,-9.80665])  # SI, WORLD +Z up
        self.sign=self.cfg.get('specific_force_sign')
        if self.sign not in (-1,1):raise ValueError('specific_force_sign must be measured +1 or -1')
        for name,yaw in zip(NAMES,(reference.front_yaw_rad,reference.rear_yaw_rad)):
            c=self.cfg[name];mount=SensorMount(c['rotation_body_from_sensor'],c['sensor_from_pivot_body_m'])
            self.mounts[name]=mount;M=np.asarray(mount.rotation)
            bg_s=c.get('gyro_bias_sensor_rad_s')
            if bg_s is None:bg_s=reference.gyro_static_mean_sensor_rad_s[name]
            ba_s=c.get('accel_bias_sensor_m_s2')
            if ba_s is None and omit_missing_bias(self.cfg, name+'.accel_bias_sensor_m_s2'):
                ba_s=np.zeros(3)
            if np.asarray(ba_s).shape != (3,) or not np.isfinite(np.asarray(ba_s,float)).all():
                raise ValueError(name+': measured accel bias required')
            bg=M@np.asarray(bg_s,float);ba=self.sign*M@np.asarray(ba_s,float)
            acc=self.sign*M@np.asarray(reference.accel_static_reference_sensor_m_s2[name])
            gyro=M@np.asarray(reference.gyro_static_mean_sensor_rad_s[name]);f=acc-ba
            if not np.isfinite(f).all() or np.linalg.norm(f)<1e-6:raise ValueError('Invalid gravity reference')
            roll=math.atan2(f[1],f[2]);pitch=math.atan2(-f[0],math.hypot(f[1],f[2]))
            R=exp_so3([0,0,yaw])@exp_so3([0,pitch,0])@exp_so3([roll,0,0])
            lever=np.asarray(mount.lever_arm)
            self.states.append(dict(p=np.asarray(reference.pivot_world_m)+R@lever,v=np.zeros(3),R=R,bg=bg,ba=ba))
            self.held.append((acc,gyro));noise=c['noise_parameters']
            self.noises.append([model_std(self.cfg,noise.get(k),name+'.noise_parameters.'+k) for k in
                ('accel_density','gyro_density','gyro_bias_walk','accel_bias_walk')])
        measurements = ('hinge_std_m',) if self.cfg.get('position_mode') == 'spi_after_reference' else (
            'visual_position_std_m','visual_heading_std_rad','hinge_std_m','zupt_std_m_s')
        self.sigmas={k:positive(self.cfg.get(k),k) for k in measurements}
        initial=self.cfg.get('initial_std') or {}
        std=[model_std(self.cfg,initial.get(k),'initial_std.'+k) for k in
             ('position_m','velocity_m_s','attitude_rad','gyro_bias_rad_s','accel_bias_m_s2')]
        B=np.zeros((30,24));variance=np.repeat([std[0]**2,std[1]**2]+[s*s for s in std[2:]]*2,3)
        for i in range(2):
            o=i*15;j=6+i*9;R=self.states[i]['R'];l=np.asarray(self.mounts[NAMES[i]].lever_arm)
            B[o:o+3,:3]=np.eye(3);B[o+3:o+6,3:6]=np.eye(3)
            B[o:o+3,j:j+3]=-R@skew(l);B[o+6:o+15,j:j+9]=np.eye(9)
        self.P=B@np.diag(variance)@B.T
        self.t=float(reference.time_host_s);self.latest=[self.t,self.t]
        self.last_seq={};self.boot=None;self.events=[];self.keys=[];self.processed=0
        self.snapshots=[self._save()];self.seen_visual=set();self.serial=0
        self.history_s=float(self.cfg.get('history_s',10.));self.max_events=int(self.cfg.get('max_history_events',4096))
        if not np.isfinite(self.history_s) or self.history_s<=0 or self.max_events<4:raise ValueError('Invalid history capacity')
        self.replayed_events=0;self.initialized=True

    def _save(self):return (self.t,copy.deepcopy(self.states),self.P.copy(),copy.deepcopy(self.held))
    def _restore(self,x):self.t,self.states,self.P,self.held=copy.deepcopy(x)

    def _insert(self,t,priority,kind,value):
        if not self.initialized:raise ValueError('Initialize estimator first')
        if not np.isfinite(t) or t<self.snapshots[0][0]:raise ValueError('Observation outside retained history')
        self.serial+=1;key=(float(t),priority,self.serial);at=bisect.bisect_right(self.keys,key)
        self.keys.insert(at,key);self.events.insert(at,(kind,value))
        if at<self.processed:
            self._restore(self.snapshots[at]);self.snapshots=self.snapshots[:at+1];self.processed=at
        watermark=min(self.latest)
        while self.processed<len(self.keys) and self.keys[self.processed][0]<=watermark:
            t=self.keys[self.processed][0];kind,value=self.events[self.processed];self._advance(t)
            if kind=='imu':
                i,a,w=value;self.held[i]=(a,w)
                if i==1:self._hinge_update()
            elif kind=='vision':self._visual_update(value)
            else:self._zupt()
            self.processed+=1;self.replayed_events+=1;self.snapshots.append(self._save())
        cut=0
        while cut<self.processed and (self.keys[cut][0]<self.t-self.history_s or len(self.keys)-cut>self.max_events):cut+=1
        if cut:
            self.keys=self.keys[cut:];self.events=self.events[cut:];self.snapshots=self.snapshots[cut:];self.processed-=cut
            self.seen_visual={e[1].frame_id for e in self.events if e[0]=='vision'}
        if len(self.events)>self.max_events*2:raise ValueError('Unpaired stream exceeded history capacity')

    def predict(self,aligned_imu):
        s=aligned_imu.sample;i=NAMES.index(s.sensor);t=aligned_imu.time_host_s
        if self.boot is not None and self.boot!=s.boot_id:raise ValueError('IMU reboot requires new reference')
        prev=self.last_seq.get(s.sensor)
        if prev and (not 0<(s.sequence-prev[0])%65536<32768 or t<=prev[1]):raise ValueError('Duplicate/out-of-order IMU')
        if t<=self.snapshots[0][0]:return
        M=np.asarray(self.mounts[s.sensor].rotation)
        a=self.sign*M@np.asarray(s.accel_sensor_m_s2);w=M@np.asarray(s.gyro_sensor_rad_s)
        if not np.isfinite(np.r_[a,w]).all():raise ValueError('Nonfinite IMU')
        self.boot=s.boot_id;self.last_seq[s.sensor]=(s.sequence,t);self.latest[i]=t
        self._insert(t,i,'imu',(i,a,w))

    def correct_visual(self,observation):
        if observation.frame_id in self.seen_visual:return
        self._insert(observation.capture_time_host_s,2,'vision',observation);self.seen_visual.add(observation.frame_id)

    def update_zero_velocity(self,time_host_s,stationary_evidence):
        if not isinstance(stationary_evidence,dict) or stationary_evidence.get('physical_stationary') is not True:
            raise ValueError('Physical stationary evidence required; STOP command is insufficient')
        self._insert(time_host_s,3,'zupt',None)

    def _advance(self,target):
        remaining=target-self.t
        if remaining < -1e-9:raise ValueError('Negative propagation interval')
        while remaining>1e-10:
            dt=min(.02,remaining);Phi=np.eye(30);Q=np.zeros((30,30))
            for i,s in enumerate(self.states):
                acc,gyro=self.held[i];f=acc-s['ba'];w=gyro-s['bg'];R=s['R']@exp_so3(w*dt*.5)
                aw=R@f+self.gravity;s['p']=s['p']+s['v']*dt+.5*aw*dt*dt;s['v']=s['v']+aw*dt;s['R']=s['R']@exp_so3(w*dt)
                F=np.zeros((15,15));F[:3,3:6]=np.eye(3);F[3:6,6:9]=-R@skew(f);F[3:6,12:15]=-R
                F[6:9,6:9]=-skew(w);F[6:9,9:12]=-np.eye(3)
                G=np.zeros((15,12));G[3:6,:3]=R;G[6:9,3:6]=np.eye(3);G[9:12,6:9]=np.eye(3);G[12:15,9:12]=np.eye(3)
                W=G@np.diag(np.repeat(np.square(self.noises[i]),3))@G.T;F2=F@F;F3=F2@F
                def transition(h):return np.eye(15)+F*h+F2*(h*h/2)+F3*(h**3/6)
                q=np.zeros((15,15))
                for node,weight in ((.5-math.sqrt(15)/10,5/18),(.5,4/9),(.5+math.sqrt(15)/10,5/18)):
                    A=transition(node*dt);q+=dt*weight*(A@W@A.T)
                o=i*15;Phi[o:o+15,o:o+15]=transition(dt);Q[o:o+15,o:o+15]=q
            self.P=Phi@self.P@Phi.T+Q;self.P=(self.P+self.P.T)*.5;self.t+=dt;remaining=target-self.t
        self.t=target

    def pivot(self,i):
        s=self.states[i];l=np.asarray(self.mounts[NAMES[i]].lever_arm);H=np.zeros((3,30));o=i*15
        H[:,o:o+3]=np.eye(3);H[:,o+6:o+9]=s['R']@skew(l)
        return s['p']-s['R']@l,H

    def _update(self,residual,H,variance):
        residual=np.asarray(residual);H=np.asarray(H);V=np.diag(np.asarray(variance))
        if not np.isfinite(np.r_[residual,H.ravel(),np.diag(V)]).all():raise ValueError('Nonfinite observation')
        S=H@self.P@H.T+V;K=np.linalg.solve(S,H@self.P).T;dx=K@residual;A=np.eye(30)-K@H
        self.P=A@self.P@A.T+K@V@K.T;reset=np.eye(30)
        for i,s in enumerate(self.states):
            o=i*15;s['p']+=dx[o:o+3];s['v']+=dx[o+3:o+6];s['R']=s['R']@exp_so3(dx[o+6:o+9])
            s['bg']+=dx[o+9:o+12];s['ba']+=dx[o+12:o+15];reset[o+6:o+9,o+6:o+9]=right_jacobian(dx[o+6:o+9])
        self.P=reset@self.P@reset.T;self.P=(self.P+self.P.T)*.5

    def _hinge_update(self):
        pf,Hf=self.pivot(0);pr,Hr=self.pivot(1);self._update(pr-pf,Hf-Hr,[self.sigmas['hinge_std_m']**2]*3)

    def _visual_update(self,obs):
        pf,Hf=self.pivot(0);pr,Hr=self.pivot(1);p=(pf+pr)*.5
        residual=list(np.asarray(obs.pivot_world_m)[:2]-p[:2]);rows=list(((Hf+Hr)*.5)[:2]);variance=[self.sigmas['visual_position_std_m']**2]*2
        for i,yaw in enumerate((obs.front_yaw_rad,obs.rear_yaw_rad)):
            if yaw is None:continue
            R=self.states[i]['R'];x,y=R[:2,0];r=x*x+y*y
            if r<1e-10:raise ValueError('Heading undefined near vertical frame')
            h=np.zeros(30);h[i*15+6:i*15+9]=np.array([-y/r,x/r,0.])@(-R@skew([1,0,0]))
            rows.append(h);residual.append(wrap(yaw-math.atan2(y,x)));variance.append(self.sigmas['visual_heading_std_rad']**2)
        self._update(residual,rows,variance)

    def _zupt(self):
        H=np.zeros((6,30));H[:3,3:6]=np.eye(3);H[3:,18:21]=np.eye(3)
        self._update(-np.r_[self.states[0]['v'],self.states[1]['v']],H,[self.sigmas['zupt_std_m_s']**2]*6)

    def estimate(self):
        if not self.initialized:return None
        p=sum(self.pivot(i)[0] for i in range(2))*.5;velocities=[];yaws=[]
        for i,s in enumerate(self.states):
            l=np.asarray(self.mounts[NAMES[i]].lever_arm)
            velocities.append(s['v']-s['R']@np.cross(self.held[i][1]-s['bg'],l));yaws.append(math.atan2(s['R'][1,0],s['R'][0,0]))
        v=sum(velocities)*.5;valid=bool(np.isfinite(np.r_[p,v,yaws,self.P.ravel()]).all())
        return WorldEstimate(self.t,tuple(p),tuple(v),*yaws,valid)

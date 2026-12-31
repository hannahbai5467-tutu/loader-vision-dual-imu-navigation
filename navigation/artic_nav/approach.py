"""Bounded forward and mixed-gear trials for the initial stone approach."""
from concurrent.futures import CancelledError
import math
from time import monotonic

import numpy as np

from .geometry import advance, within_boundary
from .goal_region import StoneRegion
from .planner import HybridAStar, PlanningError


def _step(q,speed,rate,dt,geom):
    x,y,h,a=q.T
    lf,lr=geom['front_length'],geom['rear_length']
    cap=math.radians(geom['max_articulation_deg'])
    da=np.clip(rate,np.minimum(0.,(-cap-a)/dt),np.maximum(0.,(cap-a)/dt))
    w=(speed*np.sin(a)+lr*da)/(lr+lf*np.cos(a))
    mid=h+.5*w*dt
    c,s=np.cos(mid),np.sin(mid)
    return np.column_stack((x+dt*(speed*c+lf*w*s),y+dt*(speed*s-lf*w*c),h+dt*w,a+dt*da))


def _replay(planner,start,region,accept,margin,moves,limit):
    pose=start
    if not within_boundary(pose,planner.cfg,margin):
        return None
    rows=[[*start,0.,0.]]
    length=0.
    for speed,rate,dt,ticks in moves:
        for _ in range(ticks):
            q=advance(pose,speed,rate,dt,planner.g)
            crossed=region.clips_approach(pose,q)
            if crossed:
                low,high=0.,dt
                q=pose
                for _ in range(40):
                    mid=(low+high)/2
                    candidate=advance(pose,speed,rate,mid,planner.g)
                    if region.clips_approach(pose,candidate):
                        high=mid
                    else:
                        low,q=mid,candidate
            length+=math.dist(pose[:2],q[:2])
            if (length>limit+1.e-9 or not within_boundary(q,planner.cfg,margin)
                    or not region.allows_segment(pose,q)):
                return None
            rows.append([*q,speed,rate])
            if crossed:
                return np.asarray(rows) if length>1.e-9 and accept(q) else None
            pose=q
    return None


def _search_arc(planner,start,region,accept,margin,*,width,step,limit,deadline):
    """Rank batches of short motions, then replay the candidate with exact geometry."""
    guides=[(*region.point(a),region.bearing(region.point(a))) for low,high in region.arcs
            for a in np.linspace(low,high,max(2,math.ceil((high-low)/math.radians(5))+1))]
    n=planner.n
    turn=math.radians(n['max_steer_rate_deg'])
    forward=min(n['nominal_drive_speed'],n['max_speed'])
    reverse=min(.15,forward)
    ticks=5
    sx,sy=region.center
    poses=start[None,:].copy()
    gear=np.zeros(1,dtype=int)
    run=np.zeros(1,dtype=int)
    shifts=np.zeros(1,dtype=int)
    costs=np.zeros(1)
    history=[]
    best=None
    found_at=None
    for level in range(1,math.ceil(limit/step)+1):
        if planner.cancelled and planner.cancelled():
            raise CancelledError()
        if monotonic()>=deadline or (found_at is not None and level>found_at+7):
            break
        alternate=np.flatnonzero(((run>=2)&(shifts<3))|(gear==0))
        choices=np.r_[np.arange(len(poses)),alternate]
        directions=np.repeat(np.r_[np.where(gear==0,-1,gear),np.where(gear==0,1,-gear)[alternate]],3)
        parent=np.repeat(choices,3)
        rates=np.tile([-turn,0.,turn],len(choices))
        changed=(gear[parent]!=0)&(gear[parent]!=directions)
        count=shifts[parent]+changed
        span=np.where(changed,1,run[parent]+1)
        speed=np.where(directions>0,forward,-reverse)
        dt=step/np.abs(speed)/ticks
        current=poses[parent]
        valid=np.ones(len(current),dtype=bool)
        planner.expanded+=len(poses)
        for k in range(1,ticks+1):
            current=_step(current,speed,rates,dt,planner.g)
            x,y,yaw,joint=current.T
            radius=np.hypot(x-sx,y-sy)
            heading=np.abs((np.arctan2(sy-y,sx-x)-yaw+math.pi)%math.tau-math.pi)
            hit=np.flatnonzero(valid&(radius<region.radius)&(directions>0)&(heading<math.radians(6))
                               &((span>=2)|(count==0)))
            if len(hit):
                previous=poses[parent[hit]]
                pre=np.abs((np.arctan2(sy-previous[:,1],sx-previous[:,0])-previous[:,2]+math.pi)%math.tau-math.pi)
                length=(level-1+k/ticks)*step
                scores=(.32*length+costs[parent[hit]]+.10*count[hit]+.35*heading[hit]+1.2*pre
                        +.31*np.abs(joint[hit])+.10*np.abs(previous[:,3])+.025*np.abs(rates[hit]))
                for option in np.argsort(scores)[:8]:
                    score=scores[option]
                    if best is not None and score>=best[0]:
                        break
                    idx=hit[option]
                    moves=[(speed[idx],rates[idx],dt[idx],k)]
                    previous_index=parent[idx]
                    for ids,old_speed,old_rates,old_dt in reversed(history):
                        moves.append((old_speed[previous_index],old_rates[previous_index],old_dt[previous_index],ticks))
                        previous_index=ids[previous_index]
                    path=_replay(planner,start,region,accept,margin,reversed(moves),limit)
                    if path is not None:
                        if found_at is None:
                            found_at=level
                        best=score,path,dict(shifts=int(count[idx]),length_m=round(length,4),
                                             pre_error_deg=round(math.degrees(pre[option]),3))
                        break
            valid &= radius>=region.radius
            for nx,ny,offset in region.planes:
                valid &= nx*x+ny*y>=offset-1.e-9
        ids=np.flatnonzero(valid)
        if not len(ids):
            break
        cost=costs[parent]+.055*changed+.02*np.abs(joint-poses[parent,3])
        remaining=np.full(len(current),np.inf)
        for gx,gy,gh in guides:
            score=np.hypot(x-gx,y-gy)+.24*np.abs((yaw-gh+math.pi)%math.tau-math.pi)
            remaining=np.minimum(remaining,score)
        priority=(remaining+cost+.04*np.abs(joint)+.09*np.maximum(0.,1.-remaining/.32)*np.abs(joint)
                  +.45*np.maximum(0.,(x-sx)*np.cos(yaw)+(y-sy)*np.sin(yaw)))
        resolution=.45*step
        key=np.rint(x/resolution).astype(np.int64)
        for values,bins in ((y/resolution,256),((yaw+math.pi)%math.tau/.14,64),(joint/.145,16),(directions,4)):
            key=key*bins+np.rint(values).astype(np.int64)
        if step<.060:
            key=(key*4+count)*4+np.minimum(span,3)
        order=ids[np.argsort(priority[ids],kind='stable')]
        _,unique=np.unique(key[order],return_index=True)
        take=order[np.sort(unique)[:width]]
        history.append((parent[take],speed[take],rates[take],dt[take]))
        poses,gear,run,shifts,costs=current[take],directions[take],span[take],count[take],cost[take]
    if best is None:
        return None
    planner.approach=best[2]
    return best[1]


def fast_approach(planner,start,goal,margin,region,accept):
    """Try straightforward travel first, then short gear changes across the legal arc."""
    if not isinstance(region, StoneRegion) or accept is None:
        raise ValueError('石堆快速进场需要目标弧和朝向检查')
    deadline=monotonic()+5.
    planner.expanded=0
    trials=[]
    def scalar(nodes,seconds,forward_only,radial):
        trial_deadline=min(deadline,monotonic()+seconds)
        nav=dict(planner.n,planner_max_nodes=nodes)
        search=HybridAStar(dict(planner.cfg,navigation=nav),cancelled=planner.cancelled)
        try:
            return search.plan(start,goal,margin,region=region,accept_endpoint=accept,
                               forward_only=forward_only,prefer_radial=radial,
                               search_deadline=trial_deadline)
        except PlanningError:
            return None
        finally:
            planner.expanded+=search.expanded

    path=scalar(260,.6,True,True)
    trials.append('forward')
    if path is not None:
        planner.approach=dict(method='fast_forward',trials=trials)
        return path
    if math.dist(start[:2],region.center)>region.radius:
        gap=region.distance(start)
        length=min(3.,1.6*gap+.85)
        def at_arc(pose):
            return region.accepts(pose,planning=True) and accept(pose)

        for step,width in ((.065,700),(.040,1000)):
            trials.append(step)
            path=_search_arc(planner,start,region,at_arc,margin,width=width,step=step,
                             limit=length,deadline=min(deadline,monotonic()+1.3))
            if path is not None:
                planner.approach.update(method='fast_arc',trials=trials)
                return path
    trials.append('scalar_either_gear')
    path=scalar(2200,5.,False,False)
    planner.approach=dict(method='fast_fallback' if path is not None else 'fast_budget_exhausted',trials=trials)
    if path is None:
        raise PlanningError(f'石堆进场搜索预算内未找到路线（已搜索 {planner.expanded} 个状态）')
    return path

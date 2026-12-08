"""Known geometry and prediction model. This module never imports the simulator."""
import math
from functools import lru_cache
import numpy as np


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def advance(state, speed, alpha_rate, dt, geom):
    """State is pivot x,y, front yaw, front-minus-rear articulation.

    Front axle longitudinal speed is the prediction input, NOT a measurement.
    No-slip lateral constraints at both axles give the pivot twist below.
    """
    x, y, theta, alpha = state
    lf, lr = geom["front_length"], geom["rear_length"]
    limit = math.radians(geom["max_articulation_deg"])
    # A measured angle outside the nominal range must not snap to the limit.
    # Allow inward recovery and block further outward motion.
    alpha_rate = min(max(alpha_rate, min(0., (-limit-alpha)/dt)), max(0., (limit-alpha)/dt))
    omega = (speed * math.sin(alpha) + lr * alpha_rate) / (lr + lf * math.cos(alpha))
    mid = theta + 0.5 * omega * dt
    vx = speed * math.cos(mid) + lf * omega * math.sin(mid)
    vy = speed * math.sin(mid) - lf * omega * math.cos(mid)
    return np.array([x + dt*vx, y + dt*vy, wrap(theta + omega*dt), alpha + alpha_rate*dt])


@lru_cache(maxsize=32)
def _local_footprint(center,half,body_width,axle,track,radius,wheel_width):
    points = []
    for dx in (-half,half):
        for dy in (-body_width,body_width):points.append([center+dx,dy])
    for side in (-1,1):
        for dx in (-radius,radius):
            for dy in (-wheel_width/2,wheel_width/2):points.append([axle+dx,side*track/2+dy])
    return np.asarray(points)

def footprint(state, geom):
    p=np.asarray(state[:2]);theta,alpha=state[2:4];parts=[]
    for name,angle,axle in (("front",theta,geom['front_length']),("rear",theta-alpha,-geom['rear_length'])):
        local=_local_footprint(geom[name+'_body_center'],geom[name+'_body_half_length'],geom['body_half_width'],axle,geom['track'],geom['wheel_radius'],geom['wheel_width'])
        c,s=math.cos(angle),math.sin(angle)
        parts.append(local @ np.array([[c,s],[-s,c]]) + p)
    return np.concatenate(parts)


def inside(state, geom, margin=0.0):
    return bool(np.max(np.abs(footprint(state, geom))) <= 1.0-margin)


def boundary_excess(state, cfg, margin=0.0):
    """Live pivot-path mode uses the calibrated convex field, without body margin.

    Keep the original footprint policy for callers that do not select this mode.
    """
    nav = cfg['navigation']
    if nav.get('boundary_mode') != 'pivot_path':
        return np.maximum(np.abs(footprint(state, cfg['geometry']))-(1-margin), 0)
    polygon = np.asarray(nav['boundary_polygon_m'], float)
    p = np.asarray(state[:2], float)
    edges = np.roll(polygon, -1, axis=0)-polygon
    area = np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1))
    signed = np.sign(area)*(edges[:,0]*(p[1]-polygon[:,1])-edges[:,1]*(p[0]-polygon[:,0]))/np.linalg.norm(edges,axis=1)
    return np.maximum(-signed, 0)


def within_boundary(state, cfg, margin=0.0):
    return bool(np.all(np.isfinite(state)) and np.all(boundary_excess(state,cfg,margin)<=1e-9))


def body_corners(state, geom, name):
    theta = state[2] if name == "front" else state[2]-state[3]
    rot = rotation(theta)
    center, half = geom[name+"_body_center"], geom[name+"_body_half_length"]
    return np.array([[*(np.asarray(state[:2]) + rot @ [center+dx, dy]), geom["body_z"]+dz]
                     for dx in (-half, half)
                     for dy in (-geom["body_half_width"], geom["body_half_width"])
                     for dz in (-geom["body_half_height"], geom["body_half_height"])])


def project(points, camera):
    points = np.asarray(points)
    f = camera["height"] / (2*np.tan(np.deg2rad(camera["fovy"])/2))
    depth = camera["z"]-points[:, 2]
    return np.column_stack((camera["width"]/2+f*points[:, 0]/depth,
                            camera["height"]/2-f*points[:, 1]/depth))


def ground_from_pixel(pixel, camera, z=0.0):
    f = camera["height"] / (2*np.tan(np.deg2rad(camera["fovy"])/2))
    return np.array([(pixel[0]-camera["width"]/2)*(camera["z"]-z)/f,
                     -(pixel[1]-camera["height"]/2)*(camera["z"]-z)/f])


def predicted_box(state, geom, camera, name):
    uv = project(body_corners(state, geom, name), camera)
    return np.r_[uv.min(axis=0), uv.max(axis=0)]

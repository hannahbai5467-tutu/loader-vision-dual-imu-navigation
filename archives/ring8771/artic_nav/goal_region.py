"""Field-clipped pivot approach arcs and position-only return goals, in metres."""
import math

import numpy as np

from .geometry import wrap

TAU = 2 * math.pi


class HomeRegion:
    radius = .40

    def __init__(self, home):
        self.center = tuple(home[:2])

    def distance(self, state):
        return max(0., math.dist(state[:2], self.center) - self.radius)

    def accepts(self, state, planning=False):
        return self.distance(state) <= 1e-9

    def heuristic(self, state):
        return self.distance(state)

    def target(self, state):
        return np.array(state[:3], copy=True)


class StoneRegion:
    radius = .65
    endpoint_tolerance = .025
    tolerance = .15
    stopped_min = .58
    stopped_max = .68
    heading_limit = math.radians(20)

    def __init__(self, center, polygon, geometry):
        self.center = tuple(map(float, center))
        self.geometry = geometry
        self.polygon = np.asarray(polygon, float)
        edges = np.roll(self.polygon, -1, axis=0) - self.polygon
        winding = np.sign(sum(p[0]*dy - p[1]*dx for p,(dx,dy) in zip(self.polygon, edges)))
        self.planes = []
        cuts = {0., TAU}
        for (x,y),(dx,dy) in zip(self.polygon, edges):
            norm = math.hypot(dx, dy)
            if norm == 0 or not winding:
                raise ValueError('场地边界无效')
            nx, ny = -winding*dy/norm, winding*dx/norm
            offset = nx*x + ny*y
            self.planes.append((nx, ny, offset))
            v = (offset - nx*self.center[0] - ny*self.center[1]) / self.radius
            if abs(v) <= 1:
                angle, spread = math.atan2(ny, nx), math.acos(v)
                cuts.update(((angle-spread) % TAU, (angle+spread) % TAU))
        cuts = sorted(cuts)
        self.arcs = [(a,b) for a,b in zip(cuts,cuts[1:]) if self.inside(self.point((a+b)/2))]
        for a in cuts:
            if self.inside(self.point(a)) and not any(lo <= a <= hi for lo,hi in self.arcs):
                self.arcs.append((a,a))
        if not self.arcs:
            raise ValueError('距离石堆中心65厘米的圆全部位于场外')

    def inside(self, xy):
        x,y = xy[:2]
        return all(nx*x + ny*y >= offset-1e-9 for nx,ny,offset in self.planes)

    def point(self, angle):
        return (self.center[0]+self.radius*math.cos(angle), self.center[1]+self.radius*math.sin(angle))

    def nearest(self, state):
        x,y = state[:2]
        angle = math.atan2(y-self.center[1], x-self.center[0]) % TAU
        if any(lo <= angle <= hi for lo,hi in self.arcs):
            return self.point(angle)
        return min((self.point(a) for arc in self.arcs for a in arc), key=lambda p: math.dist(p,(x,y)))

    def distance(self, state):
        return math.dist(state[:2], self.nearest(state))

    def bearing(self, state):
        return math.atan2(self.center[1]-state[1], self.center[0]-state[0])

    def accepts_position(self, state, planning=False):
        # A planner endpoint lies near the arc; while tracking, any point
        # in the outer 15 cm band may finish the approach.
        limit = self.endpoint_tolerance if planning else self.tolerance
        return (self.inside(state)
                and math.dist(state[:2], self.center) >= self.radius-1e-9
                and self.distance(state) <= limit+1e-9)

    def accepts(self, state, planning=False):
        return (self.accepts_position(state, planning)
                and abs(wrap(self.bearing(state)-state[2])) <= self.heading_limit+1e-9)

    def accepts_stopped_position(self, state):
        distance = math.dist(state[:2], self.center)
        return self.inside(state) and self.stopped_min-1e-9 <= distance <= self.stopped_max+1e-9

    def allows_stopped_turn(self, start, end):
        return (self.accepts_stopped_position(start) and self.accepts_stopped_position(end)
                and self.allows_segment(start, end, inner_radius=self.stopped_min))

    def allows_segment(self, start, end, *, inner_radius=None):
        # Permit outward recovery from an inner starting pose. Once outside,
        # even the chord between two sampled pivot positions must stay outside.
        x,y = start[0]-self.center[0], start[1]-self.center[1]
        dx,dy = end[0]-start[0], end[1]-start[1]
        length2 = dx*dx+dy*dy
        if length2 == 0:
            return True
        along = x*dx+y*dy
        radius = self.radius if inner_radius is None else inner_radius
        if math.hypot(x,y) < radius-1e-9:
            return along >= -1e-12
        t = max(0., min(1., -along/length2))
        return math.hypot(x+t*dx, y+t*dy) >= radius-1e-9

    def heuristic(self, state):
        return self.distance(state) + .2*abs(wrap(self.bearing(state)-state[2]))

    def target(self, state):
        xy = self.nearest(state)
        return np.array([*xy, self.bearing(xy)])

    def radial_intersection(self, start):
        dx, dy = start[0]-self.center[0], start[1]-self.center[1]
        if math.hypot(dx, dy) < 1e-9:
            raise ValueError('铰接轴与石堆中心重合，无法确定近侧交点')
        return self.point(math.atan2(dy, dx))

    def selected_target(self, start, endpoint):
        nearest = self.nearest(start)
        xy = nearest if math.dist(endpoint[:2], nearest) <= self.endpoint_tolerance+1e-9 else self.nearest(endpoint)
        return np.array([*xy, self.bearing(xy)])

    def snapshot(self):
        return dict(center=self.center, radius=self.radius, tolerance=self.tolerance, arcs=self.arcs)

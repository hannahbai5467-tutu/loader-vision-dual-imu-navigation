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


class P3Region:
    """In-field pivot in the +X, -Y quadrant, with the front facing toward -X."""
    def __init__(self, polygon):
        self.polygon = np.asarray(polygon, dtype=float)
        # Clip the calibrated convex field first so narrow intersections are
        # reachable without rejection sampling.
        vertices = self.polygon
        for axis, sign in ((0, 1), (1, -1)):
            clipped = []
            for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
                da, db = sign*a[axis], sign*b[axis]
                if (da > 0) != (db > 0):
                    intersection = a + (da/(da-db))*(b-a)
                    intersection[axis] = 0.
                    clipped.append(intersection)
                if db > 0:
                    clipped.append(b)
            vertices = np.asarray(clipped)
        if len(vertices) < 3 or not (np.any(vertices[:,0] > 0) and np.any(vertices[:,1] < 0)):
            raise ValueError('场地内没有 X > 0 且 Y < 0 的 P3 区域')
        self.guide_polygon = vertices
        self.stop_requested = None
        self.choose_guide()

    def choose_guide(self):
        rng = np.random.default_rng()
        point = rng.dirichlet(np.ones(len(self.guide_polygon))) @ self.guide_polygon
        self.guide = np.array([*point, math.pi])
        return self.guide

    def accepts(self, state, planning=False):
        # The engine and planner both check the calibrated field separately.
        yaw = math.remainder(float(state[2]), TAU)
        return state[0] > 0 and state[1] < 0 and abs(yaw) > math.radians(130)

    def heuristic(self, state):
        yaw_error = max(0., math.radians(130) - abs(math.remainder(state[2], TAU)))
        return math.hypot(max(0., -state[0]), max(0., state[1])) + .2*yaw_error + .15*math.dist(state[:2], self.guide[:2])

    def target(self, state):
        return np.array(state[:3], copy=True)


class StoneRegion:
    automatic_approach = True
    stopped_min = .45
    stopped_max = .53
    radius = stopped_max
    outward_only_radius = stopped_min
    endpoint_tolerance = .025
    goal_arrival_m = .06
    inner_heading_split_m = .50
    heading_split_m = .55
    inner_heading_deg = 30.
    near_heading_deg = 25.
    far_heading_deg = 20.
    # Inclusive lower bounds. The last limit also covers the goal trigger
    # when the vehicle is still outside the planning circle.
    heading_bands = ((stopped_min, inner_heading_deg),
                     (inner_heading_split_m, near_heading_deg),
                     (heading_split_m, far_heading_deg))
    distance_epsilon_m = 1e-12
    angle_epsilon_deg = 1e-9
    tolerance = stopped_max - radius
    heading_limit = math.radians(far_heading_deg)

    @classmethod
    def scoop_heading_limit_deg(cls, distance_m):
        """Apply the stricter cap at each boundary, allowing only roundoff."""
        if not math.isfinite(distance_m):
            return None
        return next((limit for low,limit in reversed(cls.heading_bands)
                     if distance_m >= low-cls.distance_epsilon_m),None)

    @classmethod
    def heading_rules(cls):
        return [dict(min_distance_m=low, limit_deg=limit) for low,limit in cls.heading_bands]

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
            raise ValueError(f'距离石堆中心{self.radius*100:g}厘米的圆全部位于场外')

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

    def heading_error(self, state):
        return wrap(self.bearing(state) - state[2])

    def approach_heading_tolerance(self, state):
        distance = math.dist(state[:2], self.center)
        limit = self.scoop_heading_limit_deg(distance)
        if limit is not None:
            return math.radians(limit)
        # These short-range tolerances govern outward recovery only.
        if self.automatic_approach and .35-1e-9 <= distance <= .45+1e-9:
            return math.radians(30.)
        return math.radians(35. if distance <= .45+1e-9 else 23.)

    def accepts_position(self, state, planning=False):
        if not planning:
            return self.accepts_stopped_position(state)
        return (self.accepts_stopped_position(state)
                and math.dist(state[:2], self.center) >= self.radius-1e-9
                and self.distance(state) <= self.endpoint_tolerance+1e-9)

    def clips_approach(self, start, end):
        return math.dist(start[:2], self.center) >= self.radius and math.dist(end[:2], self.center) < self.radius

    def accepts(self, state, planning=False):
        tolerance = self.heading_limit if planning else self.approach_heading_tolerance(state)
        return (self.accepts_position(state, planning)
                and abs(self.heading_error(state)) <= tolerance+math.radians(self.angle_epsilon_deg))

    def accepts_stopped_position(self, state):
        distance = math.dist(state[:2], self.center)
        return (self.inside(state) and self.stopped_min-self.distance_epsilon_m <= distance
                <= self.stopped_max+self.distance_epsilon_m)

    def allows_stopped_turn(self, start, end):
        return (self.accepts_stopped_position(start) and self.accepts_stopped_position(end)
                and self.allows_segment(start, end, inner_radius=self.stopped_min))

    def requires_outward_recovery(self, state):
        return math.dist(state[:2], self.center) < self.outward_only_radius - 1e-9

    def allows_segment(self, start, end, *, inner_radius=None):
        # Permit outward recovery from an inner starting pose. Once outside,
        # even the chord between two sampled pivot positions must stay outside.
        x,y = start[0]-self.center[0], start[1]-self.center[1]
        dx,dy = end[0]-start[0], end[1]-start[1]
        length2 = dx*dx+dy*dy
        if length2 == 0:
            return True
        along = x*dx+y*dy
        radius = self.outward_only_radius if inner_radius is None else inner_radius
        if math.hypot(x,y) < radius-1e-9:
            return along >= -1e-12
        t = max(0., min(1., -along/length2))
        return math.hypot(x+t*dx, y+t*dy) >= radius-1e-9

    def heuristic(self, state):
        return self.distance(state) + .2*abs(self.heading_error(state))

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
        return dict(center=self.center, radius=self.radius, tolerance=self.tolerance, arcs=self.arcs,
                    stopped_min=self.stopped_min, stopped_max=self.stopped_max,
                    heading_bands=self.heading_rules(),goal_tolerance_m=self.goal_arrival_m)

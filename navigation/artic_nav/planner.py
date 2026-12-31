"""Four-state Hybrid A*: pivot x/y, front yaw and articulation."""
import heapq
import itertools
import math
from time import monotonic
from concurrent.futures import CancelledError
import numpy as np
from .geometry import advance, inside, wrap, within_boundary
from .goal_region import HomeRegion, P3Region


class PlanningError(RuntimeError):
    pass


class HybridAStar:
    def __init__(self, cfg, *, cancelled=None):
        self.cfg = cfg
        self.cancelled = cancelled
        self.g, self.n = cfg["geometry"], cfg["navigation"]
        self.expanded = 0

    def key(self, s):
        return (round(s[0]/self.n["planner_resolution"]), round(s[1]/self.n["planner_resolution"]),
                round(wrap(s[2])/np.deg2rad(self.n["planner_heading_deg"])),
                round(s[3]/np.deg2rad(self.n["planner_alpha_deg"])))

    def plan(self, start, goal, margin=None, accept_endpoint=None, region=None, *,
             prefer_radial=False, forward_only=False, reverse_first=False, reverse_toward=None,
             scoop_correction=False, fast_stone_approach=False, search_deadline=None):
        margin = self.n["footprint_margin"] if margin is None else margin
        self.approach = None
        if fast_stone_approach:
            from .approach import fast_approach
            if scoop_correction:
                raise ValueError('进场试搜仅适用于进场任务')
            return fast_approach(self,start,goal,margin,region,accept_endpoint)
        goal = np.asarray(goal)
        parking = isinstance(region, HomeRegion)
        p3 = isinstance(region, P3Region)
        if prefer_radial:
            radial = region.radial_intersection(start)
            goal = region.target(start)
        def allowed(s):
            return within_boundary(s, self.cfg, margin)
        if self.n.get('boundary_mode') == 'pivot_path':
            # The field is fixed throughout this search. Precompute the same
            # oriented, normalized edge tests as geometry.boundary_excess.
            polygon = np.asarray(self.n['boundary_polygon_m'], float)
            edges = np.roll(polygon,-1,axis=0) - polygon
            orientation = np.sign(np.sum(polygon[:,0]*edges[:,1] - polygon[:,1]*edges[:,0]))
            lengths = np.linalg.norm(edges, axis=1)
            if not orientation or not np.all(np.isfinite(lengths) & (lengths > 0)):
                raise PlanningError('场地边界无效')
            normals = orientation * np.column_stack((-edges[:,1], edges[:,0])) / lengths[:,None]
            planes = [(float(nx),float(ny),float(nx*x+ny*y))
                      for (nx,ny),(x,y) in zip(normals,polygon)]
            def allowed(s):
                x,y,heading,angle = s
                return (math.isfinite(x) and math.isfinite(y) and math.isfinite(heading) and math.isfinite(angle)
                        and all(nx*x+ny*y >= offset-1e-9 for nx,ny,offset in planes))
        if not within_boundary(start, self.cfg, margin):
            raise PlanningError("起点铰接轴位于场地外" if self.n.get('boundary_mode')=='pivot_path' else "起点完整车身距离边界过近")
        if region is None and not any(within_boundary([*goal, a], self.cfg, margin) for a in np.linspace(-.69, .69, 15)):
            raise PlanningError("目标轨迹点位于场地外" if self.n.get('boundary_mode')=='pivot_path' else "目标位置和朝向无法容纳完整车身")
        def heuristic(s):
            if prefer_radial:
                return math.dist(s[:2], goal[:2]) + .2*abs(region.heading_error(s))
            if region is not None:
                return region.heuristic(s)
            distance = np.linalg.norm(s[:2]-goal[:2])
            cost = distance + .16*abs(wrap(s[2]-goal[2]))
            if accept_endpoint is not None and distance < .25:
                cost += .08*abs(s[3])
            return cost
        allows_segment = getattr(region, 'allows_segment', None)
        clips_approach = None if scoop_correction else getattr(region, 'clips_approach', None)
        def scoop_goal(s):
            return region.accepts_stopped_position(s) and accept_endpoint(s)
        def search_key(s):
            key = self.key(s)
            if scoop_correction:
                return (*key, scoop_goal(s))
            # A valid endpoint can share a grid cell with a pose outside the region.
            if (allows_segment is not None or parking or p3) and region.accepts(s, planning=True):
                if prefer_radial and math.dist(s[:2], goal[:2]) <= region.endpoint_tolerance+1e-9:
                    return (*key, 'intersection')
                return (*key, 'goal')
            if accept_endpoint is not None:
                # A centred joint and a slightly bent joint share a 10-degree bin,
                # but only the centred joint can continue straight on the final approach.
                return (*key, abs(s[3]) < 1e-9)
            return key
        counter = itertools.count()
        heap = []
        initial = (0., 0.) if region is not None else 0.
        nodes = [(np.array(start), -1, None, initial, 1)]
        best = {search_key(start): initial}
        heapq.heappush(heap, (1.8*heuristic(np.array(start)), next(counter), 0))
        speed = min(.12, self.n["max_speed"])
        rate = np.deg2rad(self.n["max_steer_rate_deg"])
        directions = (1,) if forward_only else (1, -1)
        if parking and not forward_only:
            directions = (-1, 1)
        self.expanded = 0
        found = None
        best_endpoint = None
        search_limit = self.n["planner_max_nodes"]
        while heap and self.expanded < search_limit:
            if self.cancelled is not None and self.cancelled():
                raise CancelledError()
            if search_deadline is not None and monotonic()>=search_deadline:
                break
            _, _, idx = heapq.heappop(heap)
            state, parent, segment, cost, old_direction = nodes[idx]
            if cost > best[search_key(state)]:
                continue
            self.expanded += 1
            if scoop_correction and scoop_goal(state):
                found = idx
                break
            articulation_goal=self.n.get('goal_articulation_deg')
            articulation_ok=(articulation_goal is None or abs(state[3]-np.deg2rad(articulation_goal))<=np.deg2rad(self.n.get('goal_articulation_tolerance_deg',1.)))
            region_endpoint = (region is not None and region.accepts(state, planning=True)
                               and (accept_endpoint is None or accept_endpoint(state)))
            if (parking or p3) and region_endpoint:
                found = idx
                break
            if prefer_radial and region_endpoint:
                if math.dist(state[:2], goal[:2]) <= region.endpoint_tolerance+1e-9:
                    found = idx
                    break
                rank = (math.dist(region.nearest(state), radial), cost)
                if best_endpoint is None or rank < best_endpoint:
                    best_endpoint, found = rank, idx
                # Keep searching through other feasible endpoints towards the intersection.
            elif region_endpoint:
                if found is None:
                    # Compare feasible endpoints within the bounded search budget.
                    search_limit = min(search_limit, self.expanded + 220)
                if found is None or cost < nodes[found][3]:
                    found = idx
                if cost[0] == 0:
                    search_limit = min(search_limit, self.expanded + 30)
                continue
            if region is None and (np.linalg.norm(state[:2]-goal[:2]) < .035 and abs(wrap(state[2]-goal[2])) < np.deg2rad(5)
                    and articulation_ok and (accept_endpoint is None or accept_endpoint(state))):
                found = idx
                break
            # Shorter primitives in the final neighbourhood make exact stops feasible.
            duration = .6 if np.linalg.norm(state[:2]-goal[:2]) > .18 else .3
            dt = .1
            if clips_approach is not None or scoop_correction:
                # A straight primitive must be able to leave its current grid cell.
                duration = max(duration, math.ceil(self.n["planner_resolution"] / (speed * dt)) * dt)
            steering_rates = (-rate, 0., rate)
            if (accept_endpoint is not None or region is not None) and 1e-9 < abs(state[3]) < rate*duration:
                steering_rates = (*steering_rates, -state[3]/duration)
            for direction in (-1,) if reverse_first and parent == -1 else directions:
                for steer in steering_rates:
                    s = state.copy()
                    seg = []
                    valid = True
                    for _ in range(round(duration/dt)):
                        prev = s
                        s = advance(prev, direction*speed, steer, dt, self.g)
                        on_arc = clips_approach is not None and clips_approach(prev, s)
                        if on_arc:
                            # A full integration step can skip across the target circle.
                            # Find its first crossing while preserving the vehicle kinematics.
                            low, high = 0., dt
                            s = prev
                            for _ in range(30):
                                mid = (low + high) / 2
                                candidate = advance(prev, direction*speed, steer, mid, self.g)
                                if clips_approach(prev, candidate):
                                    high = mid
                                else:
                                    low, s = mid, candidate
                        if not allowed(s) or (allows_segment is not None and not allows_segment(prev, s)):
                            valid = False
                            break
                        seg.append([*s, direction*speed, steer])
                        if on_arc or (scoop_correction and scoop_goal(s)):
                            break
                    if not valid:
                        continue
                    if parent == -1 and reverse_toward is not None and np.dot(s[:2] - state[:2], reverse_toward) <= 0.:
                        continue
                    key = search_key(s)
                    if region is not None:
                        # Each primitive has monotonic articulation, including saturation.
                        previous_length, previous_turn = cost if parking else cost[::-1]
                        turn = round(previous_turn + abs(s[3]-state[3]), 9)
                        length = previous_length + sum(math.dist(a[:2], b[:2])
                                                       for a, b in zip([state, *seg[:-1]], seg))
                        if parking:
                            new_cost = (length, turn)
                            priority = length + heuristic(s)
                        else:
                            new_cost = (turn, length)
                            priority = length + .3*turn + 2.5*heuristic(s)
                    else:
                        new_cost = cost+duration*speed*(1 if direction > 0 else 1.15)+.012*abs(steer)*duration
                        if old_direction != direction:
                            new_cost += .08
                        priority = new_cost+1.8*heuristic(s)
                    if key in best and new_cost >= best[key]:
                        continue
                    best[key] = new_cost
                    nodes.append((s, idx, seg, new_cost, direction))
                    heapq.heappush(heap, (priority, next(counter), len(nodes)-1))
        if found is None:
            raise PlanningError(f"未找到可行路径（已搜索 {self.expanded} 个状态）")
        segments = []
        while nodes[found][1] != -1:
            segments.append(nodes[found][2])
            found = nodes[found][1]
        rows = [[*start, 0., 0.]]
        for seg in reversed(segments):
            rows.extend(seg)
        if len(rows) == 1:
            # Start already satisfies the endpoint. Consumers expect at least
            # two path rows; duplicate the start rather than returning a
            # single-point path that the process wrapper rejects as invalid.
            rows.append(list(rows[0]))
        return np.asarray(rows)


def curve_reference(start, cfg):
    """A reproducible smooth S curve, generated from the public prediction model."""
    state = np.array(start, float)
    rows = [[*state, 0., 0.]]
    dt, speed, duration = .1, .085, 12.
    for i in range(round(duration/dt)):
        rate = .17*np.cos(2*np.pi*i*dt/duration)
        state = advance(state, speed, rate, dt, cfg["geometry"])
        if not inside(state, cfg["geometry"], .05):
            raise PlanningError("此起点的演示曲线会越界；请重置到默认起点")
        rows.append([*state, speed, rate])
    return np.asarray(rows)

"""Decide whether a measured pivot and front-frame heading permit scooping."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from artic_nav.goal_region import StoneRegion

ALIGNED_DEG = 5.0


@lru_cache(maxsize=1)
def load_model():
    model = json.loads(Path(__file__).with_name("scoop_model.json").read_text(encoding="utf-8"))
    for key in ("mean", "scale", "centers", "weights"):
        model[key] = np.asarray(model[key], dtype=float)
    if "conflict_rule" in model:
        rule = model["conflict_rule"]
        rule["failure_poses"] = np.asarray(rule["failure_poses"], dtype=float).reshape(-1, 3)
    return model


def near_failure(features, failure_poses, tolerances):
    return np.all(np.abs(failure_poses - features) <= np.asarray(tolerances) + 1e-10, axis=1).any()


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def evaluate(state, stone, *, goal_xy=None, inside_field=None, boundary_ok=None,
             repeated_pose=False, use_model=True):
    """Return the decision and its audit fields. A null check was not applicable.

    Proximity to the goal is one trigger for evaluation. The outer ring is a planning
    reference for automatic jobs. Neither can override a failed heading check.
    """
    x, y, front, articulation = map(_finite, state[:4])
    sx, sy = map(_finite, stone[:2])
    goal = None if goal_xy is None else list(map(_finite, goal_xy[:2]))
    valid = None not in (x, y, front, articulation, sx, sy)
    distance = goal_distance = bearing = forward = right = error = limit = None
    aligned = heading_ok = in_ring = None
    angle = None if articulation is None else math.degrees(articulation)
    if valid:
        dx, dy = sx-x, sy-y
        distance = math.hypot(dx, dy)
        c, s = math.cos(front), math.sin(front)
        forward, right = dx*c + dy*s, dx*s - dy*c
        limit = StoneRegion.scoop_heading_limit_deg(distance)
        in_ring = limit is not None and distance <= StoneRegion.stopped_max+StoneRegion.distance_epsilon_m
        if distance > 0:
            bearing = math.degrees(math.atan2(dy, dx))
            error = math.degrees(math.atan2(-right, forward))  # shortest signed rotation, left positive
            aligned = forward > 0 and abs(error) <= ALIGNED_DEG + 1e-10
            if limit is not None:
                heading_ok = abs(error) <= limit + StoneRegion.angle_epsilon_deg
        if goal is not None and None not in goal:
            goal_distance = math.dist((x, y), goal)

    model_id = threshold = score = score_ok = fit_ok = clear = tolerances = None
    route = None
    if use_model and valid and limit is not None:
        # Retain the score on over-angle samples to explain exactly why the
        # previous classifier would have passed them. It cannot grant permission.
        model = load_model()
        model_id = model["id"]
        threshold = model.get("minimum_score_exclusive")
        features = [forward, right, angle]
        route = "heading_within_5_deg" if aligned else "rbf_svm"
        if not aligned:
            pose = (np.asarray(features) - model["mean"]) / model["scale"]
            diff = model["centers"] - pose
            kernels = np.exp(-model["gamma"] * np.einsum("ij,ij->i", diff, diff))
            score = _finite(kernels @ model["weights"] + model["intercept"])
            score_ok = score is not None and (score >= 0. if threshold is None else score > threshold)
        fit_ok = bool(aligned or score_ok)
        rule = model.get("conflict_rule")
        if rule:
            tolerances = list(map(float, rule["tolerances"]))
            clear = not near_failure(features, rule["failure_poses"], tolerances)

    checks = dict(
        valid_pose=valid,
        inside_field=None if inside_field is None else bool(inside_field),
        within_boundary=None if boundary_ok is None else bool(boundary_ok),
        minimum_distance=None if not valid else limit is not None,
        in_stop_ring=in_ring,
        goal_within_tolerance=None if goal_distance is None else
            goal_distance <= StoneRegion.goal_arrival_m+StoneRegion.distance_epsilon_m,
        heading_within_limit=heading_ok,
        stone_ahead=None if forward is None else forward > 0,
        heading_within_5_deg=aligned, model_score_passed=score_ok,
        aligned_or_model=fit_ok, clear_of_known_failure=clear,
        new_pose=not bool(repeated_pose))
    # Only required checks can veto the decision. The individual classifier
    # branches and trigger distances above are also logged for diagnosis.
    gates = [
        ('valid_pose', 'invalid_pose', '位姿无效'),
        ('inside_field', 'outside_field', '铰接轴在场地外'),
        ('within_boundary', 'outside_boundary', '超出导航边界'),
        ('minimum_distance', 'too_close', f'距石堆不足 {StoneRegion.stopped_min*100:g} cm'),
        ('heading_within_limit', 'heading_limit_exceeded', '车头偏角超过分段上限'),
        ('new_pose', 'repeated_rejection', '与已拒绝的位姿相同'),
    ]
    if use_model:
        gates.extend([('clear_of_known_failure', 'near_measured_failure', '接近已知失败点'),
                      ('aligned_or_model', 'rbf_svm', '未对准且模型分数未达标')])
    else:
        gates.append(('in_stop_ring', 'outside_ring', '手动石堆任务未进入停车带'))
    failed = [(key, code, reason) for key, code, reason in gates if checks[key] is False]
    accepted = not failed
    return dict(
        accepted=accepted, verdict='可铲' if accepted else '不可铲',
        basis=failed[0][1] if failed else (route or 'manual_alignment'),
        failed_checks=[key for key, _, _ in failed],
        reasons=[reason for _, _, reason in failed], checks=checks,
        required_checks=[key for key, _, _ in gates if checks[key] is not None],
        pivot_world_m=[x, y], stone_world_m=[sx, sy], distance_m=distance,
        min_distance_m=StoneRegion.stopped_min, stop_ring_outer_m=StoneRegion.stopped_max,
        goal_xy_m=goal, goal_distance_m=goal_distance, goal_tolerance_m=StoneRegion.goal_arrival_m,
        heading_frame='front', front_heading_deg=None if front is None else math.degrees(front),
        stone_bearing_deg=bearing, heading_error_deg=error, abs_heading_error_deg=None if error is None else abs(error),
        heading_limit_deg=limit, heading_split_m=StoneRegion.heading_split_m,
        heading_bands=StoneRegion.heading_rules(),
        articulation_deg=angle, stone_forward_m=forward, stone_right_m=right,
        alignment_limit_deg=ALIGNED_DEG, model_id=model_id, model_route=route, model_score=score,
        model_threshold=threshold if threshold is not None else (0. if model_id else None),
        model_operator=None if model_id is None else ('>' if threshold is not None else '>='),
        failure_tolerances_forward_right_m_articulation_deg=tolerances)

"""Classify a measured, stopped pose; independent of path generation and tracking."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np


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


def evaluate(state, stone):
    x, y, front, articulation = map(float, state[:4])
    dx, dy = float(stone[0]) - x, float(stone[1]) - y
    c, s = math.cos(front), math.sin(front)
    forward, right = dx*c + dy*s, dx*s - dy*c
    angle = math.degrees(articulation)
    error = math.degrees(math.atan2(-right, forward))
    model = load_model()
    threshold = model.get("minimum_score_exclusive")
    aligned = threshold is None and forward > 0 and abs(error) <= 5.0 + 1e-10
    score = None
    if not aligned:
        pose = (np.array([forward, right, angle]) - model["mean"]) / model["scale"]
        diff = model["centers"] - pose
        kernels = np.exp(-model["gamma"] * np.einsum("ij,ij->i", diff, diff))
        score = float(kernels @ model["weights"] + model["intercept"])
    accepted = (aligned or score >= 0.) if threshold is None else score > threshold
    basis = "heading_within_5_deg" if aligned else "rbf_svm"
    rule = model.get("conflict_rule")
    if accepted and rule and near_failure([forward, right, angle], rule["failure_poses"], rule["tolerances"]):
        accepted = False
        basis = "near_measured_failure"
    return dict(accepted=accepted, basis=basis,
                model_id=model["id"], model_score=score, heading_error_deg=error,
                pivot_world_m=[x, y], stone_world_m=list(map(float, stone)),
                front_heading_deg=math.degrees(front), articulation_deg=angle,
                stone_forward_m=forward, stone_right_m=right)

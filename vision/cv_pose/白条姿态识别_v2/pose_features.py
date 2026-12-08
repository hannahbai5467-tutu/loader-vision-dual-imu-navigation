"""Image-plane features for this loader's existing 16-point layout.

Point IDs in the documentation/configuration are ONE based. These are image
features, not calibrated mechanical angles, heights, or front axle positions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations

import cv2  # Import before torch in the user's Anaconda environment.
import numpy as np

FEATURE_VERSION = "loader16-image-features-v1"
CLASS_NAMES = ("low_load", "low_unload", "high_load", "high_unload")
CLASS_NAMES_CN = ("低位装载", "低位卸载", "高位装载", "高位卸载")
PAIRS = np.arange(16).reshape(8, 2)


@dataclass(frozen=True)
class FeatureConfig:
    keypoint_conf: float = 0.25
    white_s_max: int = 80
    white_v_min: int = 155
    strict_s_max: int = 65
    strict_v_min: int = 185
    arm_half_width_scale: float = 0.22
    bucket_pad_scale: float = 0.025
    shape_filter: dict | None = None

    def to_dict(self):
        return asdict(self)


class FeatureError(ValueError):
    """Insufficient geometry; callers may retain the original YOLO class."""


def _unit(v):
    length = float(np.linalg.norm(v))
    return v / length if length > 1e-6 else None


def _distance(a, b, scale):
    return float(np.linalg.norm(a - b) / scale)


def _polygon_mask(shape, polygon):
    mask = np.zeros(shape[:2], np.uint8)
    if polygon is not None and len(polygon) >= 3:
        cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 255)
    return mask


def _tape_features(image, polygon, origin, forward, side, scale, prefix, config):
    """Measure white CANDIDATES within a pose-guided ROI, on original pixels.

    A binary white mask is not a verified tape segmentation. Both the broad
    and strict thresholds are retained to expose sensitivity to illumination.
    """
    keys = ["roi_available", "roi_area_scale2", "white_fraction", "strict_fraction",
            "relative_fraction", "white_area_scale2", "strict_area_scale2",
            "largest_area_scale2", "major_scale", "minor_scale", "aspect",
            "component_count", "axis_cos2", "axis_sin2", "center_forward",
            "center_side", "mean_s", "mean_v", "white_contrast",
            "near_fraction", "middle_fraction", "far_fraction"]
    empty = {prefix + key: np.nan for key in keys}
    empty[prefix + "roi_available"] = 0.0
    height, width = image.shape[:2]
    if polygon is None or cv2.contourArea(polygon.astype(np.float32)) < 8:
        return empty, None
    x, y, w, h = cv2.boundingRect(polygon.astype(np.float32))
    x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return empty, None
    local_poly = polygon - np.array([x1, y1])
    crop = image[y1:y2, x1:x2]
    roi = _polygon_mask(crop.shape, local_poly) > 0
    count = int(roi.sum())
    if count < 8:
        return empty, None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    white = roi & (sat <= config.white_s_max) & (val >= config.white_v_min)
    strict = roi & (sat <= config.strict_s_max) & (val >= config.strict_v_min)
    relative_threshold = max(120.0, float(np.percentile(val[roi], 55)) + 12.0)
    relative = roi & (sat <= config.white_s_max + 10) & (val >= relative_threshold)
    unfiltered_white = None
    # Current manual annotations cover the arm marker. Do not transfer its
    # shape assumptions to the bucket lip, which has no corresponding labels.
    if config.shape_filter is not None and prefix == "tape_arm_":
        from tape_shape_filter import filter_components
        unfiltered_white = white.copy()
        white, _ = filter_components(white, scale, config.shape_filter)
        strict &= white
        relative, _ = filter_components(relative, scale, config.shape_filter)
    # Do not erode: a distant tape strip can be only one or two pixels thick.
    num, labels, stats, centers = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    ids = [i for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= 2]
    f = {key: np.nan for key in keys}
    f.update(roi_available=1.0, roi_area_scale2=count / scale**2,
             white_fraction=float(white.sum() / count), strict_fraction=float(strict.sum() / count),
             relative_fraction=float(relative.sum() / count), white_area_scale2=float(white.sum() / scale**2),
             strict_area_scale2=float(strict.sum() / scale**2), component_count=float(len(ids)),
             largest_area_scale2=0.0, major_scale=0.0, minor_scale=0.0, aspect=0.0,
             mean_s=float(sat[roi].mean() / 255), mean_v=float(val[roi].mean() / 255))
    if ids:
        best = max(ids, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        yy, xx = np.nonzero(labels == best)
        pts = np.column_stack([xx, yy]).astype(np.float32)
        rectangle = cv2.minAreaRect(pts)
        major, minor = sorted(rectangle[1], reverse=True)
        f.update(largest_area_scale2=float(len(pts) / scale**2), major_scale=float(major / scale),
                 minor_scale=float(minor / scale), aspect=float(major / max(minor, 1.0)))
        if len(pts) >= 3:
            cov = np.cov(pts.T)
            _, vectors = np.linalg.eigh(cov)
            axis = vectors[:, -1]
            along, across = float(axis @ forward), float(axis @ side)
            f.update(axis_cos2=along**2 - across**2, axis_sin2=2 * along * across)
        center = centers[best] + np.array([x1, y1]) - origin
        f.update(center_forward=float(center @ forward / scale), center_side=float(center @ side / scale))
    if white.any() and (roi & ~white).any():
        f["white_contrast"] = float((val[white].mean() - val[roi & ~white].mean()) / 255)
    yy, xx = np.indices(roi.shape)
    projection = ((xx + x1 - origin[0]) * forward[0] + (yy + y1 - origin[1]) * forward[1]) / scale
    low, high = np.min(projection[roi]), np.max(projection[roi])
    for i, name in enumerate(["near", "middle", "far"]):
        part = roi & (projection >= low + (high - low) * i / 3)
        part &= projection <= low + (high - low) * (i + 1) / 3 + 1e-6
        f[name + "_fraction"] = float(white[part].mean()) if part.any() else np.nan
    debug = {"polygon": polygon.tolist(), "bounds": [x1, y1, x2, y2],
             "white_mask": white.astype(np.uint8) * 255, "strict_mask": strict.astype(np.uint8) * 255}
    if unfiltered_white is not None:
        debug["rejected_mask"] = (unfiltered_white & ~white).astype(np.uint8) * 255
    return {prefix + k: float(v) for k, v in f.items()}, debug


def extract_features(image, keypoints, config=None):
    """Return ordered feature dictionary, geometry metadata, and ROI diagnostics."""
    config = config or FeatureConfig()
    p = np.asarray(keypoints, dtype=np.float64)
    if p.shape != (16, 3):
        raise FeatureError(f"Expected (16,3) pixel x/y/confidence, got {p.shape}")
    h, w = image.shape[:2]
    valid = (np.isfinite(p).all(axis=1) & (p[:, 2] >= config.keypoint_conf)
             & (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
             & (np.linalg.norm(p[:, :2], axis=1) > 1))
    if not valid[8:10].all():
        raise FeatureError("Points 9 and 10 are required for the front reference cross-line")
    xy = p[:, :2].copy()
    xy[~valid] = np.nan
    origin = xy[8:10].mean(axis=0)
    scale = float(np.linalg.norm(xy[9] - xy[8]))
    if scale < 6:
        raise FeatureError("Front reference cross-line is shorter than 6 pixels")
    if valid[10:].sum() < 2:
        raise FeatureError("At least two rear-body points (11-16) are needed to resolve heading")
    rear = np.nanmean(xy[10:], axis=0)
    transversal = (xy[9] - xy[8]) / scale
    forward = np.array([-transversal[1], transversal[0]])
    if float(forward @ (origin - rear)) < 0:
        forward *= -1
    if abs(float(forward @ (origin - rear))) < 0.05 * scale:
        raise FeatureError("Cannot reliably resolve the sign of the front heading")
    side = np.array([-forward[1], forward[0]])
    local = np.column_stack(((xy - origin) @ forward, (xy - origin) @ side)) / scale
    f = {}
    for i in range(16):
        f[f"geom_k{i+1}_forward"] = float(local[i, 0])
        f[f"geom_k{i+1}_side"] = float(local[i, 1])
        f[f"geom_k{i+1}_valid"] = float(valid[i])
    mids, widths = [], []
    for i, (a, b) in enumerate(PAIRS):
        ok = valid[a] and valid[b]
        mid = (xy[a] + xy[b]) / 2 if ok else np.full(2, np.nan)
        mids.append(mid)
        width = _distance(xy[a], xy[b], scale) if ok else np.nan
        widths.append(width)
        f[f"geom_pair{i+1}_width"] = width
        f[f"geom_pair{i+1}_forward"] = float((mid - origin) @ forward / scale)
        f[f"geom_pair{i+1}_side"] = float((mid - origin) @ side / scale)
        if ok and width > 0.01:
            direction = _unit(xy[b] - xy[a])
            a1, b1 = float(direction @ forward), float(direction @ side)
            f[f"geom_pair{i+1}_axis_cos2"] = a1*a1 - b1*b1
            f[f"geom_pair{i+1}_axis_sin2"] = 2*a1*b1
        else:
            f[f"geom_pair{i+1}_axis_cos2"] = np.nan
            f[f"geom_pair{i+1}_axis_sin2"] = np.nan
    for a, b in combinations(range(8), 2):
        f[f"geom_mid{a+1}_{b+1}_distance"] = _distance(mids[a], mids[b], scale)
    for a, b in [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)]:
        denom = (widths[a] + widths[b]) / 2
        f[f"geom_bucket_gap{a+1}_{b+1}"] = (_distance(mids[a], mids[b], scale) / denom
                                                        if denom > .01 else np.nan)
    rear_axis = (_unit(np.nanmean(xy[10:12], axis=0) - np.nanmean(xy[14:16], axis=0))
                 if valid[10:12].any() and valid[14:16].any() else None)
    f["geom_rear_relative_cos"] = float(rear_axis @ forward) if rear_axis is not None else np.nan
    f["geom_rear_relative_sin"] = float(rear_axis @ side) if rear_axis is not None else np.nan
    # Fixed-camera view descriptors. They condition the classifier, NOT a 3D correction.
    f.update(view_x=float(origin[0] / w), view_y=float(origin[1] / h),
             view_front_cos=float(forward[0]), view_front_sin=float(forward[1]),
             view_scale=float(scale / np.hypot(w, h)), view_aspect=float(w / h))
    bucket_poly = None
    if valid[:8].sum() >= 4:
        points = xy[:8][valid[:8]].astype(np.float32)
        bucket_poly = cv2.convexHull(points).reshape(-1, 2).astype(np.float64)
        center = bucket_poly.mean(axis=0)
        rays = bucket_poly - center
        lengths = np.linalg.norm(rays, axis=1, keepdims=True)
        bucket_poly += rays / np.maximum(lengths, 1) * config.bucket_pad_scale * scale
    arm_poly = None
    if valid[6:8].all():
        start, end = origin, xy[6:8].mean(axis=0)
        arm_axis = _unit(end - start)
        if arm_axis is not None:
            perp = np.array([-arm_axis[1], arm_axis[0]])
            start = start - arm_axis * .03 * scale
            end = end + arm_axis * .04 * scale
            radius = config.arm_half_width_scale * scale
            arm_poly = np.array([start-perp*radius, start+perp*radius,
                                 end+perp*radius, end-perp*radius])
    if config.shape_filter is not None and "arm_roi" in config.shape_filter:
        learned = config.shape_filter["arm_roi"]
        near = origin + forward * learned["forward_min"] * scale
        far = origin + forward * learned["forward_max"] * scale
        radius = learned["side_half_width"] * scale
        arm_poly = np.array([near-side*radius, near+side*radius, far+side*radius, far-side*radius])
    debug = {}
    for name, poly in [("arm", arm_poly), ("bucket", bucket_poly)]:
        stats, dbg = _tape_features(image, poly, origin, forward, side, scale, f"tape_{name}_", config)
        f.update(stats)
        debug[name] = dbg
    metadata = {"origin_px": origin.tolist(), "reference_width_px": scale,
                "front_axis_xy": forward.tolist(), "valid_keypoints": int(valid.sum()),
                "bucket_roi_available": bool(f["tape_bucket_roi_available"]),
                "arm_roi_available": bool(f["tape_arm_roi_available"])}
    return f, metadata, debug


def debug_overlay(image, keypoints, debug, title=""):
    result = image.copy()
    for name, color in [("arm", (255, 100, 0)), ("bucket", (0, 220, 0))]:
        d = debug.get(name)
        if d is None:
            continue
        x1, y1, x2, y2 = d["bounds"]
        region = result[y1:y2, x1:x2]
        selected = d["white_mask"] > 0
        if "rejected_mask" in d:
            rejected = d["rejected_mask"] > 0
            region[rejected] = (region[rejected] * .45 + np.array([255, 0, 255]) * .55).astype(np.uint8)
        region[selected] = (region[selected] * .45 + np.array([0, 0, 255]) * .55).astype(np.uint8)
        cv2.polylines(result, [np.round(d["polygon"]).astype(np.int32)], True, color, 2)
    for i, (x, y, conf) in enumerate(np.asarray(keypoints)):
        if np.isfinite([x,y,conf]).all() and conf >= .25 and x >= 0 and y >= 0:
            cv2.circle(result, (round(x), round(y)), 3, (255, 255, 0), -1)
            cv2.putText(result, str(i+1), (round(x)+3, round(y)-3), cv2.FONT_HERSHEY_SIMPLEX,
                        .4, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(result, str(i+1), (round(x)+3, round(y)-3), cv2.FONT_HERSHEY_SIMPLEX,
                        .4, (255,255,255), 1, cv2.LINE_AA)
    if title:
        cv2.putText(result, title, (15,35), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,0,0), 4, cv2.LINE_AA)
        cv2.putText(result, title, (15,35), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 1, cv2.LINE_AA)
    return result

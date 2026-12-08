"""Detect rock piles and 16-point loaders in ONE frame; publish ONE JSON file.

Run with C:/Users/Bai/anaconda3/python.exe. Camera 1, 1920x1080 by default.
Loader weights: best(2)(1).pt (16 keypoints); position remains the 11/12 midpoint.
World coordinates are ground-plane projections (meters), NOT recovered 3D.
q/Esc closes the preview. Use --help for image/video/headless options.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Import OpenCV BEFORE torch in this Anaconda environment: this order avoids
# the duplicate OpenMP initialization encountered with torch-first imports.
import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parent
CALIBRATION = PROJECT / "extrinsics_20261118T040125_565772Z.npz"
KEYPOINT_COUNT = 16
PAIRS = [(i, i + 1) for i in range(1, KEYPOINT_COUNT + 1, 2)]
CHINA_TZ = timezone(timedelta(hours=8))


def finite_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


def xy_list(values, digits=6):
    values = [finite_float(v) for v in values]
    return [round(v, digits) for v in values] if all(v is not None for v in values) else None


class GroundProjector:
    """Same undistortPoints(P=K) -> H -> Z=0 convention as the site calibration."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        with np.load(self.path, allow_pickle=False) as data:
            self.K = np.asarray(data["camera_matrix"], dtype=np.float64)
            self.distortion = np.asarray(data["dist_coeffs"], dtype=np.float64)
            self.H = np.asarray(data["H_undistorted_pixel_to_world_xy"], dtype=np.float64)
            self.width = int(data["image_width"])
            self.height = int(data["image_height"])
            self.conventions = str(data["conventions"].item()) if "conventions" in data else "See calibration file"
            self.calibrated_at = str(data["timestamp_utc"].item()) if "timestamp_utc" in data else None
            self.rms_px = finite_float(data["reprojection_rms_px"].item()) if "reprojection_rms_px" in data else None
            self.camera_index = int(data["camera_index"].item()) if "camera_index" in data else 1
        if (self.K.shape != (3, 3) or self.H.shape != (3, 3)
                or not np.isfinite(self.K).all() or not np.isfinite(self.H).all()
                or not np.isfinite(self.distortion).all() or abs(np.linalg.det(self.H)) < 1e-15
                or self.width <= 0 or self.height <= 0):
            raise ValueError("Invalid camera intrinsics / ground homography")

    def check_frame(self, shape):
        height, width = shape[:2]
        if (width, height) != (self.width, self.height):
            raise ValueError(f"Frame is {width}x{height}, calibration requires {self.width}x{self.height}. "
                             "Use the calibrated camera resolution; do not resize/crop the input.")

    def project(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        if not np.isfinite(points).all():
            raise ValueError("Non-finite pixel coordinate")
        undistorted = cv2.undistortPoints(points, self.K, self.distortion, P=self.K).reshape(-1, 2)
        homogeneous = np.c_[undistorted, np.ones(len(points))] @ self.H.T
        if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-10):
            raise ValueError("Pixel ray has no finite ground-plane intersection")
        result = homogeneous[:, :2] / homogeneous[:, 2:]
        if not np.isfinite(result).all():
            raise ValueError("Non-finite ground coordinate")
        return result

    def ground_to_pixel(self, points):
        """Invert the ground homography, then restore lens distortion for the raw frame."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        homogeneous = np.c_[points, np.ones(len(points))] @ np.linalg.inv(self.H).T
        if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-10):
            raise ValueError("Ground point has no finite image projection")
        undistorted = homogeneous[:, :2] / homogeneous[:, 2:]
        rays = np.c_[undistorted, np.ones(len(points))] @ np.linalg.inv(self.K).T
        pixels, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), self.K, self.distortion)
        pixels = pixels.reshape(-1, 2)
        if not np.isfinite(pixels).all():
            raise ValueError("Non-finite image coordinate")
        return pixels

    def metadata(self):
        return {"file": str(self.path), "image_size": [self.width, self.height],
                "timestamp_utc": self.calibrated_at, "reprojection_rms_px": self.rms_px,
                "conventions": self.conventions,
                "mapping": "undistortPoints(raw_pixel_xy, K, distortion, P=K), then homography",
                "coordinate_kind": "ground_plane_projection", "plane_z_m": 0.0,
                "units": "m", "camera_must_remain_fixed": True}


def location(pixel_xy, projector):
    pixel = xy_list(pixel_xy)
    if pixel is None:
        return {"pixel_xy": None, "normalized_xy": None, "ground_xy_m": None, "valid": False}
    try:
        world = xy_list(projector.project([pixel_xy])[0])
    except (ValueError, cv2.error):
        world = None
    return {"pixel_xy": pixel,
            "normalized_xy": xy_list([pixel_xy[0] / projector.width, pixel_xy[1] / projector.height]),
            "ground_xy_m": world, "valid": world is not None}


def pair_midpoint(first, second, projector):
    """World midpoint is AFTER projecting both endpoints (perspective matters)."""
    if not first["valid"] or not second["valid"]:
        return {"pixel_xy": None, "normalized_xy": None, "ground_xy_m": None,
                "valid": False, "reason": "both_keypoints_must_be_valid"}
    pixel = (np.asarray(first["pixel_xy"]) + second["pixel_xy"]) / 2
    world = (np.asarray(first["ground_xy_m"]) + second["ground_xy_m"]) / 2
    return {"pixel_xy": xy_list(pixel),
            "normalized_xy": xy_list([pixel[0] / projector.width, pixel[1] / projector.height]),
            "ground_xy_m": xy_list(world), "valid": True,
            "image_midpoint_projection_m": location(pixel, projector)["ground_xy_m"]}


def valid_box(box):
    return len(box) >= 6 and all(math.isfinite(float(v)) for v in box[:6]) and box[2] > box[0] and box[3] > box[1]


def box_info(box, projector):
    x1, y1, x2, y2 = map(float, box[:4])
    corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    try:
        ground_corners = [xy_list(xy) for xy in projector.project(corners)]
    except (ValueError, cv2.error):
        ground_corners = None
    return {"bbox_xyxy_px": xy_list([x1, y1, x2, y2], 3),
            "bbox_center": location([(x1 + x2) / 2, (y1 + y2) / 2], projector),
            "bbox_ground_corners_m": ground_corners}


def extract_stones(boxes, names, allowed_classes, projector):
    stones = []
    for box in boxes:
        if not valid_box(box) or int(box[5]) not in allowed_classes:
            continue
        cls = int(box[5])
        info = box_info(box, projector)
        stones.append({"index": len(stones) + 1, "class_id": cls, "class_name": names[cls],
                       "detection_confidence": round(float(box[4]), 6),
                       "position": info["bbox_center"], "position_definition": "detected_bbox_center_ground_projection",
                       **info})
    return stones


def extract_loaders(boxes, keypoints, names, projector, keypoint_confidence):
    loaders = []
    for index, box in enumerate(boxes):
        if not valid_box(box):
            continue
        points = keypoints[index] if index < len(keypoints) else []
        point_records = []
        for point_id in range(1, KEYPOINT_COUNT + 1):
            point = points[point_id - 1] if point_id <= len(points) else [float("nan"), float("nan"), 0]
            x, y, score = [finite_float(v) for v in point[:3]]
            usable = (x is not None and y is not None and score is not None and score >= keypoint_confidence
                      and 0 <= x < projector.width and 0 <= y < projector.height and (x != 0 or y != 0))
            loc = location([x, y], projector) if usable else {
                "pixel_xy": None, "normalized_xy": None, "ground_xy_m": None, "valid": False}
            point_records.append({"id": point_id, "confidence": score, "raw_pixel_xy": xy_list([x, y])
                                  if x is not None and y is not None else None, **loc})
        midpoints = {f"{a}_{b}": pair_midpoint(point_records[a - 1], point_records[b - 1], projector) for a, b in PAIRS}
        cls = int(box[5])
        loaders.append({"index": len(loaders) + 1, "class_id": cls, "state": names[cls],
                        "detection_confidence": round(float(box[4]), 6),
                        "position": midpoints["11_12"],
                        "position_definition": "midpoint_of_ground_projections_of_keypoints_11_and_12",
                        **box_info(box, projector), "keypoints": point_records, "pair_midpoints": midpoints})
    return loaders


def atomic_json(path, payload):
    """Readers see one complete old/new JSON, never half of a frame."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                temporary = None
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def make_payload(frame_id, captured_at, frame_shape, source, calibration, stones, loaders, status="running", **extra):
    return {"schema_version": 1, "status": status, "frame_id": frame_id,
            "captured_at": captured_at, "published_at": datetime.now(CHINA_TZ).isoformat(timespec="milliseconds"),
            "source": str(source), "frame_size_px": [int(frame_shape[1]), int(frame_shape[0])],
            "pixel_origin": "top_left", "pixel_x_direction": "right", "pixel_y_direction": "down",
            "world_units": "m", "coordinate_kind": "ground_plane_projection", "ground_plane_z_m": 0.0,
            "index_scope": "indices_are_per_frame_not_persistent_track_ids", "calibration": calibration,
            "stone_count": len(stones), "loader_count": len(loaders), "stones": stones, "loaders": loaders, **extra}


def load_models(args):
    # Never fetch weights/dependencies automatically from torch.hub.
    os.environ["YOLOv5_AUTOINSTALL"] = "false"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO

    device = "cuda:0" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested, but this PyTorch installation has no available CUDA device")
    for path in [args.loader_model, args.stone_model, args.yolov5_repo / "hubconf.py"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    loader = YOLO(str(args.loader_model)).to(device)
    if loader.task != "pose" or tuple(loader.model.kpt_shape) != (KEYPOINT_COUNT, 3):
        raise ValueError("Loader model must be YOLO Pose with 16 keypoints and a confidence channel")
    # Reuse the validated keypoint + white-tape shape + random-forest algorithm.
    # Only the four-state class is replaced; boxes, confidence and coordinates stay original.
    pose_program = PROJECT / "白条姿态识别_v2"
    if str(pose_program) not in sys.path:
        sys.path.insert(0, str(pose_program))
    from loader_pose_fusion import PoseRefiner
    loader._pose_refiner = PoseRefiner(
        pose_program / "results_shape_narrow/selected_classifier.joblib",
        weights=args.loader_model, mode="replace")
    stone = torch.hub.load(str(args.yolov5_repo), "custom", path=str(args.stone_model),
                           source="local", device=device, _verbose=False)
    stone.conf = args.stone_conf
    if args.stone_classes is not None:
        allowed = set(args.stone_classes)
    else:
        names = stone.names if isinstance(stone.names, dict) else dict(enumerate(stone.names))
        allowed = {i for i, name in names.items() if any(s in name.lower() for s in ("rock", "stone", "石"))}
        if not allowed and len(names) == 1:
            allowed = set(names)
    if not allowed:
        raise ValueError("No stone/rock class found. Specify --stone-classes explicitly")
    if not allowed.issubset(set(range(len(stone.names)))):
        raise ValueError("--stone-classes contains an invalid class index")
    print(f"Stone model: {args.stone_model}; names: {stone.names}")
    print(f"Loader model: {args.loader_model}; names: {loader.names}")
    print(f"Device: {device}; stone classes: {sorted(allowed)}")
    return stone, loader, allowed, device


def predict_frame(frame, stone_model, loader_model, allowed_classes, projector, args, device):
    projector.check_frame(frame.shape)
    tick = time.perf_counter()
    stone_result = stone_model(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), size=args.imgsz)
    stone_time = (time.perf_counter() - tick) * 1000
    tick = time.perf_counter()
    loader_result = loader_model.predict(frame, imgsz=args.imgsz, conf=args.loader_conf,
                                          device=device, save=False, verbose=False)[0].cpu()
    loader_time = (time.perf_counter() - tick) * 1000
    boxes = loader_result.boxes.data.tolist() if loader_result.boxes is not None else []
    if boxes and (loader_result.keypoints is None
                  or tuple(loader_result.keypoints.data.shape) != (len(boxes), KEYPOINT_COUNT, 3)):
        raise ValueError("Loader inference must return 16 keypoints with confidence for every detection")
    keypoints = loader_result.keypoints.data.tolist() if loader_result.keypoints is not None else []
    # Classify the raw, unannotated frame with the same predicted 16 keypoints.
    # PoseRefiner falls back to the original YOLO state when the geometry is unusable.
    for index, box in enumerate(boxes):
        if valid_box(box):
            refined, _ = loader_model._pose_refiner.refine(frame, keypoints[index], int(box[5]))
            box[5] = refined["class_id"]
    loader_time = (time.perf_counter() - tick) * 1000
    stones = extract_stones(stone_result.xyxy[0].detach().cpu().tolist(), stone_model.names, allowed_classes, projector)
    loaders = extract_loaders(boxes, keypoints, loader_result.names, projector, args.keypoint_conf)
    return stones, loaders, {"stone_ms": round(stone_time, 3), "loader_ms": round(loader_time, 3)}


def render(frame, stones, loaders, fps, projector):
    """Chinese labels using the local Windows font; no font downloads."""
    from PIL import Image, ImageDraw, ImageFont
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font_file = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    font = ImageFont.truetype(str(font_file), 24) if font_file.is_file() else ImageFont.load_default()
    small = ImageFont.truetype(str(font_file), 18) if font_file.is_file() else ImageFont.load_default()

    def text(at, value, color):
        draw.text(at, value, font=font, fill=color, stroke_width=2, stroke_fill="black")

    def coordinates(loc):
        return "XY(m): " + ", ".join(f"{v:+.3f}" for v in loc["ground_xy_m"]) if loc["valid"] else "XY: unavailable"

    # Draw in raw-image pixels, including lens distortion, just like detections.
    try:
        origin, x_end, y_end = projector.ground_to_pixel([[0, 0], [0.2, 0], [0, 0.2]])
        if 0 <= origin[0] < frame.shape[1] and 0 <= origin[1] < frame.shape[0]:
            for endpoint, label, color in [(x_end, "+X 0.2m", (255, 90, 70)),
                                            (y_end, "+Y 0.2m", (70, 180, 255))]:
                # Clip off-screen endpoints before drawing, keeping the correct direction.
                vector = endpoint - origin
                reach = 1.0
                for axis, limit in [(0, frame.shape[1] - 1), (1, frame.shape[0] - 1)]:
                    if vector[axis] > 0:
                        reach = min(reach, (limit - origin[axis]) / vector[axis])
                    elif vector[axis] < 0:
                        reach = min(reach, -origin[axis] / vector[axis])
                tip = origin + max(0, reach) * vector
                draw.line([tuple(origin), tuple(tip)], fill="black", width=7)
                draw.line([tuple(origin), tuple(tip)], fill=color, width=3)
                length = float(np.linalg.norm(tip - origin))
                if length > 10:
                    direction = (tip - origin) / length
                    normal = np.array([-direction[1], direction[0]])
                    draw.polygon([tuple(tip), tuple(tip - 14 * direction + 6 * normal),
                                  tuple(tip - 14 * direction - 6 * normal)], fill=color)
                label_xy = (min(max(0, tip[0] + 8), max(0, frame.shape[1] - 180)),
                            min(max(82, tip[1] - 30), max(82, frame.shape[0] - 36)))
                text(label_xy, label if reach >= 1 else label.split()[0], color)
            ox, oy = origin
            draw.ellipse((ox - 10, oy - 10, ox + 10, oy + 10), outline="black", width=5)
            draw.ellipse((ox - 9, oy - 9, ox + 9, oy + 9), outline="white", width=2)
            draw.line((ox - 16, oy, ox + 16, oy), fill="white", width=3)
            draw.line((ox, oy - 16, ox, oy + 16), fill="white", width=3)
            text((min(max(0, ox + 18), max(0, frame.shape[1] - 260)),
                  min(max(82, oy + 14), max(82, frame.shape[0] - 36))), "地面原点 (0, 0) m", "white")
        else:
            text((12, 80), "地面原点 (0, 0) 在画面外", "white")
    except (ValueError, cv2.error):
        text((12, 80), "地面原点投影不可用", "white")

    for stone in stones:
        color = (255, 170, 40)
        box = stone["bbox_xyxy_px"]
        draw.rectangle(box, outline=color, width=3)
        text((box[0], max(0, box[1] - 52)), f"石堆 {stone['index']} {stone['detection_confidence']:.2f}", color)
        loc = stone["position"]
        if loc["pixel_xy"]:
            x, y = loc["pixel_xy"]
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
            text((x + 8, y), coordinates(loc), color)
    for loader in loaders:
        color = (40, 240, 120)
        box = loader["bbox_xyxy_px"]
        draw.rectangle(box, outline=color, width=3)
        text((box[0], max(0, box[1] - 54)), f"{loader['state']} {loader['detection_confidence']:.2f}", color)
        points = loader["keypoints"]
        for a, b in PAIRS:
            if points[a - 1]["valid"] and points[b - 1]["valid"]:
                draw.line([tuple(points[a - 1]["pixel_xy"]), tuple(points[b - 1]["pixel_xy"])], fill=color, width=2)
        for point in points:
            if point["pixel_xy"] is not None:
                x, y = point["pixel_xy"]
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 70, 200), outline="black")
                draw.text((x + 5, y - 19), str(point["id"]), font=small, fill="white", stroke_width=2, stroke_fill="black")
        loc = loader["position"]
        if loc["valid"]:
            x, y = loc["pixel_xy"]
            draw.line((x - 10, y, x + 10, y), fill="yellow", width=3)
            draw.line((x, y - 10, x, y + 10), fill="yellow", width=3)
            text((x + 12, y + 12), "11/12 " + coordinates(loc), "yellow")
    text((12, 12), f"FPS {fps:.1f} | 石堆 {len(stones)} | 装载机 {len(loaders)} | 地面投影 m", "yellow")
    text((12, 44), "q / Esc 退出；所有输出坐标使用原始图像", "yellow")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="1", help="Camera index, image path, or video path")
    p.add_argument("--stone-model", type=Path, default=PROJECT / "stone.pt")
    p.add_argument("--loader-model", type=Path, default=PROJECT / "best(2)(1).pt")
    p.add_argument("--yolov5-repo", type=Path, default=PROJECT / "vendor/yolov5")
    p.add_argument("--calibration", type=Path, default=CALIBRATION)
    p.add_argument("--output", type=Path, default=PROJECT / "runs/stone_loader_world/coordinates.json")
    p.add_argument("--device", default="auto")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--stone-conf", type=float, default=0.25)
    p.add_argument("--loader-conf", type=float, default=0.25)
    p.add_argument("--keypoint-conf", type=float, default=0.25)
    p.add_argument("--stone-classes", type=int, nargs="+")
    p.add_argument("--backend", choices=["dshow", "any"], default="dshow")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--max-frames", type=int, default=0, help="0 = unlimited for camera/video")
    p.add_argument("--save-preview", type=Path, help="Optional last annotated image path")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    cap = None
    displayed = False
    payload = None
    projector = None
    frame_id = 0
    try:
        if any(not 0 < v <= 1 for v in [args.stone_conf, args.loader_conf, args.keypoint_conf]):
            raise ValueError("Confidence thresholds must be in (0, 1]")
        if args.imgsz <= 0 or args.max_frames < 0:
            raise ValueError("Invalid image size or frame limit")
        # Clear an earlier run before model/calibration loading can fail.
        atomic_json(args.output, make_payload(0, None, (0, 0), args.source, None, [], [], status="starting"))
        projector = GroundProjector(args.calibration)
        shape = (projector.height, projector.width, 3)
        metadata = projector.metadata()
        payload = make_payload(0, None, shape, args.source, metadata, [], [], status="starting")
        atomic_json(args.output, payload)
        stone_model, loader_model, allowed, device = load_models(args)
        source_path = Path(args.source)
        image_mode = source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        camera_mode = str(args.source).isdigit()
        if image_mode:
            frame = cv2.imdecode(np.fromfile(source_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Cannot decode image: {source_path}")
        else:
            if not camera_mode and not source_path.is_file():
                raise FileNotFoundError(source_path)
            source = int(args.source) if camera_mode else str(source_path)
            backend = cv2.CAP_DSHOW if camera_mode and os.name == "nt" and args.backend == "dshow" else cv2.CAP_ANY
            cap = cv2.VideoCapture(source, backend)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open source {args.source}; check camera index and other apps using it")
            if camera_mode:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, projector.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, projector.height)
        print(f"Calibration: {args.calibration}; required image size: {projector.width}x{projector.height}")
        print(f"Output: {args.output.resolve()} (one atomic JSON snapshot per processed frame)")
        print("World XY are Z=0 ground projections in meters. Keep the calibrated camera/markers fixed.")
        while True:
            loop_tick = time.perf_counter()
            if not image_mode:
                ok, frame = cap.read()
                if not ok or frame is None:
                    if camera_mode or frame_id == 0:
                        raise RuntimeError("Camera/video frame read failed")
                    break
            captured_at = datetime.now(CHINA_TZ).isoformat(timespec="milliseconds")
            projector.check_frame(frame.shape)
            frame_id += 1
            stones, loaders, timing = predict_frame(frame, stone_model, loader_model, allowed, projector, args, device)
            elapsed = time.perf_counter() - loop_tick
            payload = make_payload(frame_id, captured_at, frame.shape, args.source, metadata, stones, loaders,
                                   status="complete" if image_mode else "running", inference=timing,
                                   keypoint_confidence_threshold=args.keypoint_conf)
            atomic_json(args.output, payload)
            preview = render(frame, stones, loaders, 1 / max(elapsed, 1e-9), projector) if not args.no_display or args.save_preview else None
            if args.save_preview:
                args.save_preview.parent.mkdir(parents=True, exist_ok=True)
                encoded_ok, encoded = cv2.imencode(args.save_preview.suffix or ".jpg", preview)
                if not encoded_ok:
                    raise RuntimeError("Preview encoding failed")
                encoded.tofile(str(args.save_preview))
            if not args.no_display:
                if not displayed:
                    cv2.namedWindow("Stone + loader ground coordinates", cv2.WINDOW_NORMAL)
                    cv2.resizeWindow("Stone + loader ground coordinates", 1280, 720)
                    displayed = True
                cv2.imshow("Stone + loader ground coordinates", preview)
                key = cv2.waitKey(0 if image_mode else 1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty("Stone + loader ground coordinates", cv2.WND_PROP_VISIBLE) < 1:
                    break
            if image_mode or args.max_frames and frame_id >= args.max_frames:
                break
        if not image_mode:
            atomic_json(args.output, make_payload(frame_id, payload["captured_at"], shape, args.source, metadata, [], [], status="stopped"))
        print(f"Processed {frame_id} frame(s)")
        return 0
    except KeyboardInterrupt:
        if projector is not None:
            atomic_json(args.output, make_payload(frame_id, None, (projector.height, projector.width), args.source,
                                                  projector.metadata(), [], [], status="stopped"))
        return 0
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        error_shape = (projector.height, projector.width) if projector is not None else (0, 0)
        atomic_json(args.output, make_payload(frame_id, None, error_shape, args.source,
                                              projector.metadata() if projector is not None else None,
                                              [], [], status="error", error=str(error)))
        return 1
    finally:
        if cap is not None:
            cap.release()
        if displayed:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())

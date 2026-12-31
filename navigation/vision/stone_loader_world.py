"""Stone and loader ground coordinates from two ONNX YOLO models, without OpenCV.

The loader pose model supplies 16 keypoints. Its four posture classes are ignored.
Outputs the same schema-1 coordinate snapshot as stone_loader_world.py.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import queue
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CALIBRATION = HERE / "extrinsics_20261118T040125_565772Z.npz"
CHINA_TZ = timezone(timedelta(hours=8))
PAIRS = [(i, i + 1) for i in range(1, 17, 2)]


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def xy_list(values, digits=6):
    values = [finite(v) for v in values]
    return [round(v, digits) for v in values] if all(v is not None for v in values) else None


class GroundProjector:
    """Invert a five-coefficient Brown distortion, then apply the saved homography."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        with np.load(self.path, allow_pickle=False) as data:
            self.K = np.asarray(data["camera_matrix"], np.float64)
            self.dist = np.asarray(data["dist_coeffs"], np.float64).reshape(-1)
            self.H = np.asarray(data["H_undistorted_pixel_to_world_xy"], np.float64)
            self.width = int(data["image_width"])
            self.height = int(data["image_height"])
            self.conventions = str(data["conventions"].item()) if "conventions" in data else ""
            self.calibrated_at = str(data["timestamp_utc"].item()) if "timestamp_utc" in data else None
            self.rms_px = finite(data["reprojection_rms_px"].item()) if "reprojection_rms_px" in data else None
        if (self.K.shape != (3, 3) or self.H.shape != (3, 3) or self.dist.shape != (5,)
                or not np.isfinite(self.K).all() or not np.isfinite(self.H).all()
                or not np.isfinite(self.dist).all() or abs(np.linalg.det(self.H)) < 1e-15):
            raise ValueError("Invalid calibration; expected K, five distortion terms and homography")
        self.Kinv = np.linalg.inv(self.K)
        self.Hinv = np.linalg.inv(self.H)

    def check_frame(self, image):
        if image.size != (self.width, self.height):
            raise ValueError(f"Frame is {image.width}x{image.height}; calibration requires "
                             f"{self.width}x{self.height}. Do not crop or resize the camera input.")

    def _normalize(self, pixels):
        points = np.asarray(pixels, np.float64).reshape(-1, 2)
        rays = np.c_[points, np.ones(len(points))] @ self.Kinv.T
        return rays[:, :2] / rays[:, 2:]

    def _distort(self, xy):
        k1, k2, p1, p2, k3 = self.dist
        x, y = xy[:, 0], xy[:, 1]
        r2 = x*x + y*y
        radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
        dx = 2*p1*x*y + p2*(r2 + 2*x*x)
        dy = p1*(r2 + 2*y*y) + 2*p2*x*y
        return np.c_[x*radial + dx, y*radial + dy], radial, dx, dy

    def project(self, pixels):
        distorted = self._normalize(pixels)
        estimate = distorted.copy()
        for _ in range(12):
            _, radial, dx, dy = self._distort(estimate)
            if np.any(np.abs(radial) < 1e-12):
                raise ValueError("Invalid lens distortion inverse")
            estimate = (distorted - np.c_[dx, dy]) / radial[:, None]
        undistorted = np.c_[estimate, np.ones(len(estimate))] @ self.K.T
        undistorted = undistorted[:, :2] / undistorted[:, 2:]
        world = np.c_[undistorted, np.ones(len(undistorted))] @ self.H.T
        if not np.isfinite(world).all() or np.any(np.abs(world[:, 2]) < 1e-10):
            raise ValueError("Pixel has no finite ground-plane projection")
        return world[:, :2] / world[:, 2:]

    def ground_to_pixel(self, points):
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        undistorted = np.c_[pts, np.ones(len(pts))] @ self.Hinv.T
        undistorted = undistorted[:, :2] / undistorted[:, 2:]
        distorted, _, _, _ = self._distort(self._normalize(undistorted))
        pixels = np.c_[distorted, np.ones(len(distorted))] @ self.K.T
        pixels = pixels[:, :2] / pixels[:, 2:]
        if not np.isfinite(pixels).all():
            raise ValueError("Ground point has no finite image projection")
        return pixels

    def metadata(self):
        return {"file": str(self.path), "image_size": [self.width, self.height],
                "timestamp_utc": self.calibrated_at, "reprojection_rms_px": self.rms_px,
                "conventions": self.conventions,
                "mapping": "Brown 5-term iterative undistortion, then homography",
                "coordinate_kind": "ground_plane_projection", "plane_z_m": 0.0,
                "units": "m", "camera_must_remain_fixed": True}


def location(pixel, projector):
    pixel = xy_list(pixel)
    if pixel is None:
        return {"pixel_xy": None, "normalized_xy": None, "ground_xy_m": None, "valid": False}
    try:
        world = xy_list(projector.project([pixel])[0])
    except ValueError:
        world = None
    return {"pixel_xy": pixel,
            "normalized_xy": xy_list([pixel[0]/projector.width, pixel[1]/projector.height]),
            "ground_xy_m": world, "valid": world is not None}


def pair_midpoint(first, second, projector):
    if not first["valid"] or not second["valid"]:
        return {"pixel_xy": None, "normalized_xy": None, "ground_xy_m": None,
                "valid": False, "reason": "both_keypoints_must_be_valid"}
    pixel = (np.asarray(first["pixel_xy"]) + second["pixel_xy"]) / 2
    world = (np.asarray(first["ground_xy_m"]) + second["ground_xy_m"]) / 2
    return {"pixel_xy": xy_list(pixel),
            "normalized_xy": xy_list([pixel[0]/projector.width, pixel[1]/projector.height]),
            "ground_xy_m": xy_list(world), "valid": True,
            "image_midpoint_projection_m": location(pixel, projector)["ground_xy_m"]}


def box_info(box, projector):
    x1, y1, x2, y2 = map(float, box[:4])
    corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    try:
        ground_corners = [xy_list(p) for p in projector.project(corners)]
    except ValueError:
        ground_corners = None
    return {"bbox_xyxy_px": xy_list([x1, y1, x2, y2], 3),
            "bbox_center": location([(x1+x2)/2, (y1+y2)/2], projector),
            "bbox_ground_corners_m": ground_corners}


def letterbox(image, size):
    gain = min(size/image.width, size/image.height)
    width, height = round(image.width*gain), round(image.height*gain)
    left = round((size-width)/2 - 0.1)
    top = round((size-height)/2 - 0.1)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((width, height), Image.Resampling.BILINEAR), (left, top))
    array = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(array), gain, left, top


def nms(boxes, scores, threshold, limit):
    if len(scores) == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order) and len(keep) < limit:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not len(rest):
            break
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        overlap = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
        a = np.maximum(0, boxes[i, 2]-boxes[i, 0]) * np.maximum(0, boxes[i, 3]-boxes[i, 1])
        b = np.maximum(0, boxes[rest, 2]-boxes[rest, 0]) * np.maximum(0, boxes[rest, 3]-boxes[rest, 1])
        iou = overlap / np.maximum(a+b-overlap, 1e-12)
        order = rest[iou <= threshold]
    return np.asarray(keep, dtype=np.int64)


def create_detector(path, expected_task):
    import importlib.util
    import sys
    name = "loader_inference_backend"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("inference_backend.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].AutoDetector(path, expected_task, OnnxDetector)


class OnnxDetector:
    def __init__(self, path, expected_task):
        self.path = Path(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(self.path), options, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        if inp.shape != [1, 3, 640, 640]:
            raise ValueError(f"Unexpected model input shape: {inp.shape}")
        self.input_name = inp.name
        self.task = expected_task
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta.get("names", "{}"))
        if expected_task == "pose" and meta.get("kpt_shape") != "[16, 3]":
            raise ValueError("Loader model must have 16 XY-confidence keypoints")

    def infer_tensor(self, tensor):
        return self.session.run(None, {self.input_name: tensor})

    def detect(self, image, confidence, iou, max_det):
        tensor, gain, left, top = letterbox(image, 640)
        output = self.infer_tensor(tensor)[0][0]
        if self.task == "pose":
            if output.shape[0] != 56:
                raise ValueError(f"Unexpected pose output shape: {output.shape}")
            rows = output.T
            cls = rows[:, 4:8].argmax(1)
            scores = rows[np.arange(len(rows)), cls+4]
            keypoints = rows[:, 8:].reshape(-1, 16, 3)
        else:
            if output.shape[1] != 6:
                raise ValueError(f"Unexpected stone output shape: {output.shape}")
            rows = output
            cls = np.zeros(len(rows), np.int64)
            scores = rows[:, 4] * rows[:, 5]
            keypoints = None
        valid = np.flatnonzero(np.isfinite(rows).all(axis=1) & (scores >= confidence))
        if len(valid) == 0:
            return []
        rows, scores, cls = rows[valid], scores[valid], cls[valid]
        keypoints = keypoints[valid] if keypoints is not None else None
        center = rows[:, :2]
        half = rows[:, 2:4] / 2
        boxes = np.concatenate([center-half, center+half], axis=1)
        selected = nms(boxes, scores, iou, max_det)
        result = []
        for i in selected:
            x1, y1, x2, y2 = boxes[i]
            box = np.array([(x1-left)/gain, (y1-top)/gain,
                            (x2-left)/gain, (y2-top)/gain], np.float64)
            box[[0, 2]] = box[[0, 2]].clip(0, image.width)
            box[[1, 3]] = box[[1, 3]].clip(0, image.height)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            points = None
            if keypoints is not None:
                points = keypoints[i].astype(np.float64).copy()
                points[:, 0] = (points[:, 0]-left)/gain
                points[:, 1] = (points[:, 1]-top)/gain
            result.append((box, float(scores[i]), int(cls[i]), points))
        return result


def extract_stones(detections, detector, projector):
    stones = []
    for box, score, cls, _ in detections:
        info = box_info(box, projector)
        stones.append({"index": len(stones)+1, "class_id": cls,
                       "class_name": detector.names.get(cls, "rock_pile"),
                       "detection_confidence": round(score, 6),
                       "position": info["bbox_center"],
                       "position_definition": "detected_bbox_center_ground_projection", **info})
    return stones


class FirstFrameStones:
    """Measure fixed pile positions once per vision session, once a valid ground projection is available."""
    def __init__(self, detector, projector):
        self.detector = detector
        self.projector = projector
        self.frame_id = None
        self.stones = []

    def observe(self, image, frame_id, confidence, iou, max_det):
        if self.frame_id is not None:
            return self.stones, 0.0
        start = time.perf_counter()
        detections = self.detector.detect(image, confidence, iou, max_det)
        candidates = extract_stones(detections, self.detector, self.projector)
        self.stones = [s for s in candidates if s["position"]["valid"]]
        if not self.stones:
            return self.stones, (time.perf_counter() - start) * 1000
        for stone in self.stones:
            stone["reference_frame_id"] = frame_id
        self.frame_id = frame_id
        self.detector = None
        return self.stones, (time.perf_counter() - start) * 1000


def extract_loaders(detections, projector, keypoint_conf):
    loaders = []
    for box, score, _, points in detections:
        records = []
        for point_id, (x, y, conf) in enumerate(points, 1):
            usable = (np.isfinite([x, y, conf]).all() and conf >= keypoint_conf
                      and 0 <= x < projector.width and 0 <= y < projector.height
                      and (x != 0 or y != 0))
            loc = location([x, y], projector) if usable else {
                "pixel_xy": None, "normalized_xy": None, "ground_xy_m": None, "valid": False}
            records.append({"id": point_id, "confidence": finite(conf),
                            "raw_pixel_xy": xy_list([x, y]), **loc})
        midpoints = {f"{a}_{b}": pair_midpoint(records[a-1], records[b-1], projector) for a, b in PAIRS}
        loaders.append({"index": len(loaders)+1, "class_id": None, "state": None,
                        "class_name": "loader", "detection_confidence": round(score, 6),
                        "position": midpoints["11_12"],
                        "position_definition": "midpoint_of_ground_projections_of_keypoints_11_and_12",
                        **box_info(box, projector), "keypoints": records,
                        "pair_midpoints": midpoints})
    return loaders


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name+".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def payload(frame_id, captured_at, image_size, source, calibration, stones, loaders, status="running", **extra):
    return {"schema_version": 1, "status": status, "frame_id": frame_id,
            "captured_at": captured_at,
            "published_at": datetime.now(CHINA_TZ).isoformat(timespec="milliseconds"),
            "source": str(source), "frame_size_px": list(image_size),
            "pixel_origin": "top_left", "pixel_x_direction": "right", "pixel_y_direction": "down",
            "world_units": "m", "coordinate_kind": "ground_plane_projection",
            "ground_plane_z_m": 0.0,
            "index_scope": "indices_are_per_frame_not_persistent_track_ids",
            "calibration": calibration, "stone_count": len(stones), "loader_count": len(loaders),
            "stones": stones, "loaders": loaders, **extra}


def ffmpeg_path(arg):
    candidate = Path(arg) if arg else HERE / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    found = str(candidate) if candidate.is_file() else shutil.which("ffmpeg")
    if not found:
        raise FileNotFoundError("FFmpeg required for camera/video. Install it or pass --ffmpeg PATH")
    return found


def camera_name(ffmpeg, index):
    command = [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    text = subprocess.run(command, capture_output=True, text=True, errors="replace").stderr
    text = text.split("DirectShow audio devices", 1)[0]
    devices = re.findall(r'^\[[^\]]+\]\s+"([^"\r\n]+)" \((?:video|none)\)', text, re.M)
    if index >= len(devices):
        raise ValueError(f"Camera index {index} unavailable; DirectShow video devices: {devices}")
    return devices[index]


class FrameSource:
    def __init__(self, source, projector, ffmpeg_arg, camera_override, *, capture_timestamps=False,
                 input_format=None, framerate=None):
        self.source = source
        self.capture_monotonic_s = None
        self.timestamps = None
        self.process = None
        self.single = None
        path = Path(source)
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
            with Image.open(path) as opened:
                self.single = opened.convert("RGB")
            projector.check_frame(self.single)
            return
        ffmpeg = ffmpeg_path(ffmpeg_arg)
        if source.isdigit():
            self.width, self.height = projector.width, projector.height
            if os.name == "nt":
                name = camera_override or camera_name(ffmpeg, int(source))
                input_args = ["-f", "dshow", "-video_size", f"{self.width}x{self.height}", "-i", f"video={name}"]
            else:
                input_args = ["-f", "v4l2", "-video_size", f"{self.width}x{self.height}"]
                if input_format is not None:
                    input_args += ["-input_format", input_format]
                if framerate is not None:
                    input_args += ["-framerate", str(framerate)]
                input_args += ["-i", f"/dev/video{source}"]
        else:
            if not path.is_file():
                raise FileNotFoundError(path)
            info = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True,
                                  text=True, errors="replace").stderr
            video_lines = [line for line in info.splitlines() if "Video:" in line]
            found = re.search(r"\b(\d{2,5})x(\d{2,5})\b", video_lines[0]) if video_lines else None
            if not found:
                raise ValueError("Could not determine video resolution")
            self.width, self.height = map(int, found.groups())
            input_args = ["-i", str(path)]
        if (self.width, self.height) != (projector.width, projector.height):
            raise ValueError(f"Source is {self.width}x{self.height}, but calibration is "
                             f"{projector.width}x{projector.height}")
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", *input_args,
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        if capture_timestamps and source.isdigit() and os.name == 'posix':
            # Preserve V4L2 buffer PTS. A rawvideo pipe alone discards them.
            command[command.index("-loglevel")+1] = "info"
            command[1:1] = ["-copyts", "-nostats"]
            output = command.index("-f", command.index("-i")+2)
            command[output:output] = ["-vf", "settb=1/1000000,showinfo=checksum=0", "-fps_mode", "passthrough"]
            self.timestamps = queue.Queue()
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        stdin=subprocess.DEVNULL, bufsize=10**7)
        if self.timestamps is not None:
            self.timestamp_reader = threading.Thread(target=self.read_timestamps, daemon=True)
            self.timestamp_reader.start()

    def read_timestamps(self):
        try:
            for line in self.process.stderr:
                match = re.search(rb'Parsed_showinfo_.*?\bn:\s*(\d+)\s+pts:\s*(-?\d+|NOPTS)', line)
                if match:
                    index, pts = match.groups()
                    self.timestamps.put((int(index), None if pts == b'NOPTS' else int(pts) / 1e6))
        finally:
            self.timestamps.put(None)

    def read(self):
        if self.single is not None:
            frame, self.single = self.single, None
            return frame
        if self.process is None:
            return None
        size = self.width*self.height*3
        chunks = bytearray()
        while len(chunks) < size:
            part = self.process.stdout.read(size-len(chunks))
            if not part:
                if not chunks and self.process.returncode is None:
                    self.process.wait(timeout=2)
                if not chunks and self.process.returncode == 0:
                    return None
                detail = self.process.stderr.read().decode("utf-8", "replace")[-1000:] if self.timestamps is None else str(self.process.poll())
                raise RuntimeError("FFmpeg frame read failed: " + detail)
            chunks.extend(part)
        if self.timestamps is not None:
            entry = self.timestamps.get(timeout=2.)
            expected = getattr(self, 'next_timestamp_index', 0)
            if entry is None or entry[0] != expected:
                raise ValueError('相机帧与采集时间序号不匹配')
            self.next_timestamp_index = expected + 1
            stamp = entry[1]
            now = time.monotonic()
            if stamp is not None and abs(time.time() - stamp) < 60.:
                stamp = now + (stamp - time.time())
            self.capture_monotonic_s = stamp if stamp is not None and 0 <= now-stamp < 60. else None
        return Image.frombytes("RGB", (self.width, self.height), bytes(chunks))

    def close(self):
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
            if self.timestamps is not None:
                self.timestamp_reader.join(timeout=2)
            self.process.stderr.close()


def render(image, stones, loaders, fps, projector):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    fonts = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc",
             Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")]
    font_path = next((p for p in fonts if p.is_file()), None)
    font = ImageFont.truetype(str(font_path), 23) if font_path else ImageFont.load_default()
    small = ImageFont.truetype(str(font_path), 17) if font_path else ImageFont.load_default()

    def label(xy, value, color):
        draw.text(xy, value, font=font, fill=color, stroke_width=2, stroke_fill="black")

    def coordinates(loc):
        return ("XY(m): " + ", ".join(f"{v:+.3f}" for v in loc["ground_xy_m"])) if loc["valid"] else "XY: unavailable"

    try:
        origin, x_end, y_end = projector.ground_to_pixel([[0, 0], [0.2, 0], [0, 0.2]])
        if 0 <= origin[0] < image.width and 0 <= origin[1] < image.height:
            for tip, text, color in ((x_end, "+X 0.2m", (255, 90, 70)),
                                     (y_end, "+Y 0.2m", (70, 180, 255))):
                direction = tip-origin
                reach = 1.0
                for axis, limit in ((0, image.width-1), (1, image.height-1)):
                    if direction[axis] > 0:
                        reach = min(reach, (limit-origin[axis])/direction[axis])
                    elif direction[axis] < 0:
                        reach = min(reach, -origin[axis]/direction[axis])
                tip = origin + max(0, reach)*direction
                draw.line([tuple(origin), tuple(tip)], fill=color, width=4)
                label(tuple(tip+8), text if reach >= 1 else text.split()[0], color)
            draw.ellipse((origin[0]-8, origin[1]-8, origin[0]+8, origin[1]+8), outline="white", width=3)
    except ValueError:
        pass
    for stone in stones:
        box = stone["bbox_xyxy_px"]
        draw.rectangle(box, outline=(255, 170, 40), width=3)
        label((box[0], max(0, box[1]-50)), f"已锁定石堆 {stone['index']}" if "reference_frame_id" in stone else f"石堆 {stone['index']} {stone['detection_confidence']:.2f}", (255, 170, 40))
        loc = stone["position"]
        if loc["pixel_xy"]:
            x, y = loc["pixel_xy"]
            draw.ellipse((x-6, y-6, x+6, y+6), fill=(255, 170, 40))
            label((x+8, y), coordinates(loc), (255, 170, 40))
    for loader in loaders:
        box = loader["bbox_xyxy_px"]
        draw.rectangle(box, outline=(40, 240, 120), width=3)
        label((box[0], max(0, box[1]-50)), f"装载机 {loader['index']} {loader['detection_confidence']:.2f}", (40, 240, 120))
        points = loader["keypoints"]
        for a, b in PAIRS:
            if points[a-1]["valid"] and points[b-1]["valid"]:
                draw.line([tuple(points[a-1]["pixel_xy"]), tuple(points[b-1]["pixel_xy"])],
                          fill=(40, 240, 120), width=2)
        for point in points:
            if point["pixel_xy"] is not None:
                x, y = point["pixel_xy"]
                draw.ellipse((x-4, y-4, x+4, y+4), fill=(255, 70, 200))
                draw.text((x+5, y-19), str(point["id"]), font=small, fill="white",
                          stroke_width=2, stroke_fill="black")
        loc = loader["position"]
        if loc["valid"]:
            x, y = loc["pixel_xy"]
            draw.line((x-10, y, x+10, y), fill="yellow", width=3)
            draw.line((x, y-10, x, y+10), fill="yellow", width=3)
            label((x+12, y+12), "11/12 " + coordinates(loc), "yellow")
    label((12, 12), f"FPS {fps:.1f} | 石堆 {len(stones)} | 装载机 {len(loaders)} | 地面投影 m", "yellow")
    label((12, 44), "q / Esc 退出；所有输出坐标使用原始图像", "yellow")
    return image


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index, image, or video path")
    parser.add_argument("--stone-model", type=Path, default=HERE / "stone.onnx")
    parser.add_argument("--loader-model", type=Path, default=HERE / "loader_pose.onnx")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--output", type=Path, default=HERE / "runs/stone_loader_world_no_cv/coordinates.json")
    parser.add_argument("--ffmpeg", help="FFmpeg binary for camera/video, if not bundled/on PATH")
    parser.add_argument("--camera-name", help="Windows DirectShow device name, bypass index lookup")
    parser.add_argument("--stone-conf", type=float, default=0.25)
    parser.add_argument("--loader-conf", type=float, default=0.25)
    parser.add_argument("--keypoint-conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-preview", type=Path)
    return parser


def main(argv=None):
    args = argument_parser().parse_args(argv)
    source = None
    window = None
    frame_id = 0
    projector = None
    image_size = (0, 0)
    try:
        if any(not 0 < x <= 1 for x in (args.stone_conf, args.loader_conf, args.keypoint_conf, args.iou)):
            raise ValueError("Confidence and IoU thresholds must be in (0,1]")
        if args.max_det <= 0 or args.max_frames < 0:
            raise ValueError("Invalid max-det/max-frames")
        atomic_json(args.output, payload(0, None, image_size, args.source, None, [], [], "starting"))
        projector = GroundProjector(args.calibration)
        image_size = (projector.width, projector.height)
        meta = projector.metadata()
        atomic_json(args.output, payload(0, None, image_size, args.source, meta, [], [], "starting"))
        stone_reference = FirstFrameStones(create_detector(args.stone_model, "detect"), projector)
        loader_detector = create_detector(args.loader_model, "pose")
        source = FrameSource(args.source, projector, args.ffmpeg, args.camera_name)
        if not args.no_display:
            import tkinter as tk
            from PIL import ImageTk
            window = tk.Tk()
            window.title("Stone + loader ground coordinates (no OpenCV)")
            view = tk.Label(window)
            view.pack()
            closed = False
            def stop(event=None):
                nonlocal closed
                closed = True
            window.bind("<q>", stop)
            window.bind("<Escape>", stop)
            window.protocol("WM_DELETE_WINDOW", stop)
        while True:
            tick = time.perf_counter()
            image = source.read()
            if image is None:
                if frame_id == 0 or args.source.isdigit():
                    raise RuntimeError("No frame received from source")
                break
            projector.check_frame(image)
            frame_id += 1
            captured_at = datetime.now(CHINA_TZ).isoformat(timespec="milliseconds")
            stones, stone_ms = stone_reference.observe(
                image, frame_id, args.stone_conf, args.iou, args.max_det)
            t0 = time.perf_counter()
            loader_detections = loader_detector.detect(image, args.loader_conf, args.iou, args.max_det)
            loader_ms = (time.perf_counter()-t0)*1000
            loaders = extract_loaders(loader_detections, projector, args.keypoint_conf)
            record = payload(frame_id, captured_at, image_size, args.source, meta, stones, loaders,
                             "complete" if source.single is None and Path(args.source).suffix.lower() in
                             {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"} else "running",
                             inference={"stone_ms": round(stone_ms, 3), "loader_ms": round(loader_ms, 3)},
                             stone_reference_frame_id=stone_reference.frame_id,
                             keypoint_confidence_threshold=args.keypoint_conf,
                             loader_posture_classification=False)
            atomic_json(args.output, record)
            if window is not None or args.save_preview:
                preview = render(image, stones, loaders, 1/max(time.perf_counter()-tick, 1e-9), projector)
                if args.save_preview:
                    args.save_preview.parent.mkdir(parents=True, exist_ok=True)
                    preview.save(args.save_preview)
                if window is not None:
                    shown = preview.copy()
                    shown.thumbnail((1280, 720))
                    photo = ImageTk.PhotoImage(shown)
                    view.configure(image=photo)
                    view.image = photo
                    window.update()
                    if closed:
                        break
            if source.process is None or (args.max_frames and frame_id >= args.max_frames):
                break
        if source.process is not None:
            atomic_json(args.output, payload(frame_id, None, image_size, args.source, meta, [], [], "stopped"))
        print(f"Processed {frame_id} frame(s); output: {args.output}")
        return 0
    except KeyboardInterrupt:
        if projector:
            atomic_json(args.output, payload(frame_id, None, image_size, args.source,
                                             projector.metadata(), [], [], "stopped"))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        atomic_json(args.output, payload(frame_id, None, image_size, args.source,
                                         projector.metadata() if projector else None,
                                         [], [], "error", error=str(exc)))
        return 1
    finally:
        if source is not None:
            source.close()
        if window is not None:
            window.destroy()


if __name__ == "__main__":
    raise SystemExit(main())

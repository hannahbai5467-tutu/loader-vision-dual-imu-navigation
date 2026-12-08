"""Camera, ONNX localization, previews and recordings without OpenCV."""
from __future__ import annotations

import copy
import importlib.util
import io
import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
VISION = ROOT / "vision"
CALIBRATION = VISION / "extrinsics_20261118T040125_565772Z.npz"


def load_program():
    spec = importlib.util.spec_from_file_location(
        "deployed_stone_loader_world_no_cv", VISION / "stone_loader_world.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    return program


def jpeg_thumbnail(image):
    thumbnail = image.copy()
    thumbnail.thumbnail((960, 540), Image.Resampling.BILINEAR)
    stream = io.BytesIO()
    thumbnail.save(stream, format="JPEG", quality=80)
    return stream.getvalue()


class LocalCameraVision:
    def __init__(self, output, enabled=True, collection_start=None):
        self.collection_start = collection_start
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.raw = None
        self.captured = 0.
        self.frame_id = 0
        self.raw_jpeg = None
        self.annotated_jpeg = None
        self.annotation_capture = 0.
        self.payload = {'status': 'starting', 'error': None}
        self.camera_status = 'starting'
        self.model_status = 'starting'
        self.inference_backends = {}
        self.record_requested = False
        self.writer = None
        self.video_path = None
        self.record_metadata = None
        self.source = None
        self.render_pending = None
        self.render_event = threading.Event()
        self.raw_preview_event = threading.Event()
        self.render_error = None
        self.threads = []
        if enabled:
            for fn in (self.capture, self.detect, self.draw_raw_preview, self.draw_overlay):
                thread = threading.Thread(target=fn, daemon=True)
                self.threads.append(thread)
                thread.start()
        else:
            self.payload = {'status': 'disabled', 'error': '软件测试：相机未启用'}
            self.camera_status = 'disabled'
            self.model_status = 'disabled'

    def begin_recording(self, ffmpeg):
        self.video_path = self.output / ('camera_' + str(time.time_ns()) + '.avi')
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                   '-pix_fmt', 'rgb24', '-video_size', '1920x1080', '-framerate', '10',
                   '-i', '-', '-c:v', 'mjpeg', '-q:v', '4', str(self.video_path)]
        self.writer = subprocess.Popen(command, stdin=subprocess.PIPE,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.record_metadata = self.video_path.with_suffix('.frames.jsonl').open('x', encoding='utf-8')

    def end_recording(self):
        if self.writer is not None:
            if self.writer.stdin is not None:
                self.writer.stdin.close()
            try:
                self.writer.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.writer.terminate()
                self.writer.wait(timeout=3)
            self.writer = None
        if self.record_metadata is not None:
            self.record_metadata.close()
            self.record_metadata = None

    def capture(self):
        try:
            program = load_program()
            projector = program.GroundProjector(CALIBRATION)
            ffmpeg = program.ffmpeg_path(None)
            while not self.stop_event.is_set():
                source = None
                try:
                    source = program.FrameSource('0', projector, ffmpeg, None, capture_timestamps=True,
                                                 input_format='mjpeg', framerate=10)
                    with self.lock:
                        self.source = source
                    while not self.stop_event.is_set():
                        frame = source.read()
                        if frame is None:
                            raise RuntimeError('相机0读帧失败')
                        projector.check_frame(frame)
                        captured = time.time()
                        with self.lock:
                            self.raw = frame
                            self.frame_capture_mono = source.capture_monotonic_s
                            self.captured = captured
                            self.frame_id += 1
                            frame_id = self.frame_id
                            self.camera_status = 'running'
                            record_requested = self.record_requested
                        self.raw_preview_event.set()
                        if record_requested and self.writer is None:
                            self.begin_recording(ffmpeg)
                        elif not record_requested and self.writer is not None:
                            self.end_recording()
                        if self.writer is not None:
                            self.writer.stdin.write(frame.tobytes())
                            self.record_metadata.write(json.dumps({
                                'frame_id': frame_id, 'capture_epoch': captured}) + '\n')
                            self.record_metadata.flush()
                except Exception as exc:
                    with self.lock:
                        self.camera_status = str(exc)
                        self.raw = None
                    self.stop_event.wait(2)
                finally:
                    self.end_recording()
                    if source is not None:
                        source.close()
                    with self.lock:
                        if self.source is source:
                            self.source = None
        except Exception as exc:
            with self.lock:
                self.camera_status = str(exc)
                self.raw = None

    def _report_backends(self, program, stone, loader):
        status = {"stone": dict(stone.status), "loader": dict(loader.status)}
        if status != self.inference_backends:
            with self.lock:
                self.inference_backends = status
            try:
                program.atomic_json(self.output / "inference_backends.json", status)
            except Exception as exc:
                print("inference backend report: " + str(exc), flush=True)

    def detect(self):
        stone_detector = loader = None
        try:
            program = load_program()
            projector = program.GroundProjector(CALIBRATION)
            stone_detector = program.create_detector(VISION / 'stone.onnx', 'detect')
            last_round = None
            loader = program.create_detector(VISION / 'loader_pose.onnx', 'pose')
            self._report_backends(program, stone_detector, loader)
            with self.lock:
                self.model_status = 'running'
            last = -1
            while not self.stop_event.wait(.01):
                stone_detector.poll_recovery()
                loader.poll_recovery()
                self._report_backends(program, stone_detector, loader)
                with self.lock:
                    if self.raw is None or self.frame_id == last:
                        continue
                    frame = self.raw
                    capture_mono = self.frame_capture_mono
                    captured = self.captured
                    last = self.frame_id
                start = self.collection_start.value if self.collection_start is not None else -1.
                if start == 0 or (start > 0 and (capture_mono is None or capture_mono < start)):
                    continue
                if start != last_round:
                    stone_reference = program.FirstFrameStones(stone_detector, projector)
                    last_round = start
                stones, stone_ms = stone_reference.observe(frame, last, .25, .45, 100)
                t = time.perf_counter()
                loaders = program.extract_loaders(loader.detect(frame, .25, .45, 100), projector, .25)
                loader_ms = round((time.perf_counter() - t) * 1000, 3)
                timing = {'stone_ms': round(stone_ms, 3), 'loader_ms': loader_ms}
                self._report_backends(program, stone_detector, loader)
                result = program.payload(
                    last, datetime.fromtimestamp(captured, program.CHINA_TZ).isoformat(timespec='milliseconds'),
                    frame.size, '0', projector.metadata(), stones, loaders,
                    inference=timing, capture_epoch=captured, capture_monotonic_s=capture_mono, collection_start=start,
                    stone_detection_enabled=stone_reference.frame_id in (None, last),
                    stone_reference_frame_id=stone_reference.frame_id,
                    goal_source='vision_stone_or_manual_world_point',
                    loader_posture_classification=False)
                if self.collection_start is not None and start != self.collection_start.value:
                    continue
                with self.lock:
                    result['result_ready_monotonic_s'] = time.monotonic()
                    self.payload = result
                    self.render_pending = (program, projector, frame, stones, loaders, timing, captured)
                self.render_event.set()
                program.atomic_json(self.output / 'coordinates.json', result)
        except Exception as exc:
            import traceback
            error = traceback.format_exc()
            with self.lock:
                self.model_status = str(exc)
                self.payload = {'status': 'error', 'error': error}
            (self.output / 'vision_error.txt').write_text(error, encoding='utf-8')
        finally:
            for detector in (stone_detector, loader):
                if detector is not None:
                    detector.close()

    def draw_raw_preview(self):
        last = -1
        while not self.stop_event.is_set():
            self.raw_preview_event.wait()
            self.raw_preview_event.clear()
            with self.lock:
                frame, frame_id = self.raw, self.frame_id
            if frame is None or frame_id == last or self.stop_event.is_set():
                continue
            last = frame_id
            try:
                jpeg = jpeg_thumbnail(frame)
            except (OSError, ValueError) as exc:
                self.render_error = str(exc)
                continue
            with self.lock:
                self.raw_jpeg = jpeg

    def draw_overlay(self):
        while not self.stop_event.is_set():
            self.render_event.wait(.2)
            self.render_event.clear()
            with self.lock:
                item = self.render_pending
                self.render_pending = None
            if item is None:
                continue
            try:
                program, projector, frame, stones, loaders, timing, captured = item
                fps = 1000 / max(1, sum(timing.values()))
                annotated = program.render(frame, stones, loaders, fps, projector)
                jpeg = jpeg_thumbnail(annotated)
                with self.lock:
                    self.annotated_jpeg = jpeg
                    self.annotation_capture = captured
            except Exception as exc:
                self.render_error = str(exc)
            self.stop_event.wait(.4)

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.payload)

    def health(self):
        with self.lock:
            return {
                'camera': self.camera_status, 'models': self.model_status,
                'inference_backends': copy.deepcopy(self.inference_backends),
                'recording': self.writer is not None,
                'video': str(self.video_path) if self.video_path else None,
                'frame_id': self.frame_id, 'inference': self.payload.get('inference'),
                'capture_age_s': time.time() - self.captured if self.captured else None,
                'localization_age_s': time.time() - self.payload['capture_epoch']
                    if self.payload.get('capture_epoch') else None,
                'stone_detection_enabled': self.payload.get('stone_detection_enabled', False),
                'stone_reference_frame_id': self.payload.get('stone_reference_frame_id'),
                'render_error': self.render_error,
                'stone_count': len(self.payload.get('stones', [])),
                'loader_count': self.payload.get('loader_count'),
                'valid_position_count': sum(bool(l.get('position', {}).get('valid'))
                                            for l in self.payload.get('loaders', [])),
                'error': self.payload.get('error'),
            }

    def jpeg(self, raw=False):
        with self.lock:
            if not self.captured or time.time() - self.captured > 2:
                return None
            if raw or not self.annotated_jpeg or time.time() - self.annotation_capture > 1.2:
                return self.raw_jpeg
            return self.annotated_jpeg

    def record(self, value):
        with self.lock:
            self.record_requested = bool(value)

    def close(self):
        self.stop_event.set()
        self.raw_preview_event.set()
        with self.lock:
            source = self.source
        if source is not None:
            source.close()
        for thread in self.threads:
            thread.join(timeout=3)
def _vision_process(output,enabled,frames,commands,done,collection_start):
    import queue
    vision=LocalCameraVision(output,enabled,collection_start)
    try:
        while not done.wait(.05):
            try:
                while True:vision.record(commands.get_nowait())
            except queue.Empty:pass
            packet=(vision.snapshot(),vision.health(),vision.jpeg(True),vision.jpeg(False))
            try:frames.put_nowait(packet)
            except queue.Full:
                try:frames.get_nowait()
                except queue.Empty:pass
                try:frames.put_nowait(packet)
                except queue.Full:pass
    finally:vision.close()

class CameraVision:
    """Isolate camera/inference from the planner's Python execution lock."""
    def __init__(self,output,enabled=True):
        import multiprocessing
        ctx=multiprocessing.get_context('spawn')
        self.frames=ctx.Queue(maxsize=1);self.commands=ctx.Queue(maxsize=4);self.done=ctx.Event()
        self.lock=threading.Lock();self.stop_event=threading.Event();self.received=0.
        self.packet=({'status':'starting'}, {'camera':'starting','models':'starting','recording':False,'frame_id':0,'video':None,'loader_count':None,'error':None},None,None)
        self.collection_start=ctx.Value('d',0.)
        self.process=ctx.Process(target=_vision_process,args=(output,enabled,self.frames,self.commands,self.done,self.collection_start),daemon=True)
        self.process.start();self.reader=threading.Thread(target=self.receive,daemon=True);self.reader.start()
    def receive(self):
        import queue
        while not self.stop_event.is_set():
            try:
                packet=self.frames.get(timeout=.2)
                with self.lock:self.packet=packet;self.received=time.monotonic()
            except queue.Empty:pass
    def snapshot(self):
        with self.lock:
            if not self.process.is_alive() or (self.received and time.monotonic()-self.received>1):
                return {'status':'error','error':'视觉进程退出或通信中断'}
            if not self.collection_start.value or self.packet[0].get('collection_start') != self.collection_start.value:
                return {'status':'waiting','stones':[],'loaders':[]}
            return copy.deepcopy(self.packet[0])
    def health(self):
        with self.lock:
            result=copy.deepcopy(self.packet[1]);payload=self.packet[0]
            result['localization_age_s']=time.time()-payload['capture_epoch'] if payload.get('capture_epoch') else None
            result['process_alive']=self.process.is_alive()
            result['collection_requested']=bool(self.collection_start.value)
            result['collection_start']=self.collection_start.value
            if not self.collection_start.value or payload.get('collection_start') != self.collection_start.value:
                result.update(stone_count=0,loader_count=0,valid_position_count=0,stone_reference_frame_id=None,localization_age_s=None)
            if not self.process.is_alive():result.update(camera='error',models='error',error='视觉进程退出')
            return result
    def jpeg(self,raw=False):
        with self.lock:
            if not self.process.is_alive() or not self.received or time.monotonic()-self.received>1:return None
            return self.packet[2 if raw or self.packet[0].get('collection_start') != self.collection_start.value else 3]
    def record(self,value):
        import queue
        try:self.commands.put_nowait(bool(value))
        except queue.Full:raise RuntimeError('录像请求队列繁忙，请稍后重试')
    def close(self):
        self.done.set();self.process.join(timeout=6)
        if self.process.is_alive():self.process.terminate();self.process.join(timeout=2)
        self.stop_event.set();self.reader.join(timeout=1)
        self.frames.close();self.commands.close()




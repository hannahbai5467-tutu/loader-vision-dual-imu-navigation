"""Optional Hailo acceleration with per-model, same-frame CPU fallback.

The compiled neural network runs on Hailo. Its original ONNX decoding tail
runs on CPU, preserving the custom class/keypoint contract exactly.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import sys
from pathlib import Path
import threading
import time

import numpy as np

_device = None
_device_lock = threading.Lock()
_groups = {}
_users = 0
_port_lock = None


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _release_device():
    global _device, _port_lock
    device, _device = _device, None
    _groups.clear()
    try:
        if device is not None:
            device.release()
    finally:
        if _port_lock is not None:
            _port_lock.close()
            _port_lock = None


atexit.register(_release_device)


def _acquire_group(hp, hef, key):
    global _device, _users, _port_lock
    with _device_lock:
        try:
            if _device is None:
                guard = Path('/run/loader-hailo-recovery/port.lock')
                if guard.exists():
                    import fcntl
                    _port_lock = guard.open('rb')
                    fcntl.flock(_port_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                params = hp.VDevice.create_params()
                params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.ROUND_ROBIN
                _device = hp.VDevice(params)
            if key not in _groups:
                groups = _device.configure(hef, hp.ConfigureParams.create_from_hef(
                    hef, interface=hp.HailoStreamInterface.PCIe))
                if len(groups) != 1:
                    raise ValueError('Expected one Hailo network group per model')
                _groups[key] = groups[0]
            _users += 1
            return _groups[key]
        except Exception:
            if not _users:
                _release_device()
            raise


class HailoBackend:
    def __init__(self, model_path, task):
        self.pipeline = None
        self.context = None
        self.owns_group = False
        model_path = Path(model_path)
        manifest_path = model_path.with_suffix('.hailo.json')
        if not manifest_path.is_file():
            raise FileNotFoundError(f'No compiled Hailo model: {manifest_path.name}')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['schema_version'] != 1 or manifest['task'] != task:
            raise ValueError('Hailo manifest schema/task mismatch')
        if manifest['source_sha256'] != sha256(model_path):
            raise ValueError('Hailo model was compiled from a different ONNX model')
        base = manifest_path.parent
        hef_path = base / manifest['hef']
        tail_path = base / manifest['postprocess']
        for path, key in ((hef_path, 'hef_sha256'), (tail_path, 'postprocess_sha256')):
            if sha256(path) != manifest[key]:
                raise ValueError(f'Compiled artifact checksum mismatch: {path.name}')
        try:
            import hailo_platform as hp
        except ModuleNotFoundError as exc:
            if exc.name != 'hailo_platform':
                raise
            # Debian's Hailo binding is installed by apt, outside stone_env.
            system_packages = '/usr/lib/python3/dist-packages'
            if Path(system_packages).is_dir() and system_packages not in sys.path:
                sys.path.append(system_packages)
            import hailo_platform as hp
        import onnxruntime as ort
        self.hp = hp
        self.hef = hp.HEF(str(hef_path))
        inputs = self.hef.get_input_vstream_infos()
        if len(inputs) != 1 or tuple(inputs[0].shape) != (640, 640, 3):
            raise ValueError('Hailo input must be 640x640 RGB')
        self.input_name = inputs[0].name
        self.outputs = manifest['outputs']
        available = {x.name: tuple(x.shape) for x in self.hef.get_output_vstream_infos()}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.tail = ort.InferenceSession(str(tail_path), options, providers=['CPUExecutionProvider'])
        if set(self.outputs) != {x.name for x in self.tail.get_inputs()}:
            raise ValueError('Hailo output mapping does not match the ONNX decoding tail')
        for item in self.outputs.values():
            if item['hailo_name'] not in available:
                raise ValueError('HEF output missing from manifest')
            if item['layout'] != 'NHWC_to_NCHW':
                raise ValueError('Unsupported Hailo output layout')
        self.output_names = manifest['original_outputs']
        group = _acquire_group(hp, self.hef, manifest['hef_sha256'])
        self.owns_group = True
        try:
            inp = hp.InputVStreamParams.make_from_network_group(
                group, quantized=False, format_type=hp.FormatType.FLOAT32, timeout_ms=1000)
            out = hp.OutputVStreamParams.make_from_network_group(
                group, quantized=False, format_type=hp.FormatType.FLOAT32, timeout_ms=1000)
            self.context = hp.InferVStreams(group, inp, out)
            self.pipeline = self.context.__enter__()
        except Exception:
            self.close()
            raise
        self.description = {'hef': str(hef_path), 'hef_sha256': manifest['hef_sha256'],
                            'architecture': manifest['architecture']}

    def run(self, tensor):
        # ONNX letterboxing has already normalized RGB to [0,1]. The compiler
        # uses exactly this domain; FLOAT32 streams perform Hailo quantization.
        images = np.ascontiguousarray(tensor.transpose(0, 2, 3, 1), dtype=np.float32)
        values = self.pipeline.infer({self.input_name: images})
        feeds = {}
        for name, item in self.outputs.items():
            value = np.asarray(values[item['hailo_name']], dtype=np.float32)
            if value.ndim != 4:
                raise ValueError(f'Unexpected Hailo tensor rank: {name}: {value.shape}')
            feeds[name] = np.ascontiguousarray(value.transpose(0, 3, 1, 2))
        return self.tail.run(self.output_names, feeds)

    def close(self):
        global _users
        context, self.context, self.pipeline = self.context, None, None
        if context is not None:
            try:
                context.__exit__(None, None, None)
            except Exception:
                pass
        if self.owns_group:
            with _device_lock:
                self.owns_group = False
                _users -= 1
                if _users == 0:
                    _release_device()


class AutoDetector:
    def __init__(self, path, task, cpu_factory, backend_factory=HailoBackend):
        self.cpu = cpu_factory(path, task)
        self.names, self.task, self.path = self.cpu.names, task, Path(path)
        self._cpu_infer = self.cpu.infer_tensor
        self.accelerator = None
        self._factory = backend_factory
        self._retry_lock = threading.Lock()
        self._retrying = self._closed = False
        self._candidate = None
        self._next_try = float('inf')
        requested = os.environ.get('LOADER_INFERENCE_BACKEND', 'auto').strip().lower()
        self.status = {'requested': requested, 'active': 'cpu', 'model': self.path.name,
                       'source_sha256': sha256(self.path), 'fallback_reason': None}
        if requested == 'cpu':
            self.status['fallback_reason'] = 'CPU explicitly selected'
        else:
            try:
                if requested not in ('auto', 'hailo'):
                    raise ValueError(f'Unknown backend {requested!r}; using CPU')
                self.accelerator = self._open_checked()
                self.status.update(active='hailo', **self.accelerator.description)
            except Exception as exc:
                self._fallback(exc)
        self.cpu.infer_tensor = self.infer_tensor
        print('inference_backend ' + json.dumps(self.status, ensure_ascii=False), flush=True)

    def _validate(self, values):
        specs = self.cpu.session.get_outputs()
        if len(values) != len(specs):
            raise ValueError('NPU output count differs from the original ONNX model')
        for value, spec in zip(values, specs):
            array = np.asarray(value)
            if array.ndim != len(spec.shape) or any(
                    isinstance(size, int) and array.shape[i] != size
                    for i, size in enumerate(spec.shape)):
                raise ValueError(f'NPU output shape mismatch: {array.shape} vs {spec.shape}')
            if not np.isfinite(array).all():
                raise ValueError('NPU returned non-finite values')

    def _fallback(self, exc):
        if self.accelerator is not None:
            old, self.accelerator = self.accelerator, None
            try:
                old.close()
            except Exception as release_error:
                print(f'Hailo release {self.task}: {release_error}', flush=True)
        self.status.update(active='cpu', fallback_reason=f'{type(exc).__name__}: {exc}')
        if self.status['requested'] in ('auto', 'hailo'):
            self._next_try = time.monotonic() + 30

    def _open_checked(self):
        candidate = self._factory(self.path, self.task)
        try:
            self._validate(candidate.run(np.zeros((1, 3, 640, 640), np.float32)))
        except Exception:
            candidate.close()
            raise
        return candidate

    def _retry(self):
        candidate = None
        try:
            candidate = self._open_checked()
        except Exception as exc:
            print(f'Hailo recovery {self.task}: {exc}', flush=True)
        finally:
            with self._retry_lock:
                self._next_try = time.monotonic() + 30
                self._retrying = False
                if not self._closed:
                    self._candidate, candidate = candidate, None
            if candidate is not None:
                candidate.close()

    def poll_recovery(self):
        if self.accelerator is not None or self._closed:
            return
        with self._retry_lock:
            if self._candidate is not None:
                self.accelerator, self._candidate = self._candidate, None
                self.status.update(active='hailo', fallback_reason=None, **self.accelerator.description)
                print('inference_backend ' + json.dumps(self.status), flush=True)
            elif not self._retrying and time.monotonic() >= self._next_try:
                self._next_try = time.monotonic() + 30
                if self._factory is HailoBackend and not Path('/dev/hailo0').exists():
                    return
                self._retrying = True
                threading.Thread(target=self._retry, name='Hailo recovery', daemon=True).start()

    def infer_tensor(self, tensor):
        if self.accelerator is not None:
            try:
                result = self.accelerator.run(tensor)
                self._validate(result)
                return result
            except Exception as exc:
                self._fallback(exc)
                print('inference_backend ' + json.dumps(self.status, ensure_ascii=False), flush=True)
        return self._cpu_infer(tensor)

    def detect(self, *args, **kwargs):
        return self.cpu.detect(*args, **kwargs)

    def close(self):
        with self._retry_lock:
            self._closed = True
            candidate, self._candidate = self._candidate, None
        if candidate is not None:
            candidate.close()
        accelerator, self.accelerator = self.accelerator, None
        if accelerator is not None:
            try:
                accelerator.close()
            except Exception:
                pass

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

import numpy as np

_device = None
_device_lock = threading.Lock()


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _shared_device(hp):
    global _device
    with _device_lock:
        if _device is None:
            params = hp.VDevice.create_params()
            params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.ROUND_ROBIN
            _device = hp.VDevice(params)
            atexit.register(_device.release)
        return _device


class HailoBackend:
    def __init__(self, model_path, task):
        self.pipeline = None
        self.context = None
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
        self.tail = ort.InferenceSession(str(tail_path), providers=['CPUExecutionProvider'])
        if set(self.outputs) != {x.name for x in self.tail.get_inputs()}:
            raise ValueError('Hailo output mapping does not match the ONNX decoding tail')
        for item in self.outputs.values():
            if item['hailo_name'] not in available:
                raise ValueError('HEF output missing from manifest')
            if item['layout'] != 'NHWC_to_NCHW':
                raise ValueError('Unsupported Hailo output layout')
        self.output_names = manifest['original_outputs']
        device = _shared_device(hp)
        groups = device.configure(self.hef, hp.ConfigureParams.create_from_hef(
            self.hef, interface=hp.HailoStreamInterface.PCIe))
        if len(groups) != 1:
            raise ValueError('Expected one Hailo network group per model')
        group = groups[0]
        # Both models share the scheduler; no exclusive activation context.
        inp = hp.InputVStreamParams.make_from_network_group(
            group, quantized=False, format_type=hp.FormatType.FLOAT32, timeout_ms=1000)
        out = hp.OutputVStreamParams.make_from_network_group(
            group, quantized=False, format_type=hp.FormatType.FLOAT32, timeout_ms=1000)
        self.context = hp.InferVStreams(group, inp, out)
        try:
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
        context, self.context, self.pipeline = self.context, None, None
        if context is not None:
            try:
                context.__exit__(None, None, None)
            except Exception:
                pass


class AutoDetector:
    def __init__(self, path, task, cpu_factory, backend_factory=HailoBackend):
        self.cpu = cpu_factory(path, task)
        self.names, self.task, self.path = self.cpu.names, task, Path(path)
        self._cpu_infer = self.cpu.infer_tensor
        self.accelerator = None
        requested = os.environ.get('LOADER_INFERENCE_BACKEND', 'auto').strip().lower()
        self.status = {'requested': requested, 'active': 'cpu', 'model': self.path.name,
                       'source_sha256': sha256(self.path), 'fallback_reason': None}
        if requested == 'cpu':
            self.status['fallback_reason'] = 'CPU explicitly selected'
        else:
            try:
                if requested not in ('auto', 'hailo'):
                    raise ValueError(f'Unknown backend {requested!r}; using CPU')
                self.accelerator = backend_factory(self.path, task)
                result = self.accelerator.run(np.zeros((1, 3, 640, 640), np.float32))
                self._validate(result)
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
        self.close()
        self.status.update(active='cpu', fallback_reason=f'{type(exc).__name__}: {exc}')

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
        accelerator, self.accelerator = self.accelerator, None
        if accelerator is not None:
            try:
                accelerator.close()
            except Exception:
                pass

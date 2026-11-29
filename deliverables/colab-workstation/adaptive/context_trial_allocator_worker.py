"""Record allocator statistics inside the G4 vLLM worker."""
import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time
from pathlib import Path

_CONFIG = os.environ.get("GEMINICOLAB_ALLOCATOR_TRACE_DIR")
_TARGETS = {
    "vllm.v1.worker.gpu_worker",
    "vllm.model_executor.model_loader.base_loader",
}
_ACTIVE = None


class _Recorder:
    def __init__(self, device):
        import torch
        self.torch = torch
        self.device = device
        self.pid = os.getpid()
        self.phase = "load_weights"
        self.lock = threading.Lock()
        self.output = (Path(_CONFIG) / f"allocator-worker-{self.pid}.jsonl").open("xb", buffering=0)
        self.thread = threading.Thread(target=self._sample, name="g4-allocator-telemetry", daemon=True)

    def write(self, event, **fields):
        row = {"event": event, "unix_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
               "pid": self.pid, "phase": self.phase, **fields}
        self.output.write((json.dumps(row, separators=(",", ":")) + "\n").encode())

    def measure(self, event="sample", **fields):
        stats = self.torch.cuda.memory_stats(self.device)
        self.write(
            event, allocated_bytes=stats["allocated_bytes.all.current"],
            reserved_bytes=stats["reserved_bytes.all.current"],
            allocated_peak_bytes=stats["allocated_bytes.all.peak"],
            reserved_peak_bytes=stats["reserved_bytes.all.peak"],
            inactive_split_bytes=stats["inactive_split_bytes.all.current"],
            **fields,
        )

    def mark(self, phase, event, **fields):
        with self.lock:
            self.phase = phase
            self.measure(event, **fields)

    def _sample(self):
        deadline = time.monotonic() + 450
        try:
            stop = Path(_CONFIG) / "stop-telemetry"
            while time.monotonic() < deadline and not stop.exists():
                with self.lock:
                    self.measure()
                time.sleep(0.10)
            with self.lock:
                self.measure("sampling_complete" if stop.exists() else "sampling_timed_out")
                self.output.close()
        except Exception as exc:
            with self.lock:
                self.write("sampling_error", error_type=type(exc).__name__)
                self.output.close()


def _worker_wrapper(original):
    @functools.wraps(original)
    def load_model(worker, *args, **kwargs):
        global _ACTIVE
        if _ACTIVE is not None:
            raise RuntimeError("Unexpected second instrumented model load")
        recorder = _Recorder(worker.device)
        _ACTIVE = recorder
        recorder.mark("load_weights", "model_load_begin")
        recorder.thread.start()
        try:
            result = original(worker, *args, **kwargs)
        except BaseException as exc:
            recorder.mark("load_failed", "model_load_error", error_type=type(exc).__name__)
            raise
        recorder.mark("peaks_after_load", "model_load_end")
        return result
    return load_model


def _repack_wrapper(original):
    @functools.wraps(original)
    def process_weights(*args, **kwargs):
        recorder = _ACTIVE
        if recorder is None:
            return original(*args, **kwargs)
        settings = recorder.torch.cuda.memory._snapshot()["allocator_settings"]
        effective = settings["expandable_segments"]
        recorder.mark(
            "weight_postprocessing", "repack_begin", expandable_segments=effective,
            allocator_backend=recorder.torch.cuda.memory.get_allocator_backend(),
        )
        if effective is not True:
            raise RuntimeError("Expandable segments were not active during the weight conversion")
        try:
            return original(*args, **kwargs)
        finally:
            recorder.mark("weight_postprocessing", "repack_end")
    return process_weights


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        if module.__name__ == "vllm.v1.worker.gpu_worker":
            module.Worker.load_model = _worker_wrapper(module.Worker.load_model)
        else:
            module.process_weights_after_loading = _repack_wrapper(module.process_weights_after_loading)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in _TARGETS:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
            return spec
        return None


if _CONFIG and os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True":
    sys.meta_path.insert(0, _Finder())

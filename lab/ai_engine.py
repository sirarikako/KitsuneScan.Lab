from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile
import queue
import threading
import time
from collections import deque
from contextlib import contextmanager

import psutil

import numpy as np
from PIL import Image

from .ai_config import ROOT, SOURCE, WEIGHT, MANIFEST, REVISION
from .engines import ErasureResult, validate_image
from .lifecycle import kill_worker_tree

_worker_lock = threading.Lock()
_active_workers = {}
_stopping = False


@dataclass(frozen=True)
class StraidrEngine:
    threshold: float = 0.5
    mode: str = "masked"
    tile: int = 512
    name: str = "straidr"

    def __post_init__(self):
        if not 0 <= self.threshold <= 1 or self.mode not in ("masked", "full") or self.tile not in (256, 512):
            raise ValueError("Invalid AI options")

    def python(self):
        executable = ROOT / ".venv-ai" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not all(p.exists() for p in (executable, SOURCE, WEIGHT, MANIFEST)):
            raise RuntimeError("AI 未安装，请先运行 setup_ai.bat 或 python setup_ai.py")
        return executable

    def metadata(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        return {"engine": self.name, "threshold": self.threshold, "mode": self.mode,
                "tile": self.tile, "halo": 64, "revision": REVISION,
                "weight_sha256": manifest["weight_sha256"], "device": "cpu"}

    def run(self, image):
        return self.run_with_progress(image, None)

    def run_with_progress(self, image, progress):
        validate_image(image)
        python = self.python()
        with tempfile.TemporaryDirectory(prefix="kitsunescan-ai-") as temp:
            source, output, mask = (Path(temp) / name for name in ("input.png", "output.png", "mask.png"))
            Image.fromarray(image).save(source)
            command = [str(python), "-u", str(ROOT / "ai_worker.py"), "--input", str(source),
                       "--output", str(output), "--mask", str(mask), "--threshold", str(self.threshold),
                       "--mode", self.mode, "--tile", str(self.tile)]
            run_worker(command, progress)
            with Image.open(output) as out, Image.open(mask) as m:
                return ErasureResult(np.array(out.convert("RGB")), np.array(m.convert("L")))


def run_worker(command, progress=None, timeout=1800):
    """Stream real worker events, keep diagnostic output, enforce the existing timeout."""
    messages = queue.Queue()
    tail = deque(maxlen=40)
    prefix = "KITSUNESCAN_PROGRESS "
    deadline = time.monotonic() + timeout
    with managed_worker(command) as process:
        def read_lines():
            try:
                for line in process.stdout:
                    messages.put(line)
            finally:
                messages.put(None)

        reader = threading.Thread(target=read_lines, daemon=True)
        reader.start()
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    line = messages.get(timeout=min(remaining, 0.25))
                except queue.Empty:
                    continue
                if line is None:
                    break
                if line.startswith(prefix):
                    event = json.loads(line[len(prefix):])
                    if progress:
                        progress(event["stage"], event["done"], event["total"])
                else:
                    tail.append(line)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            if process.wait(timeout=remaining):
                raise RuntimeError("AI inference failed: " + "".join(tail)[-3000:])
        finally:
            try:
                stop_worker(process)
            finally:
                reader.join(timeout=2)



def stop_worker(process):
    # Popen owns the process handle; psutil additionally covers venv children.
    with _worker_lock:
        identity = _active_workers.get(process)
        if process.poll() is None:
            kill_worker_tree(identity)
            if process.poll() is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
    process.wait(timeout=5)


@contextmanager
def managed_worker(command):
    with _worker_lock:
        if _stopping:
            raise RuntimeError("Application is shutting down")
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace",
                                   bufsize=1)
        try:
            identity = psutil.Process(process.pid)
        except psutil.NoSuchProcess:
            identity = None
        _active_workers[process] = identity
    try:
        yield process
    finally:
        try:
            stop_worker(process)
        finally:
            with _worker_lock:
                _active_workers.pop(process, None)
            process.stdout.close()


def stop_active_workers():
    global _stopping
    with _worker_lock:
        _stopping = True
        active = list(_active_workers)
    for process in active:
        try:
            stop_worker(process)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Could not stop AI worker {process.pid}: {exc}", flush=True)

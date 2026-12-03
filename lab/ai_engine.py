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

import numpy as np
from PIL import Image

from .ai_config import ROOT, SOURCE, WEIGHT, MANIFEST, REVISION
from .engines import ErasureResult, validate_image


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
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace",
                          bufsize=1) as process:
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
            if process.poll() is None:
                process.kill()
                process.wait()
            reader.join(timeout=2)

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import tempfile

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
        validate_image(image)
        python = self.python()
        with tempfile.TemporaryDirectory(prefix="kitsunescan-ai-") as temp:
            source, output, mask = (Path(temp) / name for name in ("input.png", "output.png", "mask.png"))
            Image.fromarray(image).save(source)
            command = [str(python), str(ROOT / "ai_worker.py"), "--input", str(source),
                       "--output", str(output), "--mask", str(mask), "--threshold", str(self.threshold),
                       "--mode", self.mode, "--tile", str(self.tile)]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=1800)
            if completed.returncode:
                raise RuntimeError("AI inference failed: " + (completed.stderr or completed.stdout)[-3000:])
            with Image.open(output) as out, Image.open(mask) as m:
                return ErasureResult(np.array(out.convert("RGB")), np.array(m.convert("L")))

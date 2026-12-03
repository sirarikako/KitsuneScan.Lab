import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version

from .engines import Engine, difference_mask, run_pipeline
from dataclasses import asdict

MAX_PIXELS = 40_000_000
MAX_FILES = 20


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Image exceeds 40 million pixels")
        if source.format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("Unsupported image format")
        source = ImageOps.exif_transpose(source)
        rgba = source.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        return np.array(Image.alpha_composite(white, rgba).convert("RGB"))


def run_batch(paths: list[Path], engine: Engine, root: Path, progress=None) -> tuple[Path, list[dict], Path]:
    if not 1 <= len(paths) <= MAX_FILES:
        raise ValueError("Choose 1–20 images")
    root.mkdir(parents=True, exist_ok=True)
    folder = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    folder.mkdir()
    rows = []
    for i, path in enumerate(paths, 1):
        page = folder / f"page-{i:03d}"
        def notify(stage, done=0, total=0):
            if progress:
                progress(i, len(paths), stage, done, total)

        try:
            notify("reading")
            image = load_image(path)
            started = time.perf_counter()
            notify("processing")
            result = run_pipeline(image, [engine], notify if progress else None)
            elapsed = time.perf_counter() - started
            notify("exporting")
            changed = difference_mask(image, result.image)
            page.mkdir()
            for name, array in (("original", image), ("result", result.image), ("mask", result.mask), ("changed", changed)):
                Image.fromarray(array).save(page / f"{name}.png")
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            info = {
                "page": page.name, "source_name": path.name, "source_sha256": digest,
                "engine": engine.name, "parameters": json.loads(json.dumps(engine.metadata() if hasattr(engine, "metadata") else asdict(engine), allow_nan=False)),
                "width": image.shape[1], "height": image.shape[0],
                "seconds": round(elapsed, 6), "mask_pixels": int(np.count_nonzero(result.mask)),
                "changed_pixels": int(np.count_nonzero(changed)), "opencv": cv2.__version__,
                "numpy": np.__version__, "pillow": pillow_version, "status": "ok",
            }
            (page / "metadata.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            if page.exists():
                shutil.rmtree(page)
            info = {"page": page.name, "source_name": path.name, "status": "error", "error": str(exc)}
        rows.append(info)
        notify("page_done" if info["status"] == "ok" else "page_error")
    if progress:
        progress(len(paths), len(paths), "archive", 0, 0)
    (folder / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = Path(shutil.make_archive(str(folder), "zip", root_dir=folder))
    if progress:
        progress(len(paths), len(paths), "complete", 0, 0)
    return folder, rows, archive


def preview(page: Path, x: float, y: float, zoom: float, mask_kind: str):
    if mask_kind not in {"mask", "changed"}:
        raise ValueError("Unknown mask")
    images = []
    for name in ("original", "result", mask_kind):
        with Image.open(page / f"{name}.png") as source:
            width, height = source.size
            cw, ch = max(1, round(width / zoom)), max(1, round(height / zoom))
            left = max(0, min(width - cw, round(x / 100 * width - cw / 2)))
            top = max(0, min(height - ch, round(y / 100 * height - ch / 2)))
            cropped = source.crop((left, top, left + cw, top + ch))
            cropped.thumbnail((1600, 1600), Image.Resampling.LANCZOS if name != mask_kind else Image.Resampling.NEAREST)
            images.append(cropped.copy())
    return tuple(images)

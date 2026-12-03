from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class ErasureResult:
    image: np.ndarray
    mask: np.ndarray
    performance: dict | None = None
    diagnostics: dict | None = None


class Engine(Protocol):
    name: str

    def run(self, image: np.ndarray) -> ErasureResult: ...


def validate_image(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("Expected nonempty uint8 RGB image")


@dataclass(frozen=True)
class ColorEngine:
    colors: tuple[str, ...] = ("red", "blue")
    strength: int = 50
    dilation: int = 0
    name: str = "opencv-color"

    def __post_init__(self):
        if not set(self.colors) <= {"red", "blue"}:
            raise ValueError("Unsupported color")
        if not 0 <= self.strength <= 100 or not 0 <= self.dilation <= 3:
            raise ValueError("Invalid strength or dilation")

    def run(self, image: np.ndarray) -> ErasureResult:
        validate_image(image)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        # Strength broadens the hue and saturation ranges, not the inpaint radius.
        spread = round(7 * self.strength / 100)
        sat_min = round(145 - 100 * self.strength / 100)
        val_min = round(60 - 35 * self.strength / 100)
        eligible = (s >= sat_min) & (v >= val_min)
        selected = np.zeros(h.shape, dtype=bool)
        if "red" in self.colors:
            selected |= (h <= 5 + spread) | (h >= 175 - spread)
        if "blue" in self.colors:
            selected |= (h >= 105 - spread) & (h <= 125 + spread)
        mask = ((selected & eligible).astype(np.uint8) * 255)
        if self.dilation:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.dilation + 1,) * 2)
            mask = cv2.dilate(mask, kernel)
        if not mask.any():
            return ErasureResult(image.copy(), mask)
        if mask.all():
            raise ValueError("Mask covers entire image; reduce strength or dilation")
        # Telea estimates a local background. Do not modify any pixel outside the mask.
        repaired = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
        output = image.copy()
        output[mask != 0] = repaired[mask != 0]
        return ErasureResult(output, mask)


def run_pipeline(image: np.ndarray, engines: list[Engine], progress=None, cancel=None) -> ErasureResult:
    validate_image(image)
    current = image.copy()
    combined = np.zeros(image.shape[:2], dtype=np.uint8)
    performance = None
    diagnostics = None
    for engine in engines:
        if hasattr(engine, "run_with_progress") and (progress is not None or cancel is not None):
            result = engine.run_with_progress(current, progress, cancel=cancel)
        else:
            result = engine.run(current)
        validate_image(result.image)
        if result.image.shape != image.shape or result.mask.shape != combined.shape or result.mask.dtype != np.uint8:
            raise ValueError(f"{engine.name}: invalid result dimensions or mask")
        combined = np.maximum(combined, (result.mask != 0).astype(np.uint8) * 255)
        current = result.image
        performance = result.performance
        diagnostics = result.diagnostics
    return ErasureResult(current, combined, performance, diagnostics)


def difference_mask(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return np.any(before != after, axis=2).astype(np.uint8) * 255

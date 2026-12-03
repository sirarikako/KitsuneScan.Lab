from pathlib import Path
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from lab.engines import ColorEngine, difference_mask, run_pipeline
from lab.experiment import load_image, preview, run_batch


def sample():
    image = np.full((100, 180, 3), 255, dtype=np.uint8)
    image[10:20, 10:160] = 0
    image[35:40, 20:80] = [255, 0, 0]
    image[55:60, 40:140] = [0, 0, 255]
    return image


def test_color_and_preservation():
    image = sample()
    result = ColorEngine().run(image)
    assert result.image.shape == image.shape
    assert np.all(result.mask[35:40, 20:80] == 255)
    assert np.all(result.mask[55:60, 40:140] == 255)
    assert np.all(result.image[35:40, 20:80] >= 245)
    assert np.all(result.image[55:60, 40:140] >= 245)
    assert np.array_equal(result.image[result.mask == 0], image[result.mask == 0])
    assert np.all(result.image[10:20, 10:160] == 0)


def test_red_only():
    image = sample()
    result = ColorEngine(("red",)).run(image)
    assert not result.mask[55:60].any()
    assert np.array_equal(result.image[55:60], image[55:60])


def test_clean_identity():
    image = sample()
    image[30:] = 255
    result = ColorEngine().run(image)
    assert not result.mask.any()
    assert np.array_equal(result.image, image)


def test_pipeline_and_difference():
    image = sample()
    result = run_pipeline(image, [ColorEngine(("red",)), ColorEngine(("blue",))])
    assert np.array_equal(result.mask, ColorEngine().run(image).mask)
    assert not difference_mask(image, result.image)[result.mask == 0].any()


def test_boundary():
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    image[:3, :5] = [255, 0, 0]
    result = ColorEngine(dilation=1).run(image)
    assert result.mask[0, 0] == 255
    assert result.image.shape == image.shape
    assert np.array_equal(result.image[result.mask == 0], image[result.mask == 0])


def test_full_mask_rejected():
    image = np.full((10, 10, 3), [255, 0, 0], dtype=np.uint8)
    with pytest.raises(ValueError):
        ColorEngine().run(image)


def test_batch_and_preview(tmp_path: Path):
    path = tmp_path / "中文_日本語.png"
    Image.fromarray(sample()).save(path)
    before = path.read_bytes()
    invalid = tmp_path / "bad.png"
    invalid.write_text("bad")
    folder, rows, archive = run_batch([path, invalid, path], ColorEngine(), tmp_path / "results")
    assert [r["status"] for r in rows] == ["ok", "error", "ok"]
    assert path.read_bytes() == before
    assert rows[0]["source_sha256"] == rows[2]["source_sha256"]
    assert json.loads((folder / "summary.json").read_text(encoding="utf-8")) == rows
    assert load_image(folder / "page-001" / "result.png").shape == sample().shape
    with zipfile.ZipFile(archive) as z:
        assert "page-001/result.png" in z.namelist()
        assert "page-003/changed.png" in z.namelist()
    images = preview(folder / "page-001", 50, 50, 2, "changed")
    assert [i.size for i in images] == [(90, 50)] * 3


def test_alpha_white(tmp_path):
    path = tmp_path / "transparent.png"
    Image.new("RGBA", (3, 3), (0, 0, 0, 0)).save(path)
    assert (load_image(path) == 255).all()


def test_ui_builds():
    from app import build_app
    assert build_app() is not None

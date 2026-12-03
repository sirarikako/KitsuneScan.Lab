import json
from dataclasses import dataclass
import zipfile

import numpy as np
import pytest
from PIL import Image

from ai_worker import tiled_predict
from lab.preprocess import METHODS, preprocess, resize_for_processing
from lab.recompose import preview_cached, export_cached
from lab.engines import ErasureResult
from lab.experiment import run_batch


@pytest.mark.parametrize("method", METHODS)
def test_preprocess_preserves_geometry_and_source(method):
    image = np.broadcast_to(np.linspace(80, 210, 201, dtype=np.uint8)[None, :, None], (133, 201, 3)).copy()
    image[50:53, 20:180] = 0
    before = image.copy()
    result = preprocess(image, method)
    assert result.shape == image.shape and result.dtype == np.uint8
    assert np.array_equal(image, before)
    if method in ("otsu", "adaptive", "sauvola"):
        assert set(np.unique(result)) <= {0, 255}
    assert np.all(result[51, 100] < 32)
    assert resize_for_processing(image, 120).shape == (79, 120, 3)


@pytest.mark.parametrize("tile", [256, 512, 768, 1024])
def test_blend_identity_and_progress(tile):
    image = np.arange(301 * 619 * 3, dtype=np.uint8).reshape(301, 619, 3)
    events = []
    restored, score = tiled_predict(image, lambda p: (p.copy(), p[:, :, 0].astype(np.float32) / 255),
                                    tile, 64, lambda *e: events.append(e), "reflect", "blend")
    assert np.array_equal(restored, image)
    assert np.allclose(score, image[:, :, 0] / 255, atol=1e-6)
    step = tile - 128
    total = ((301 + step - 1) // step) * ((619 + step - 1) // step)
    assert events == [("tiles", i, total) for i in range(total + 1)]


def test_blending_smooths_tile_boundary():
    image = np.zeros((60, 256, 3), np.uint8)
    def run(stitch):
        count = 0
        def predict(p):
            nonlocal count
            value = count * 100
            count += 1
            return np.full_like(p, value), np.full(p.shape[:2], value / 255, np.float32)
        return tiled_predict(image, predict, 256, 64, stitch=stitch)[0]
    cropped, blended = run("crop"), run("blend")
    assert np.max(np.abs(np.diff(cropped[30, :, 0].astype(int)))) == 100
    assert np.max(np.abs(np.diff(blended[30, :, 0].astype(int)))) < 10
    assert blended[30, 0, 0] == 0 and blended[30, -1, 0] == 100


def test_cached_recomposition_exports_without_overwrite(tmp_path):
    source = tmp_path / "old" / "page-001"
    source.mkdir(parents=True)
    original = np.full((12, 16, 3), 100, np.uint8)
    raw = np.full_like(original, 240)
    score = np.zeros((12, 16), np.float32)
    score[4, 5] = 0.8
    score[5, 6] = 0.3
    for name, array in (("original", original), ("ai_raw", raw), ("result", raw)):
        Image.fromarray(array).save(source / f"{name}.png")
    np.save(source / "score.npy", score)
    meta = {"page": "page-001", "parameters": {"mask_semantics": "handwriting_mean_direct_v2",
            "threshold": 0.5, "mode": "full"}, "seconds": 15, "status": "ok"}
    (source / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    result, mask = preview_cached(source, 0.7, "masked")
    assert np.count_nonzero(np.array(mask)) == 1
    assert np.all(np.array(result)[4, 5] == 240)
    assert np.all(np.array(result)[5, 6] == 100)
    archive = export_cached(source, tmp_path / "results", 0.2, "masked")
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    with zipfile.ZipFile(archive) as z:
        row = json.loads(z.read("summary.json"))[0]
        assert row["recomposed_without_inference"]
        assert row["mask_pixels"] == 2
        assert row["original_inference_seconds"] == 15
        assert row["parameters"]["threshold"] == 0.2
        assert z.testzip() is None


def test_batch_comparison_records_each_engine(tmp_path):
    @dataclass
    class Engine:
        preprocessing: str
        name: str = "test"
        def run(self, image):
            return ErasureResult(image.copy(), np.zeros(image.shape[:2], np.uint8))
    path = tmp_path / "sample.png"
    Image.new("RGB", (20, 15), "white").save(path)
    engines = [Engine("none"), Engine("otsu")]
    folder, rows, archive = run_batch([path, path], engines[0], tmp_path / "results",
                                     comparison_engines=engines)
    assert [r["parameters"]["preprocessing"] for r in rows] == ["none", "otsu"]
    assert all(r["status"] == "ok" for r in rows)
    assert (folder / "page-002/result.png").is_file()


def test_preprocessing_ui_preview(tmp_path):
    from app import preview_input
    path = tmp_path / "test.png"
    Image.new("RGB", (30, 20), "gray").save(path)
    assert preview_input([], 0, "none", 51, 10, 0.2) is None
    result = preview_input([str(path)], 0, "otsu", 51, 10, 0.2)
    assert result.size == (30, 20)
    assert set(np.unique(np.array(result))) <= {0, 255}

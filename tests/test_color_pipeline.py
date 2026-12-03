import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from lab.engines import ColorEngine
from lab.recompose import preview_cached, export_cached


def sample():
    image = np.full((120, 200, 3), 180, np.uint8)
    image[15:18, 20:170] = (45, 45, 45)
    image[45:48, 20:170] = (165, 150, 150)
    image[75:78, 20:170] = (145, 148, 165)
    return image


@pytest.mark.parametrize("method", ["rgb", "lab", "local", "combined"])
def test_faint_red_and_blue(method):
    image = sample()
    before = image.copy()
    assert not ColorEngine(method="hsv").detect(image).any()
    result = ColorEngine(method=method).run(image)
    assert result.mask[46, 100] == 255
    assert result.mask[76, 100] == 255
    assert not result.mask[15:18].any()
    assert np.array_equal(result.image[result.mask == 0], image[result.mask == 0])
    assert np.array_equal(image, before)


def test_combined_rejects_uniform_paper_tint_and_gray():
    tinted = np.full((90, 110, 3), (190, 175, 175), np.uint8)
    tinted[20:23, 15:90] = (40, 40, 40)
    assert not ColorEngine(method="combined").detect(tinted).any()
    assert not ColorEngine(method="combined", strength=100).detect(
        np.repeat(np.arange(100, 200, dtype=np.uint8)[None, :, None], 3, axis=2)
    ).any()


def test_color_selection_and_overbroad_mask_guard():
    mask = ColorEngine(colors=("red",), method="combined").detect(sample())
    assert mask[46, 100] and not mask[76, 100]
    with pytest.raises(ValueError, match="too much"):
        ColorEngine(method="rgb").run(np.full((30, 30, 3), (180, 120, 120), np.uint8))


def test_cached_combination_does_not_restore_erased_color(tmp_path):
    page = tmp_path / "old" / "page-001"
    page.mkdir(parents=True)
    original = np.full((12, 16, 3), 100, np.uint8)
    original[2, 2] = (180, 150, 150)
    color = original.copy()
    color[2, 2] = 100
    color_mask = np.zeros((12, 16), np.uint8)
    color_mask[2, 2] = 255
    raw = np.full_like(original, 240)
    score = np.zeros((12, 16), np.float32)
    score[4, 5] = 0.9
    for name, arr in (("original", original), ("color_result", color), ("color_mask", color_mask), ("ai_raw", raw)):
        Image.fromarray(arr).save(page / f"{name}.png")
    np.save(page / "score.npy", score)
    meta = {"parameters": {"mask_semantics": "handwriting_mean_direct_v2", "color_preerase": {"method": "combined"}},
            "status": "ok", "seconds": 12}
    (page / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in page.iterdir()}
    result, mask = preview_cached(page, 0.5, "masked")
    assert np.all(np.array(result)[2, 2] == 100)
    assert np.all(np.array(result)[4, 5] == 240)
    assert np.count_nonzero(np.array(mask)) == 2
    archive = export_cached(page, tmp_path / "results", 0.5, "masked")
    assert {p.name: p.read_bytes() for p in page.iterdir()} == before
    with zipfile.ZipFile(archive) as z:
        row = json.loads(z.read("summary.json"))[0]
        assert row["mask_pixels"] == row["changed_pixels"] == 2
        assert "page-001/ai_mask.png" in z.namelist()
        assert z.testzip() is None


def test_preview_selection_and_engine_visibility(tmp_path):
    from app import effective_methods, preview_stages, visible_settings
    assert effective_methods([]) == ["none"]
    assert effective_methods(["sauvola", "adaptive"]) == ["adaptive", "sauvola"]
    path = tmp_path / "sample.png"
    Image.fromarray(sample()).save(path)
    mask, result, gallery, status = preview_stages([str(path)], 0, "opencv", False,
        ["red"], 50, 0, "combined", ["adaptive"], 101, 10, 0.2)
    assert np.count_nonzero(np.array(mask)) > 0 and result is not None and not gallery
    mask, result, gallery, status = preview_stages([str(path)], 0, "straidr", False,
        [], 50, 0, "combined", ["adaptive", "sauvola"], 101, 10, 0.2)
    assert mask is None and result is None and len(gallery) == 2
    mask, result, gallery, status = preview_stages([str(path)], 0, "strnet2", True,
        ["red"], 50, 0, "combined", ["adaptive"], 101, 10, 0.2)
    assert mask is not None and result is not None and len(gallery) == 1
    assert [v["visible"] for v in visible_settings("opencv", True, "gpu", ["adaptive"])] == [False, False, True, False, False, False, False, False]
    assert [v["visible"] for v in visible_settings("strnet2", False, "gpu", ["adaptive"])] == [True, True, False, True, False, True, True, False]

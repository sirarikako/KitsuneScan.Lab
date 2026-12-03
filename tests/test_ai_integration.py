"""Real-weight integration checks, enabled explicitly by the AI CI job."""
import json
import os
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from lab.ai_engine import StraidrEngine
from lab.experiment import run_batch

pytestmark = pytest.mark.skipif(
    os.environ.get("KITSUNESCAN_REAL_AI") != "1",
    reason="Requires explicitly installed third-party model",
)


@pytest.mark.parametrize("tile,mode,size", [
    (512, "masked", (389, 137)),
    (256, "full", (137, 97)),
])
def test_real_ai_batch(tmp_path, tile, mode, size):
    # Width crosses a tile stride, so the real model must process multiple tiles.
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), "12 + 8 =", fill="black")
    draw.line([(65, 35), (75, 18), (88, 45), (100, 22)], fill="black", width=3)
    source = tmp_path / "中文_日本語.png"
    image.save(source)
    original_bytes = source.read_bytes()
    engine = StraidrEngine(threshold=0.5, mode=mode, tile=tile)
    events = []
    folder, rows, archive = run_batch([source], engine, tmp_path / "results",
                                     progress=lambda *event: events.append(event))
    step = tile - 128
    total = ((size[0] + step - 1) // step) * ((size[1] + step - 1) // step)
    assert [e for e in events if e[2] == "tiles"] == [(1, 1, "tiles", i, total) for i in range(total + 1)]
    assert (1, 1, "loading", 0, 0) in events
    assert events[-1] == (1, 1, "complete", 0, 0)
    assert rows[0]["status"] == "ok", rows
    assert source.read_bytes() == original_bytes
    assert json.loads((folder / "summary.json").read_text(encoding="utf-8")) == rows
    assert rows[0]["parameters"]["tile"] == tile
    assert rows[0]["parameters"]["mode"] == mode
    page = folder / "page-001"
    arrays = {}
    for name in ("original", "result", "mask", "changed"):
        with Image.open(page / f"{name}.png") as output:
            assert output.size == size
            arrays[name] = np.array(output)
    assert arrays["original"].shape == arrays["result"].shape
    assert set(np.unique(arrays["mask"])) <= {0, 255}
    assert np.array_equal(arrays["changed"] > 0, np.any(arrays["original"] != arrays["result"], axis=2))
    if mode == "masked":
        assert np.array_equal(arrays["original"][arrays["mask"] == 0], arrays["result"][arrays["mask"] == 0])
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert {"summary.json", "page-001/result.png", "page-001/mask.png", "page-001/metadata.json"} <= set(z.namelist())
    print(f"Real model tile={tile}, mode={mode}, seconds={rows[0]['seconds']}")

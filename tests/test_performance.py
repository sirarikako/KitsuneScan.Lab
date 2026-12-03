import json
import sys
import threading
import zipfile

import numpy as np
import pytest
from PIL import Image

from lab import ai_engine
from lab.cancellation import ProcessingCancelled
from lab.engines import ColorEngine
from lab.experiment import run_batch


def test_auto_device_and_threads(monkeypatch):
    monkeypatch.setattr(ai_engine, "gpu_validated", lambda: False)
    monkeypatch.setattr(ai_engine.psutil, "cpu_count", lambda logical: 14)
    engine = ai_engine.StraidrEngine(device="auto")
    assert engine.device == "cpu"
    assert engine.threads == 8
    assert ai_engine.StraidrEngine(threads=20).threads == 20
    with pytest.raises(RuntimeError, match="GPU"):
        ai_engine.StraidrEngine(device="gpu").python()
    monkeypatch.setattr(ai_engine, "gpu_validated", lambda: True)
    assert ai_engine.StraidrEngine(device="auto").device == "gpu"
    assert ai_engine.StraidrEngine(device="cpu").device == "cpu"


def test_gpu_marker_must_match_weights(tmp_path, monkeypatch):
    marker = tmp_path / "validated.json"
    manifest = tmp_path / "manifest.json"
    executable = tmp_path / "python.exe"
    executable.touch()
    monkeypatch.setattr(ai_engine, "GPU_READY", marker)
    monkeypatch.setattr(ai_engine, "MANIFEST", manifest)
    monkeypatch.setattr(ai_engine, "environment_python", lambda device: executable)
    assert not ai_engine.gpu_validated()
    manifest.write_text(json.dumps({"weight_sha256": "valid"}), encoding="utf-8")
    data = {"revision": ai_engine.REVISION, "paddle": ai_engine.GPU_VERSION,
            "smoke_tile": 512, "weight_sha256": "invalid"}
    marker.write_text(json.dumps(data), encoding="utf-8")
    assert not ai_engine.gpu_validated()
    data["weight_sha256"] = "valid"
    marker.write_text(json.dumps(data), encoding="utf-8")
    assert ai_engine.gpu_validated()


def test_reduced_resolution_keeps_full_original(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (1800, 900), "white").save(path)
    original_bytes = path.read_bytes()
    folder, rows, archive = run_batch([path], ColorEngine(), tmp_path / "results", max_edge=1200)
    assert rows[0]["status"] == "ok", rows
    assert (rows[0]["source_width"], rows[0]["source_height"]) == (1800, 900)
    assert (rows[0]["width"], rows[0]["height"]) == (1200, 600)
    page = folder / "page-001"
    for name in ("original", "result", "mask", "changed"):
        with Image.open(page / (name + ".png")) as image:
            assert image.size == (1200, 600)
    with Image.open(page / "source_original.png") as image:
        assert image.size == (1800, 900)
    assert path.read_bytes() == original_bytes
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert "page-001/source_original.png" in z.namelist()


def test_cancel_worker_and_run_again():
    cancel = threading.Event()
    code = ('import time; print(\'KITSUNESCAN_PROGRESS {"stage":"tiles","done":0,"total":1}\', '
            'flush=True); time.sleep(120)')
    def report(*event):
        cancel.set()
    with pytest.raises(ProcessingCancelled):
        ai_engine.run_worker([sys.executable, "-u", "-c", code], report, timeout=20, cancel=cancel)
    assert not ai_engine._active_workers
    ai_engine.run_worker([sys.executable, "-c", "pass"], timeout=10)


def test_batch_cancel_preserves_completed_pages(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (16, 16), "white").save(path)
        paths.append(path)
    cancel = threading.Event()
    def report(page, pages, stage, done, total):
        if page == 2 and stage == "processing":
            cancel.set()
    folder, rows, archive = run_batch(paths, ColorEngine(), tmp_path / "results",
                                     progress=report, cancel=cancel)
    assert [row["status"] for row in rows] == ["ok", "cancelled", "skipped"]
    assert (folder / "page-001/result.png").exists()
    assert not (folder / "page-002").exists()
    assert not (folder / "page-003").exists()
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert "page-001/result.png" in z.namelist()


def test_ui_build_and_cancel(monkeypatch):
    import app
    demo = app.build_app()
    assert demo is not None
    event = threading.Event()
    monkeypatch.setattr(app, "_active_cancel", event)
    assert "正在取消" in app.cancel_current()
    assert event.is_set()


def test_missing_diagnostic_for_color_engine(tmp_path):
    from lab.experiment import preview
    path = tmp_path / "sample.png"
    Image.new("RGB", (20, 15), "white").save(path)
    folder, rows, archive = run_batch([path], ColorEngine(), tmp_path / "results")
    assert rows[0]["status"] == "ok"
    original, result, diagnostic = preview(folder / "page-001", 50, 50, 1, "score")
    assert original.size == result.size == (20, 15)
    assert diagnostic is None

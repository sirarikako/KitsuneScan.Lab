import numpy as np
from ai_worker import tiled_predict, apply_policy


def test_tiled_nonmultiple_and_narrow():
    for h, w in [(1, 3), (257, 389), (513, 515)]:
        image = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
        restored, score = tiled_predict(image, lambda p: (p.copy(), np.zeros(p.shape[:2], np.float32)), 256, 64)
        assert np.array_equal(image, restored)
        assert not score.any()


def test_mask_protection_and_full():
    image = np.zeros((3, 5, 3), np.uint8)
    restored = np.full_like(image, 255)
    score = np.zeros((3, 5), np.float32)
    score[1, 2] = 0.9
    result, mask = apply_policy(image, restored, score, 0.5, "masked")
    assert np.array_equal(result[mask == 0], image[mask == 0])
    assert np.all(result[1, 2] == 255)
    result, mask = apply_policy(image, restored, score, 0.5, "full")
    assert np.array_equal(result, restored)
    assert np.count_nonzero(mask) == 1


def test_ai_options():
    from lab.ai_engine import StraidrEngine
    import pytest
    with pytest.raises(ValueError):
        StraidrEngine(threshold=2)


def test_real_tile_progress_counts():
    image = np.zeros((257, 389, 3), dtype=np.uint8)
    events = []
    tiled_predict(image, lambda p: (p.copy(), np.zeros(p.shape[:2], np.float32)),
                  256, 64, lambda *event: events.append(event))
    assert events == [("tiles", i, 12) for i in range(13)]


def test_worker_streams_and_reports_errors():
    import sys
    import pytest
    from lab.ai_engine import run_worker
    events = []
    code = 'print(\'KITSUNESCAN_PROGRESS {"stage":"tiles","done":1,"total":2}\', flush=True)'
    run_worker([sys.executable, "-u", "-c", code], lambda *event: events.append(event))
    assert events == [("tiles", 1, 2)]
    with pytest.raises(RuntimeError, match="example failure"):
        run_worker([sys.executable, "-c", "import sys; print('example failure'); sys.exit(1)"])


def test_worker_timeout():
    import subprocess
    import sys
    import pytest
    from lab.ai_engine import run_worker
    with pytest.raises(subprocess.TimeoutExpired):
        run_worker([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.2)

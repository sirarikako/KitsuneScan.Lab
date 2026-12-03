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


def test_handwriting_mask_direction_matches_training_target():
    from ai_worker import handwriting_score
    # Loss trains mm against 1-mask: high mm means handwriting.
    raw = np.zeros((3, 4, 5), dtype=np.float32)
    raw[:, 2, 3] = 0.9
    score = handwriting_score(raw)
    original = np.full((4, 5, 3), 120, dtype=np.uint8)
    restored = np.full_like(original, 255)
    result, mask = apply_policy(original, restored, score, 0.5, "masked")
    assert np.count_nonzero(mask) == 1
    assert mask[2, 3] == 255
    assert np.array_equal(result[mask == 0], original[mask == 0])
    assert np.all(result[2, 3] == 255)


def test_reflect_padding_and_overlap():
    for h, w in [(1, 3), (257, 389), (513, 515)]:
        image = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
        events = []
        restored, score = tiled_predict(image, lambda p: (p.copy(), np.zeros(p.shape[:2], np.float32)),
                                        512, 106, lambda *event: events.append(event), "reflect")
        assert np.array_equal(restored, image)
        assert not score.any()
        total = ((h + 299) // 300) * ((w + 299) // 300)
        assert events == [("tiles", i, total) for i in range(total + 1)]


def test_illumination_reduces_background_variation():
    from lab.ai_engine import normalize_illumination
    image = np.broadcast_to(np.linspace(100, 200, 256, dtype=np.uint8)[None, :, None], (128, 256, 3)).copy()
    image[55:58, 50:200] = 0
    out = normalize_illumination(image)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert np.ptp(out[10, :, 0]) < np.ptp(image[10, :, 0])
    assert np.all(out[55:58, 50:200] == 0)
    assert image[10, 0, 0] == 100

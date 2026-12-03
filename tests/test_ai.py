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

"""Separate CPU process; imports upstream only after explicit local installation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from lab.ai_config import SOURCE, WEIGHT, MANIFEST, REVISION


def report_progress(stage, done=0, total=0):
    print("KITSUNESCAN_PROGRESS " + json.dumps({"stage": stage, "done": done, "total": total}), flush=True)


def tiled_predict(image, predict, tile=512, halo=64, progress=None):
    if tile % 128 or halo < 0 or tile <= 2 * halo:
        raise ValueError("Invalid tile size/halo")
    height, width = image.shape[:2]
    step = tile - 2 * halo
    # Edge padding works for very narrow images too.
    padded = np.pad(image, ((halo, halo + (-height % step)), (halo, halo + (-width % step)), (0, 0)), mode="edge")
    output = np.empty_like(image)
    probability = np.empty((height, width), dtype=np.float32)
    total = ((height + step - 1) // step) * ((width + step - 1) // step)
    done = 0
    if progress:
        progress("tiles", done, total)
    for y in range(0, height, step):
        for x in range(0, width, step):
            patch = padded[y:y + tile, x:x + tile]
            restored, score = predict(patch)
            if restored.shape != patch.shape or score.shape != patch.shape[:2]:
                raise ValueError("Unexpected model output shape")
            if not np.isfinite(score).all():
                raise ValueError("Nonfinite model mask")
            ch, cw = min(step, height - y), min(step, width - x)
            output[y:y + ch, x:x + cw] = restored[halo:halo + ch, halo:halo + cw]
            probability[y:y + ch, x:x + cw] = score[halo:halo + ch, halo:halo + cw]
            done += 1
            if progress:
                progress("tiles", done, total)
    return output, probability


def load_predictor():
    import paddle
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION:
        raise RuntimeError("Unexpected model source revision")
    with WEIGHT.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["weight_sha256"]:
            raise RuntimeError("Weight integrity check failed")
    sys.path.insert(0, str(SOURCE))
    from models.sa_aidr import STRAIDR
    paddle.set_device("cpu")
    model = STRAIDR(num_c=96)
    weights = paddle.load(str(WEIGHT))
    expected = model.state_dict()
    if set(weights) != set(expected) or any(tuple(weights[k].shape) != tuple(expected[k].shape) for k in expected):
        raise RuntimeError("Checkpoint keys/shapes do not match model")
    model.set_state_dict(weights)
    model.eval()

    def predict(patch):
        tensor = paddle.to_tensor(np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0)
        with paddle.no_grad():
            outputs = model(tensor)
        rgb = outputs[3].numpy()[0].transpose(1, 2, 0)
        # Training masks use 0 for erased regions, 1 for clean pixels.
        score = 1.0 - outputs[4].numpy()[0].mean(axis=0)
        if not np.isfinite(rgb).all():
            raise ValueError("Nonfinite model output")
        return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8), score
    return predict


def apply_policy(image, restored, score, threshold, mode):
    mask = score >= threshold
    if mode == "masked":
        result = image.copy()
        result[mask] = restored[mask]
    elif mode == "full":
        result = restored
    else:
        raise ValueError("Unknown output mode")
    return result, mask.astype(np.uint8) * 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mode", choices=["masked", "full"], default="masked")
    parser.add_argument("--tile", type=int, choices=[256, 512], default=512)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold out of range")
    report_progress("loading")
    predict = load_predictor()
    if args.smoke:
        image = np.full((128, 128, 3), 255, dtype=np.uint8)
        image[40:45, 10:100] = 0
        restored, score = predict(image)
        assert restored.shape == image.shape and score.shape == image.shape[:2]
        assert np.isfinite(score).all()
        print("Real checkpoint forward pass OK (128 x 128, CPU).")
        return
    if not all((args.input, args.output, args.mask)):
        parser.error("input, output and mask are required")
    with Image.open(args.input) as source:
        image = np.array(source.convert("RGB"))
    restored, score = tiled_predict(image, predict, args.tile, 64, report_progress)
    result, mask = apply_policy(image, restored, score, args.threshold, args.mode)
    report_progress("saving")
    Image.fromarray(result).save(args.output)
    Image.fromarray(mask).save(args.mask)


if __name__ == "__main__":
    main()

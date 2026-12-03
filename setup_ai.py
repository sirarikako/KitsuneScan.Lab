"""Explicit one-time installation of the upstream experiment, not run by the UI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import venv

from lab.ai_config import ROOT, SOURCE, SOURCE_URL, REVISION, WEIGHT, WEIGHT_URL, MANIFEST, GPU_READY, GPU_VERSION, GPU_INDEX


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.gpu and os.name != "nt":
        parser.error("GPU setup is currently supported on Windows only")
    if args.gpu:
        GPU_READY.unlink(missing_ok=True)
    print("Downloading third-party research code and weights for local testing.")
    print("Review upstream licensing and trust before use; no redistribution is implied.")
    env = ROOT / (".venv-ai-gpu" if args.gpu else ".venv-ai")
    venv.EnvBuilder(with_pip=True).create(env)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if args.gpu:
        subprocess.run([str(python), "-m", "pip", "install", f"paddlepaddle-gpu=={GPU_VERSION}",
                        "-i", GPU_INDEX], check=True)
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements-ai-gpu.txt")], check=True)
        subprocess.run([str(python), "-m", "pip", "check"], check=True)
    else:
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements-ai.txt")], check=True)
    SOURCE.parent.mkdir(exist_ok=True)
    if not SOURCE.exists():
        subprocess.run(["git", "clone", SOURCE_URL, str(SOURCE)], check=True)
    if subprocess.check_output(["git", "-C", str(SOURCE), "remote", "get-url", "origin"], text=True).strip() != SOURCE_URL:
        raise RuntimeError("Unexpected upstream remote")
    subprocess.run(["git", "-C", str(SOURCE), "checkout", "--detach", REVISION], check=True)
    if subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Upstream checkout has local modifications")
    if not WEIGHT.exists():
        partial = WEIGHT.with_suffix(".download")
        try:
            with urllib.request.urlopen(WEIGHT_URL, timeout=120) as source, partial.open("wb") as dest:
                while chunk := source.read(1024 * 1024):
                    dest.write(chunk)
            partial.replace(WEIGHT)
        finally:
            partial.unlink(missing_ok=True)
    with WEIGHT.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    # This is a local integrity record, not a publisher-provided signature.
    if MANIFEST.exists():
        previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if previous["weight_sha256"] != digest:
            raise RuntimeError("Weight changed since installation; review before proceeding")
    MANIFEST.write_text(json.dumps({"revision": REVISION, "weight_url": WEIGHT_URL, "weight_sha256": digest}, indent=2), encoding="utf-8")
    command = [str(python), str(ROOT / "ai_worker.py"), "--smoke"]
    if args.gpu:
        command += ["--device", "gpu", "--tile", "512"]
    subprocess.run(command, check=True)
    if args.gpu:
        GPU_READY.write_text(json.dumps({"revision": REVISION, "weight_sha256": digest,
                                         "paddle": GPU_VERSION, "smoke_tile": 512}, indent=2), encoding="utf-8")
    print("AI installation and synthetic inference smoke test completed.")


if __name__ == "__main__":
    main()

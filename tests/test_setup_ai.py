"""Regression tests for CPU/GPU setup sharing an already-used source checkout."""
import subprocess
import sys

import pytest

from setup_ai import clean_generated_bytecode


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "source checkout"
    root.mkdir()
    git(root, "init", "-q")
    module = root / "model.py"
    module.write_text("value = 1\n", encoding="utf-8")
    git(root, "add", "model.py")
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "Initial source")
    return root


def test_reinstall_after_python_import(checkout):
    subprocess.run([sys.executable, "-E", "-c", "import model"],
                   cwd=checkout, check=True)
    caches = list((checkout / "__pycache__").glob("*.pyc"))
    assert caches
    clean_generated_bytecode(checkout)
    assert not any(p.exists() for p in caches)
    assert not git(checkout, "status", "--porcelain").strip()
    subprocess.run([sys.executable, "-E", "-B", "-c", "import model"],
                   cwd=checkout, check=True)
    assert not git(checkout, "status", "--porcelain").strip()
    clean_generated_bytecode(checkout)


def test_real_source_changes_are_not_removed(checkout):
    cache_dir = checkout / "__pycache__"
    cache_dir.mkdir()
    cache = cache_dir / "model.cpython-311.pyc"
    cache.write_bytes(b"cache")
    (checkout / "model.py").write_text("value = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="model.py"):
        clean_generated_bytecode(checkout)
    assert cache.exists()
    assert (checkout / "model.py").read_text(encoding="utf-8") == "value = 2\n"


def test_other_untracked_files_are_not_removed(checkout):
    extra = checkout / "user notes.txt"
    extra.write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="user notes.txt"):
        clean_generated_bytecode(checkout)
    assert extra.read_text(encoding="utf-8") == "keep"


def test_tracked_bytecode_is_not_removed(checkout):
    folder = checkout / "__pycache__"
    folder.mkdir()
    cache = folder / "tracked.pyc"
    cache.write_bytes(b"original")
    git(checkout, "add", "-f", str(cache.relative_to(checkout)))
    git(checkout, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "Track fixture")
    cache.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="tracked.pyc"):
        clean_generated_bytecode(checkout)
    assert cache.read_bytes() == b"changed"

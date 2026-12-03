"""Exercise process cleanup on Windows and Linux without loading the model."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading

import pytest


def test_cleanup_only_this_checkout(tmp_path):
    root = tmp_path / "checkout"
    other = tmp_path / "another checkout"
    root.mkdir()
    other.mkdir()
    sleeper = "import time; print('ready', flush=True); time.sleep(120)\n"
    for script in (root / "app.py", root / "ai_worker.py", other / "app.py"):
        script.write_text(sleeper, encoding="utf-8")
    processes = []

    def start(args, cwd):
        process = subprocess.Popen([sys.executable, "-u", *args], cwd=cwd,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        processes.append(process)
        assert process.stdout.readline().strip() == "ready"
        return process

    try:
        old = start(["app.py"], root)
        orphan = start([str(root / "ai_worker.py"), "--input", "in.png", "--output",
                        "out.png", "--mask", "mask.png"], root)
        different = start(["app.py"], other)
        smoke = start([str(root / "ai_worker.py"), "--smoke"], root)
        unrelated = start(["-c", sleeper, str(root / "app.py")], root)
        # A newly launched cleanup process must recognize older processes,
        # not the pytest parent or another checkout.
        command = ("import sys; from pathlib import Path; "
                   "from lab.lifecycle import cleanup_instances; cleanup_instances(Path(sys.argv[1]))")
        subprocess.run([sys.executable, "-c", command, str(root)],
                       cwd=Path(__file__).resolve().parents[1], check=True, timeout=40)
        old.wait(timeout=10)
        orphan.wait(timeout=10)
        assert different.poll() is None
        assert smoke.poll() is None
        assert unrelated.poll() is None
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            process.stdout.close()


def test_application_shutdown_stops_running_worker(monkeypatch):
    import lab.ai_engine as engine

    monkeypatch.setattr(engine, "_stopping", False)
    ready = threading.Event()
    errors = []
    code = ('import time; print(\'KITSUNESCAN_PROGRESS {"stage":"tiles","done":0,"total":1}\', '
            'flush=True); time.sleep(120)')

    def run():
        try:
            engine.run_worker([sys.executable, "-u", "-c", code],
                              lambda *event: ready.set(), timeout=30)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        assert ready.wait(15)
        engine.stop_active_workers()
        thread.join(10)
        assert not thread.is_alive()
        assert errors
        assert not engine._active_workers
        with pytest.raises(RuntimeError, match="shutting down"):
            engine.run_worker([sys.executable, "-c", "pass"])
    finally:
        engine.stop_active_workers()
        thread.join(10)


def test_main_cleanup_even_when_launch_fails(monkeypatch):
    import app

    calls = []

    class BrokenDemo:
        def launch(self, **kwargs):
            calls.append("launch")
            assert kwargs.get("server_port") is None
            assert kwargs["server_name"] == "127.0.0.1"
            raise OSError("startup failed")

    monkeypatch.setattr(app, "cleanup_instances", lambda: calls.append("startup cleanup"))
    monkeypatch.setattr(app, "stop_active_workers", lambda: calls.append("shutdown cleanup"))
    monkeypatch.setattr(app, "build_app", BrokenDemo)
    with pytest.raises(OSError, match="startup failed"):
        app.main()
    assert calls == ["startup cleanup", "launch", "shutdown cleanup"]


def test_gradio_uses_another_port(monkeypatch):
    import gradio as gr
    from gradio import http_server

    # Reserve a real local socket owned by another process/component.
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        monkeypatch.setattr(http_server, "INITIAL_PORT_VALUE", port)
        monkeypatch.setattr(http_server, "TRY_NUM_PORTS", min(100, 65536 - port))
        monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
        with gr.Blocks(analytics_enabled=False) as demo:
            gr.Markdown("port fallback check")
        try:
            demo.launch(server_name="127.0.0.1", inbrowser=False, share=False,
                        prevent_thread_lock=True, quiet=True)
            assert demo.server_port != port
            assert occupied.fileno() != -1
        finally:
            demo.close()

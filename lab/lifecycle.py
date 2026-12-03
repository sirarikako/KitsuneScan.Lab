"""Stop only this checkout's Python service and inference processes."""
import os
from pathlib import Path
import re
import time

import psutil

ROOT = Path(__file__).resolve().parent.parent
PYTHON = re.compile(r"python(?:w)?(?:\d+(?:\.\d+)?)?(?:\.exe)?", re.IGNORECASE)
IGNORED = (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess)


def script_kind(process, root, username):
    """Identify by user, interpreter and exact script path; never by port."""
    try:
        if process.username() != username:
            return None
        args = process.cmdline()
        if not args or not PYTHON.fullmatch(Path(args[0]).name):
            return None
        index = 1
        while index < len(args) and args[index] in {"-u", "-B", "-E", "-s", "-S", "-I", "-O", "-OO"}:
            index += 1
        if index >= len(args):
            return None
        path = Path(args[index])
        if not path.is_absolute():
            path = Path(process.cwd()) / path
        actual = os.path.normcase(str(path.resolve()))
        for name, kind in (("app.py", "app"), ("ai_worker.py", "worker")):
            expected = os.path.normcase(str((root / name).resolve()))
            if actual == expected:
                # An installation smoke test is not an active document job.
                if kind == "worker" and not {"--input", "--output", "--mask"} <= set(args[index + 1:]):
                    return None
                return kind
    except (*IGNORED, OSError, ValueError):
        pass
    return None


def stop_processes(processes):
    """Keep psutil process identities to guard against PID reuse."""
    stopped = []
    for process in processes:
        try:
            process.terminate()
            stopped.append(process)
        except IGNORED:
            continue
    _, alive = psutil.wait_procs(stopped, timeout=3)
    for process in alive:
        try:
            process.kill()
        except IGNORED:
            continue
    _, alive = psutil.wait_procs(alive, timeout=3)
    return [process.pid for process in stopped if process not in alive]


def cleanup_instances(root=ROOT):
    """Close older instances of this checkout and their residual inference jobs."""
    root = Path(root).resolve()
    current = psutil.Process()
    username = current.username()
    cutoff = current.create_time()
    excluded = {current.pid, *(p.pid for p in current.parents())}

    def scan():
        found = []
        for candidate in psutil.process_iter():
            if candidate.pid in excluded:
                continue
            try:
                process = psutil.Process(candidate.pid)
                kind = script_kind(process, root, username)
                if kind:
                    found.append((process, kind, process.create_time()))
            except IGNORED:
                continue
        return found

    before = scan()
    older_apps = [p for p, kind, created in before if kind == "app" and created <= cutoff]
    stopped = stop_processes(older_apps)
    # Rescan after stopping the server so its remaining workers can also be removed.
    # Never interfere with a newer concurrently launched server or its workers.
    after = scan()
    live_apps = {p.pid for p, kind, _ in after if kind == "app"}
    live_apps.update(excluded)
    workers = []
    for process, kind, created in after:
        if kind != "worker":
            continue
        try:
            if any(parent.pid in live_apps for parent in process.parents()):
                continue
            if created <= cutoff or any(p.pid in stopped for p in process.parents()):
                workers.append(process)
        except IGNORED:
            continue
    stopped += stop_processes(workers)
    if stopped:
        print("Stopped previous KitsuneScan Lab processes: " + ", ".join(map(str, stopped)), flush=True)
    return stopped


def kill_worker_tree(identity):
    """Stop a worker we launched, including the Windows venv redirector's child."""
    if identity is None:
        return
    try:
        if not identity.is_running():
            return
        children = identity.children(recursive=True)
    except IGNORED:
        return
    for process in [identity, *reversed(children)]:
        try:
            process.kill()
        except IGNORED:
            pass


if __name__ == "__main__":
    stopped = cleanup_instances()
    if not stopped:
        print("No older KitsuneScan Lab processes found in this checkout.")

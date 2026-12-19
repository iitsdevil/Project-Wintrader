"""Starting the local site: one recorder at most, always from this copy's own code."""

import importlib.util
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "scripts" / "local_site.py"


def test_second_copy_stops_before_it_can_record(tmp_path):
    try:
        held = socket.create_server(("127.0.0.1", 8792))
    except OSError:
        held = None  # the real site is running on this computer, which tests the same thing
    log = tmp_path / "site.log"
    try:
        done = subprocess.run([sys.executable, str(SITE), "--log-file", str(log)],
                              capture_output=True, text=True, timeout=60)
    finally:
        if held:
            held.close()
    assert done.returncode == 0, done.stderr
    assert "already running" in done.stdout
    assert not log.exists()


def test_site_uses_its_own_code_however_it_is_started(tmp_path):
    # Task Scheduler sets no PYTHONPATH, and the shared environment has an older copy installed.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    code = ("import importlib.util, runpy, sys; runpy.run_path(sys.argv[1]); "
            "print(importlib.util.find_spec('wintrader').origin)")
    done = subprocess.run([sys.executable, "-c", code, str(SITE)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert Path(done.stdout.strip()) == ROOT / "src" / "wintrader" / "__init__.py", done.stderr


def load_launcher():
    spec = importlib.util.spec_from_file_location(
        "launch_dashboard", ROOT / "scripts" / "launch_dashboard.py"
    )
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    return launch


@pytest.mark.parametrize(("task_works", "seconds", "started_here"), [
    (True, 1.0, 0),  # the background site answers, so nothing depends on the window
    (True, 30.0, 1),  # the task ran but the site never came up
    (False, 1.0, 1),  # the task is missing or turned off
])
def test_launcher_prefers_the_background_site(monkeypatch, task_works, seconds, started_here):
    launch = load_launcher()
    answers, clock, started, opened = iter([False] * 4 + [True]), [0.0], [], []

    def sleep(_):
        clock[0] += seconds

    server = SimpleNamespace(poll=lambda: None, wait=lambda: 0)
    monkeypatch.setattr(launch, "ready", lambda: next(answers))
    monkeypatch.setattr(launch, "start_task", lambda: task_works)
    monkeypatch.setattr(launch, "subprocess", SimpleNamespace(
        Popen=lambda *a: started.append(a) or server))
    monkeypatch.setattr(launch, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: clock[0]))
    monkeypatch.setattr(launch, "webbrowser", SimpleNamespace(
        open=lambda url: opened.append(url) or True))
    assert launch.main() == 0
    assert (len(started), opened) == (started_here, [launch.URL])


@pytest.mark.parametrize(("exit_code", "result", "pages"), [(0, 0, 1), (1, 1, 0)])
def test_launcher_waits_for_another_copy_but_not_for_a_failed_one(
    monkeypatch, exit_code, result, pages
):
    launch = load_launcher()
    answers = iter([False, False, False, True])
    opened = []
    server = SimpleNamespace(poll=lambda: exit_code, wait=lambda: exit_code)
    monkeypatch.setattr(launch, "ready", lambda: next(answers))
    monkeypatch.setattr(launch, "start_task", lambda: False)
    monkeypatch.setattr(launch, "subprocess", SimpleNamespace(Popen=lambda *a: server))
    monkeypatch.setattr(launch, "time", SimpleNamespace(sleep=lambda s: None, monotonic=lambda: 0.0))
    monkeypatch.setattr(
        launch, "webbrowser", SimpleNamespace(open=lambda url: opened.append(url) or True)
    )
    assert launch.main() == result
    assert opened == [launch.URL] * pages

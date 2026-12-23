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


@pytest.mark.parametrize("name", ["install_site_task.ps1", "install_scheduler_task.ps1"])
def test_background_tasks_never_open_a_console_window(name):
    text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
    action = text[text.index("$action ="):].split("\n\n")[0]
    assert "-Execute $pythonw" in action and "cmd" not in action
    assert "pythonw.exe" in text and "python.exe" not in text


@pytest.mark.skipif(sys.platform != "win32", reason="pythonw exists only on Windows")
def test_the_site_starts_without_a_console(tmp_path):
    # pythonw has no output streams. Here the address is taken, so it only has to exit cleanly.
    try:
        held = socket.create_server(("127.0.0.1", 8792))
    except OSError:
        held = None
    try:
        done = subprocess.run([str(Path(sys.executable).with_name("pythonw.exe")), str(SITE)],
                              timeout=60)
    finally:
        if held:
            held.close()
    assert done.returncode == 0


@pytest.mark.parametrize("path", ["scripts/local_site.py", "scripts/focus15_resume.py",
                                  "src/wintrader/__main__.py"])
def test_programs_that_run_all_day_limit_the_math_library_before_it_loads(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    code = ("import os, runpy, sys; sys.argv=['x', 'schedule', '--help']\n"
            "class Stop:\n def find_spec(self, name, *_):\n"
            "  if name == 'numpy': print(os.environ.get('OPENBLAS_NUM_THREADS')); os._exit(0)\n"
            "sys.meta_path.insert(0, Stop())\n"
            f"runpy.run_path({path!r}, run_name='__main__' if 'main' in {path!r} else 'x')\n"
            "import numpy")
    assert 'setdefault("OPENBLAS_NUM_THREADS", "1")' in text
    done = subprocess.run([sys.executable, "-u", "-c", code], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "1", done.stderr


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

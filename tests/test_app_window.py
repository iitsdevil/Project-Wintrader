"""The desktop window and the phone alert setup."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]


def load(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def app(monkeypatch):
    module = load("wintrader_app", monkeypatch)
    opened, told = [], []
    monkeypatch.setattr(module, "existing", lambda: None)
    monkeypatch.setattr(module, "browser", lambda: Path("msedge.exe"))
    monkeypatch.setattr(module, "problem", lambda text: told.append(text) or 1)
    monkeypatch.setattr(module, "subprocess", SimpleNamespace(Popen=lambda c: opened.append(c)))
    return module, opened, told


def test_app_opens_the_site_without_browser_controls(app, monkeypatch):
    module, opened, _ = app
    monkeypatch.setattr(module.site, "ready", lambda: True)
    assert module.main() == 0
    assert "--app=http://127.0.0.1:8792/" in opened[0]
    assert any(a.startswith("--user-data-dir=") and a.endswith(".app") for a in opened[0])


def test_app_waits_for_the_site_and_explains_a_failure(app, monkeypatch):
    module, opened, told = app
    monkeypatch.setattr(module.site, "ready", lambda: False)
    monkeypatch.setattr(module, "wait_for_site", lambda: True)
    assert module.main() == 0 and len(opened) == 1
    monkeypatch.setattr(module, "wait_for_site", lambda: False)
    assert module.main() == 1 and len(opened) == 1 and "did not start" in told[0]


def test_only_the_app_window_counts_as_open(app):
    module, *_ = app
    assert module.is_ours("$45,050.08 BTC · Wintrader", "msedge.exe")
    assert not module.is_ours("$45,050.08 BTC · Wintrader - Brave", "brave.exe")
    assert not module.is_ours("Wintrader - Google Chrome", "chrome.exe")
    assert not module.is_ours("Wintrader", "explorer.exe")


def reply(body=None, ok=True):
    def check():
        if not ok:
            raise requests.HTTPError("https://api.telegram.org/botSECRET/x")
    return SimpleNamespace(raise_for_status=check, json=lambda: body)


def test_setup_saves_working_settings_and_keeps_the_rest(monkeypatch, tmp_path):
    module, env = load("setup_alerts", monkeypatch), tmp_path / ".env"
    env.write_text("POSTGRES_PASSWORD=p\nWINTRADER_TELEGRAM_TOKEN=old\n")
    chats = {"result": [{"message": {"chat": {"id": 7, "type": "private"}}}, {"other": 1}]}
    sent = []
    monkeypatch.setattr(module.requests, "get", lambda *a, **k: reply(chats))
    monkeypatch.setattr(module.requests, "post", lambda *a, **k: sent.append(k["json"]) or reply())
    assert "Check your phone" in module.setup(" SECRET ", "", env)
    assert env.read_text().splitlines() == [
        "POSTGRES_PASSWORD=p", "WINTRADER_TELEGRAM_TOKEN=SECRET", "WINTRADER_TELEGRAM_CHAT_ID=7"]
    assert sent[0]["chat_id"] == "7"


def test_setup_saves_nothing_that_failed_and_never_shows_the_token(monkeypatch, tmp_path):
    module, env = load("setup_alerts", monkeypatch), tmp_path / ".env"
    monkeypatch.setattr(module.requests, "get", lambda *a, **k: reply(ok=False))
    assert "SECRET" not in module.setup("SECRET", "", env) and not env.exists()
    monkeypatch.setattr(module.requests, "get", lambda *a, **k: reply({"result": []}))
    assert "no message" in module.setup("SECRET", "", env) and not env.exists()
    assert "hc-ping.com" in module.setup("", "https://example.com/x", env)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_window_search_runs_on_windows(monkeypatch):
    found = load("wintrader_app", monkeypatch).existing()
    assert found is None or isinstance(found, int)

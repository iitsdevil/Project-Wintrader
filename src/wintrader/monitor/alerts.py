"""Alerts to Discord and/or Telegram. Targets come from the environment:

    WINTRADER_DISCORD_WEBHOOK                              Discord webhook URL
    WINTRADER_TELEGRAM_TOKEN + WINTRADER_TELEGRAM_CHAT_ID  Telegram bot

With neither set, alerts are only logged. A failed delivery never breaks the job that
raised the alert, and the same alert is not repeated within the cooldown.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pandas as pd
import requests

from wintrader.config import AlertConfig

log = logging.getLogger(__name__)
_MAX_CHARS = 1800  # below Discord's 2000-character limit


def _load_state(cfg: AlertConfig) -> dict[str, str]:
    try:
        return json.loads(cfg.state.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def channels() -> list[str]:
    out = []
    if os.environ.get("WINTRADER_DISCORD_WEBHOOK"):
        out.append("discord")
    if os.environ.get("WINTRADER_TELEGRAM_TOKEN") and os.environ.get("WINTRADER_TELEGRAM_CHAT_ID"):
        out.append("telegram")
    return out


def _deliver(text: str, timeout: float) -> list[str]:
    sent = []
    hook = os.environ.get("WINTRADER_DISCORD_WEBHOOK")
    token = os.environ.get("WINTRADER_TELEGRAM_TOKEN")
    chat = os.environ.get("WINTRADER_TELEGRAM_CHAT_ID")
    try:
        if hook:
            requests.post(hook, json={"content": text}, timeout=timeout).raise_for_status()
            sent.append("discord")
        if token and chat:
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": text}, timeout=timeout).raise_for_status()
            sent.append("telegram")
    except requests.RequestException as exc:
        # never log the URL: it contains the secret
        log.error("alert delivery failed: %s", type(exc).__name__)
    return sent


def send_document(cfg: AlertConfig, path: Path, caption: str) -> list[str]:
    """Send a file (the weekly report) to every configured channel. Returns the
    channels it reached; a failure is logged and never raised."""
    sent = []
    hook = os.environ.get("WINTRADER_DISCORD_WEBHOOK")
    token = os.environ.get("WINTRADER_TELEGRAM_TOKEN")
    chat = os.environ.get("WINTRADER_TELEGRAM_CHAT_ID")
    try:
        payload = (path.name, path.read_bytes(), "text/html")
        if token and chat:
            requests.post(f"https://api.telegram.org/bot{token}/sendDocument",
                          data={"chat_id": chat, "caption": caption[:1000]},
                          files={"document": payload},
                          timeout=cfg.timeout_s).raise_for_status()
            sent.append("telegram")
        if hook:
            requests.post(hook, data={"content": caption[:_MAX_CHARS]},
                          files={"file": payload}, timeout=cfg.timeout_s).raise_for_status()
            sent.append("discord")
    except (requests.RequestException, OSError) as exc:
        log.error("report delivery failed: %s", type(exc).__name__)  # never log the URL
    return sent


def send(cfg: AlertConfig, key: str, title: str, lines: list[str],
         now: pd.Timestamp | None = None) -> bool:
    """Raise an alert. ``key`` identifies the condition for the cooldown. Returns True
    if the alert was emitted (logged, and delivered where a channel is configured)."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    state = _load_state(cfg)
    last = state.get(key)
    if last and now - pd.Timestamp(last) < pd.Timedelta(hours=cfg.cooldown_hours):
        return False
    text = (f"[wintrader] {title}\n" + "\n".join(f"- {line}" for line in lines))[:_MAX_CHARS]
    log.warning("ALERT %s", text.replace("\n", " | "))
    if not key.startswith(tuple(cfg.quiet)):
        _deliver(text, cfg.timeout_s)
    state[key] = now.isoformat()
    cfg.state.parent.mkdir(parents=True, exist_ok=True)
    cfg.state.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return True

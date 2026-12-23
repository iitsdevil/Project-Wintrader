"""A small window for phone alerts. What you type is saved only in .env on this PC."""

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import requests

ROOT = Path(__file__).resolve().parents[1]
TOKEN, CHAT, PING = ("WINTRADER_TELEGRAM_TOKEN", "WINTRADER_TELEGRAM_CHAT_ID",
                     "WINTRADER_HEALTHCHECK_URL")
STEPS = """1.  In Telegram, open @BotFather, send /newbot and follow its questions.
2.  Paste the token it gives you below.
3.  Open your new bot in Telegram and send it any message, such as "hi".
4.  Press Save and test. A test message should reach your phone."""
OUTSIDE = """Optional: be told when the whole PC is off. Create a free check on healthchecks.io
(period 1 hour, grace 15 minutes), connect your phone there, and paste its ping address."""


def save(path: Path, values: dict[str, str]) -> None:
    """Change only these names and keep every other line of the file."""
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
    kept = [line for line in lines if line.partition("=")[0].strip() not in values]
    partial = path.with_name(".env.partial")
    partial.write_text("\n".join([*kept, *(f"{k}={v}" for k, v in values.items())]) + "\n",
                       encoding="utf-8")
    partial.replace(path)


def find_chat(token: str) -> str | None:
    """The private chat that last wrote to the bot."""
    reply = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=10)
    reply.raise_for_status()
    chats = [u["message"]["chat"] for u in reply.json()["result"] if "message" in u]
    return next((str(c["id"]) for c in reversed(chats) if c.get("type") == "private"), None)


def setup(token: str, ping: str, path: Path) -> str:
    """Save and test. Returns what to tell the user; never includes the token."""
    token, ping = token.strip(), ping.strip()
    if ping and not ping.startswith("https://hc-ping.com/"):
        return "The ping address should start with https://hc-ping.com/"
    if not token and not ping:
        return "Paste the token from @BotFather first."
    done = []
    try:
        if token:
            chat = find_chat(token)
            if chat is None:
                return "Your bot has no message from you yet. Send it \"hi\", then try again."
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=10,
                          json={"chat_id": chat, "text": "Wintrader alerts are working."}
                          ).raise_for_status()
            save(path, {TOKEN: token, CHAT: chat})
            done.append("Saved. Check your phone for the test message.")
        if ping:
            requests.get(ping, timeout=10).raise_for_status()
            save(path, {PING: ping})
            done.append("The PC-off check is saved.")
    except (requests.RequestException, ValueError, KeyError):
        # Never show the error itself: its address contains the token.
        return " ".join([*done, "That did not work. Check what you pasted and your internet."])
    return " ".join(done)


def main() -> int:
    window = tk.Tk()
    window.title("Wintrader phone alerts")
    window.resizable(False, False)
    window.iconbitmap(str(ROOT / "scripts/wintrader.ico"))
    box = ttk.Frame(window, padding=20)
    box.grid()
    token, ping, result = tk.StringVar(), tk.StringVar(), tk.StringVar()

    def go() -> None:
        result.set("Testing…")
        window.update_idletasks()
        result.set(setup(token.get(), ping.get(), ROOT / ".env"))

    ttk.Label(box, text=STEPS, justify="left").grid(sticky="w")
    ttk.Label(box, text="Telegram token").grid(sticky="w", pady=(14, 2))
    ttk.Entry(box, textvariable=token, width=64, show="•").grid(sticky="we")
    ttk.Label(box, text=OUTSIDE, justify="left").grid(sticky="w", pady=(18, 4))
    ttk.Entry(box, textvariable=ping, width=64).grid(sticky="we")
    ttk.Button(box, text="Save and test", command=go).grid(sticky="w", pady=(18, 8))
    ttk.Label(box, textvariable=result, wraplength=460).grid(sticky="w")
    window.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

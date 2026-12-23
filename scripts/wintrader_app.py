"""Wintrader in its own window: no address bar, no tabs and no console.

It shows the local site through Microsoft Edge's app mode, which every Windows 10 and 11 PC
has, with its own profile so it stays apart from normal browsing. Opening it twice brings the
first window forward. Closing it stops nothing: recording runs in the background."""

import ctypes
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from ctypes import wintypes
from pathlib import Path
from tkinter import messagebox

import launch_dashboard as site

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / ".app"
ICON = ROOT / "scripts/wintrader.ico"
WAIT_S = 90


def browser() -> Path | None:
    """Edge, or Chrome if Edge was removed."""
    places = [Path(os.environ.get(v, "")) / tail
              for tail in ("Microsoft/Edge/Application/msedge.exe",
                           "Google/Chrome/Application/chrome.exe")
              for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    return next((p for p in places if p.is_file()), None)


def command(exe: Path) -> list[str]:
    return [str(exe), f"--app={site.URL}", f"--user-data-dir={PROFILE}", "--window-size=1400,900",
            "--no-first-run", "--no-default-browser-check", "--hide-crash-restore-bubble",
            "--disable-extensions", "--disable-sync", "--disable-background-mode"]


def is_ours(title: str, program: str) -> bool:
    """An app window's title is the page's own title. A normal tab adds the browser's name."""
    return program.lower() in ("msedge.exe", "chrome.exe") and (
        title == "Wintrader" or title.endswith(" · Wintrader"))


def existing() -> int | None:
    user, kernel = ctypes.windll.user32, ctypes.windll.kernel32
    kernel.OpenProcess.restype = wintypes.HANDLE
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def look(window, _):
        if user.IsWindowVisible(window):
            title, name = ctypes.create_unicode_buffer(300), ctypes.create_unicode_buffer(600)
            user.GetWindowTextW(window, title, 300)
            pid, size = wintypes.DWORD(), wintypes.DWORD(600)
            user.GetWindowThreadProcessId(window, ctypes.byref(pid))
            handle = kernel.OpenProcess(0x1000, False, pid.value)
            if handle:
                kernel.QueryFullProcessImageNameW(wintypes.HANDLE(handle), 0, name,
                                                  ctypes.byref(size))
                kernel.CloseHandle(wintypes.HANDLE(handle))
                if is_ours(title.value, Path(name.value).name):
                    found.append(window)
        return True

    user.EnumWindows(look, 0)
    return found[0] if found else None


def wait_for_site() -> bool:
    """Show a small window while the background site starts."""
    window = tk.Tk()
    window.title("Wintrader")
    window.iconbitmap(str(ICON))
    window.configure(bg="#0b1220")
    window.resizable(False, False)
    window.geometry(f"360x120+{window.winfo_screenwidth() // 2 - 180}"
                    f"+{window.winfo_screenheight() // 2 - 60}")
    tk.Label(window, text="Starting Wintrader…", fg="#e6edf7", bg="#0b1220",
             font=("Segoe UI", 14)).pack(expand=True)
    state = {"up": False, "done": False}

    def work() -> None:
        deadline = time.monotonic() + WAIT_S
        site.start_task()
        while time.monotonic() < deadline and not state["up"]:
            time.sleep(0.5)
            state["up"] = site.ready()
        state["done"] = True

    def poll() -> None:
        if state["done"]:
            window.destroy()
        else:
            window.after(200, poll)

    threading.Thread(target=work, daemon=True).start()
    poll()
    window.mainloop()
    return state["up"]


def problem(text: str) -> int:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("Wintrader", text)
    return 1


def main() -> int:
    window = existing()
    if window:
        user = ctypes.windll.user32
        if user.IsIconic(window):
            user.ShowWindow(window, 9)
        user.SetForegroundWindow(window)
        return 0
    if not site.ready() and not wait_for_site():
        return problem("Wintrader did not start. Wait a minute and open it again.\n\n"
                       "If it still fails, restart the PC.")
    exe = browser()
    if exe is None:
        return problem(f"Microsoft Edge was not found. Open {site.URL} in your browser instead.")
    subprocess.Popen(command(exe))
    return 0


if __name__ == "__main__":
    sys.exit(main())

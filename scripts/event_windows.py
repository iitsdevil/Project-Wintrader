"""Descriptive event windows. Archive publication is not live first-seen."""

import re
from pathlib import Path

import pandas as pd
import requests
from replay import cfg, cut, minutes, out

from wintrader.holdout import guard_development
from wintrader.news import parse_feed
from wintrader.pulse import STEPS
from wintrader.research.news_events import EVENTS


def sources():
    base = "https://www.federalreserve.gov"
    calendar = requests.get(base + "/monetarypolicy/fomccalendars.htm", timeout=20)
    calendar.raise_for_status()
    for date in sorted(set(re.findall(r"monetary(202[1-5]\d{4})a.htm", calendar.text))):
        url = base + f"/newsevents/pressreleases/monetary{date}a.htm"
        page = requests.get(url, timeout=15)
        page.raise_for_status()
        if "FOMC statement" in page.text and "2:00 p.m." in page.text:
            t = pd.Timestamp(date, tz="America/New_York") + pd.Timedelta(hours=14)
            yield "FOMC", date, t.tz_convert("UTC"), url
    rss = requests.get(cfg.news.feeds["Solana Status"], timeout=15)
    rss.raise_for_status()
    for item in parse_feed(rss.content, "Solana Status"):
        if pd.Timestamp("2021", tz="UTC") <= item["published"] < cut:
            yield "Solana status", item["title"], item["published"], item["link"]
    for e in EVENTS:
        yield "Selected crypto", e.title, e.first_report, "research/news_events.py"


def windows(close, events):
    guard_development(close.index, cfg)
    for kind, title, date, link in events:
        origin = date.floor("min") + pd.Timedelta(minutes=1)
        control = origin - pd.Timedelta(days=7)
        for h, seconds in STEPS.items():
            dt = pd.Timedelta(seconds=seconds)

            def move(t, delta=dt):
                part = close.loc[t : t + delta]
                if len(part) == 1 + delta.total_seconds() / 60 and part.notna().all():
                    return part.iloc[-1] / part.iloc[0] - 1

            actual, prior = move(origin), move(control)
            if actual is not None and prior is not None:
                yield dict(
                    group=kind,
                    title=title,
                    reported=date,
                    source=link,
                    origin=origin,
                    h=h,
                    move=actual,
                    control=prior,
                    abs_move=abs(actual),
                    abs_control=abs(prior),
                )


if __name__ == "__main__":
    path = Path("results/pulse_events.csv")
    if not path.exists():
        pd.DataFrame(sources(), columns=["group", "title", "published", "source"]).to_csv(
            path, index=False
        )
    events = list(pd.read_csv(path, parse_dates=["published"]).itertuples(index=False, name=None))
    frames = []
    for pair in ("BTCUSDT", "SOLUSDT"):
        prices = minutes(pair)
        prices.index += pd.Timedelta(minutes=1)
        frames.append(pd.DataFrame(windows(prices[prices.index < cut], events)).assign(pair=pair))
    all_rows = pd.concat(frames)
    all_rows.to_csv(out / "event_details.csv", index=False)
    grouped = all_rows.groupby(["group", "pair", "h"])
    grouped.agg(
        n=("move", "size"),
        mean=("move", "mean"),
        mean_abs=("abs_move", "mean"),
        control_abs=("abs_control", "mean"),
    ).to_csv("results/pulse_windows.csv")

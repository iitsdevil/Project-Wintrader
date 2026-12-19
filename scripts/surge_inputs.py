"""Build complete UTC close grids once from the checksum-verified development archive."""

from pathlib import Path

from flow_replay import aggregate, minutes

from wintrader import pulse, surge

OUT = Path("reports/surge")
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for pair in surge.PAIRS:
        raw = minutes(pair)
        raw.index.name = "origin"
        for h, step in pulse.STEPS.items():
            bars = aggregate(raw, step)
            bars.to_parquet(OUT / f"{pair}-{h}.parquet")
        print(pair, flush=True)

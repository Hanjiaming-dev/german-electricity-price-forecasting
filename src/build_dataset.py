"""Merge cached SMARD chunks into one clean hourly dataset.

Timezone handling
-----------------
SMARD timestamps are epoch milliseconds (UTC instants) marking the start of
each delivery hour. The merged frame keeps a UTC index, which is continuous
and unambiguous: every UTC hour exists exactly once. A Europe/Berlin local
timestamp is added for calendar features and display. On DST transition days
Berlin has 23 (spring) or 25 (autumn) local hours; in UTC nothing is missing
or duplicated, and the duplicated autumn local hour (02:00 occurs twice)
stays distinguishable through the UTC index / UTC offset.

The analysis window is trimmed to whole Berlin days: from --start to the last
Berlin date on or before --end that has a complete set of 24 hourly prices
and forecast features (the "latest complete day").
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from download_data import SERIES

FORECAST_COLS = ["fc_load_mw", "fc_wind_onshore_mw", "fc_wind_offshore_mw",
                 "fc_solar_mw", "fc_wind_solar_mw"]


def load_series(raw_dir: Path, filter_id: int, name: str) -> pd.Series:
    points: dict[int, float] = {}
    for path in sorted((raw_dir / str(filter_id)).glob("*.json")):
        payload = json.loads(path.read_text())
        for ts_ms, value in payload["series"]:
            if value is not None:
                points[int(ts_ms)] = float(value)  # later chunk wins on overlap
    items = sorted(points.items())
    idx = pd.to_datetime([ts for ts, _ in items], unit="ms", utc=True)
    return pd.Series([v for _, v in items], index=idx, name=name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/hourly.csv.gz")
    ap.add_argument("--start", default="2021-01-01", help="first Berlin date")
    ap.add_argument("--end", default="2026-12-11", help="last candidate Berlin date")
    args = ap.parse_args()

    raw_dir = Path(args.raw)
    frame = pd.concat([load_series(raw_dir, fid, name) for fid, name in SERIES.items()],
                      axis=1, sort=True)
    frame = frame.sort_index()
    frame.index.name = "timestamp_utc"

    # Continuous hourly UTC grid over the Berlin-day window (with margin).
    start_utc = pd.Timestamp(args.start, tz="Europe/Berlin").tz_convert("UTC")
    end_utc = (pd.Timestamp(args.end, tz="Europe/Berlin") + pd.Timedelta(days=1)).tz_convert("UTC")
    grid = pd.date_range(start_utc, end_utc - pd.Timedelta(hours=1), freq="h", tz="UTC")
    frame = frame.reindex(grid)
    frame.index.name = "timestamp_utc"

    berlin = frame.index.tz_convert("Europe/Berlin")
    frame.insert(0, "timestamp_berlin", berlin.strftime("%Y-%m-%d %H:%M %z"))
    frame.insert(1, "date_berlin", berlin.strftime("%Y-%m-%d"))

    # Derived forecast quantities (predictive features; see features.py).
    frame["fc_residual_load_mw"] = frame["fc_load_mw"] - frame["fc_wind_solar_mw"]
    frame["fc_renewable_share"] = frame["fc_wind_solar_mw"] / frame["fc_load_mw"]

    # Trim to whole Berlin days; end at the latest complete day.
    required = ["price_eur_mwh"] + FORECAST_COLS
    grouped = frame.groupby("date_berlin")
    hours = grouped.size()
    complete = grouped[required].apply(lambda g: g.notna().all(axis=1).sum())
    ok_days = hours[complete == hours].index
    last_complete = max(d for d in ok_days if d <= args.end)
    frame = frame[(frame["date_berlin"] >= args.start) & (frame["date_berlin"] <= last_complete)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, compression="gzip")

    summary = {
        "rows": int(len(frame)),
        "start_berlin": str(frame["timestamp_berlin"].iloc[0]),
        "end_berlin": str(frame["timestamp_berlin"].iloc[-1]),
        "last_complete_day": last_complete,
        "missing_per_column": {c: int(frame[c].isna().sum()) for c in frame.columns
                               if frame[c].dtype.kind == "f"},
        "dst_days": {str(d): int(n) for d, n in
                     frame.groupby("date_berlin").size().items() if n != 24},
    }
    (out.parent / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

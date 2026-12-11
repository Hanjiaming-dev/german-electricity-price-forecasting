"""Download hourly SMARD (Bundesnetzagentur) chart data with a local cache.

SMARD exposes weekly JSON chunks per series ("filter") without authentication:
  index:  https://www.smard.de/app/chart_data/{filter}/DE/index_hour.json
  chunk:  https://www.smard.de/app/chart_data/{filter}/DE/{filter}_DE_hour_{ts}.json
Each chunk holds 168 hourly [epoch_ms, value] pairs. Values are MW for
load/generation series and EUR/MWh for the day-ahead price.

Data: Bundesnetzagentur | SMARD.de, licensed CC BY 4.0.

Usage:
  python src/download_data.py --start 2021-01-01 --end 2026-12-11 --out data/raw
Already-cached chunk files are skipped, so re-runs only fetch what is missing.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE = "https://www.smard.de/app/chart_data"

# filter id -> column name used throughout the project
SERIES = {
    4169: "price_eur_mwh",            # day-ahead price, bidding zone DE-LU
    411: "fc_load_mw",                # forecast total load
    123: "fc_wind_onshore_mw",        # forecast wind onshore
    3791: "fc_wind_offshore_mw",      # forecast wind offshore
    125: "fc_solar_mw",               # forecast solar (photovoltaics)
    5097: "fc_wind_solar_mw",         # forecast wind + solar combined
    410: "act_load_mw",               # actual total load        (EDA only)
    4359: "act_residual_load_mw",     # actual residual load     (EDA only)
    4067: "act_wind_onshore_mw",      # actual wind onshore      (EDA only)
    1225: "act_wind_offshore_mw",     # actual wind offshore     (EDA only)
    4068: "act_solar_mw",             # actual solar             (EDA only)
}

WEEK_MS = 7 * 24 * 3600 * 1000


def _get_json(session: requests.Session, url: str, retries: int = 6):
    """GET JSON with exponential backoff (the connection can be flaky)."""
    last_err = None
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001 - retry on any transport error
            last_err = exc
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"failed after {retries} attempts: {url}") from last_err


def _fetch_chunk(args):
    session, filter_id, ts, out_dir = args
    path = out_dir / str(filter_id) / f"{filter_id}_DE_hour_{ts}.json"
    if path.exists() and path.stat().st_size > 0:
        return filter_id, ts, "cached"
    url = f"{BASE}/{filter_id}/DE/{filter_id}_DE_hour_{ts}.json"
    payload = _get_json(session, url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return filter_id, ts, "downloaded"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2021-01-01", help="first Berlin date, YYYY-MM-DD")
    ap.add_argument("--end", default="2026-12-11", help="last Berlin date, YYYY-MM-DD")
    ap.add_argument("--out", default="data/raw", help="cache directory")
    ap.add_argument("--workers", type=int, default=4, help="modest concurrency")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Berlin dates -> generous UTC window; exact trimming happens in build_dataset.
    start_ms = int(datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc).timestamp() * 1000) - 2 * 86400_000
    end_ms = int(datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc).timestamp() * 1000) + 2 * 86400_000

    session = requests.Session()
    session.headers["User-Agent"] = "german-price-forecasting-portfolio/0.1 (research)"

    jobs = []
    manifest = {"start": args.start, "end": args.end, "series": {}}
    for filter_id, name in SERIES.items():
        index = _get_json(session, f"{BASE}/{filter_id}/DE/index_hour.json")
        chunks = [t for t in index["timestamps"] if start_ms - WEEK_MS < t < end_ms]
        manifest["series"][name] = {"filter": filter_id, "chunks": len(chunks)}
        jobs.extend((session, filter_id, ts, out_dir) for ts in chunks)
        print(f"{name:24s} filter={filter_id:<5d} chunks={len(chunks)}")

    counts = {"cached": 0, "downloaded": 0}
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_fetch_chunk, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                _, _, status = fut.result()
                counts[status] += 1
            except Exception as exc:  # noqa: BLE001
                failures.append(str(exc))
            if i % 250 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} chunks done "
                      f"(downloaded={counts['downloaded']}, cached={counts['cached']}, failed={len(failures)})")

    manifest["counts"] = counts
    manifest["failures"] = failures
    manifest["fetched_at_utc"] = datetime.now(timezone.utc).isoformat()
    (out_dir / "download_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(counts), "failures:", len(failures))
    if failures:
        raise SystemExit(f"{len(failures)} chunks failed; re-run to retry (cache is kept)")


if __name__ == "__main__":
    main()

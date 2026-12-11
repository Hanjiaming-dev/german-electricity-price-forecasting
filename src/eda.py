"""Exploratory analysis: coverage, price distribution, patterns, drivers.

Writes charts (SVG) and eda_summary.json into --out (default results/).
Actual load/generation is used here for description only, never as a feature.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import load_dataset

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/hourly.csv.gz")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    berlin = df.index.tz_convert("Europe/Berlin")
    df["year"] = berlin.year
    df["hour"] = berlin.hour
    df["dow"] = berlin.day_of_week
    price = df["price_eur_mwh"]

    summary = {
        "rows": int(len(df)),
        "coverage_berlin": [df["timestamp_berlin"].iloc[0], df["timestamp_berlin"].iloc[-1]],
        "missing_per_column": {c: int(df[c].isna().sum()) for c in df.columns
                               if df[c].dtype.kind == "f"},
        "price_eur_mwh": {
            "mean": float(price.mean()), "median": float(price.median()),
            "std": float(price.std()), "min": float(price.min()), "max": float(price.max()),
            "p01": float(price.quantile(0.01)), "p99": float(price.quantile(0.99)),
            "negative_hours": int((price < 0).sum()),
            "negative_share": float((price < 0).mean()),
            "zero_hours": int((price == 0).sum()),
        },
        "negative_share_by_year": {int(y): float((g < 0).mean())
                                   for y, g in price.groupby(df["year"])},
        "mean_price_by_year": {int(y): float(g.mean()) for y, g in price.groupby(df["year"])},
        "corr_with_price": {
            c: float(df[c].corr(price)) for c in
            ["fc_load_mw", "fc_wind_solar_mw", "fc_residual_load_mw", "fc_renewable_share",
             "act_load_mw", "act_residual_load_mw"]
        },
        "forecast_vs_actual_mae_mw": {
            "load": float((df["fc_load_mw"] - df["act_load_mw"]).abs().mean()),
            "wind_solar": float((df["fc_wind_solar_mw"] -
                                 (df["act_wind_onshore_mw"] + df["act_wind_offshore_mw"]
                                  + df["act_solar_mw"])).abs().mean()),
        },
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # 1) Monthly mean price + negative-price share
    monthly = df.groupby(berlin.strftime("%Y-%m")).agg(
        mean_price=("price_eur_mwh", "mean"),
        neg_share=("price_eur_mwh", lambda s: (s < 0).mean() * 100))
    monthly.index = pd.PeriodIndex(monthly.index, freq="M").to_timestamp()
    fig, ax1 = plt.subplots(figsize=(10, 3.6))
    ax1.plot(monthly.index, monthly["mean_price"], color="#1f4e79", lw=1.6)
    ax1.set_ylabel("monthly mean price (EUR/MWh)")
    ax2 = ax1.twinx()
    ax2.bar(monthly.index, monthly["neg_share"], width=22, color="#c0504d", alpha=0.45)
    ax2.set_ylabel("negative-price hours (%)")
    ax1.set_title("German day-ahead price: monthly mean and negative-price frequency")
    fig.tight_layout(); fig.savefig(out / "fig1_monthly_price.svg"); plt.close(fig)

    # 2) Price distribution (clipped for readability)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(price.clip(-100, 400), bins=100, color="#1f4e79")
    ax.axvline(0, color="#c0504d", lw=1.4)
    ax.set_xlabel("day-ahead price (EUR/MWh, clipped to [-100, 400])")
    ax.set_ylabel("hours")
    ax.set_title(f"Price distribution, {df['year'].min()}-{df['year'].max()} "
                 f"({summary['price_eur_mwh']['negative_share']:.1%} of hours negative)")
    fig.tight_layout(); fig.savefig(out / "fig2_price_distribution.svg"); plt.close(fig)

    # 3) Hourly profile by year group
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for label, years in [("2021", [2021]), ("2022 (energy crisis)", [2022]),
                         ("2023-2024", [2023, 2024]), ("2025-2026", [2025, 2026])]:
        sub = df[df["year"].isin(years)]
        if len(sub):
            ax.plot(sub.groupby("hour")["price_eur_mwh"].mean(), marker="o", ms=3, label=label)
    ax.set_xlabel("hour of day (Europe/Berlin)"); ax.set_ylabel("mean price (EUR/MWh)")
    ax.set_xticks(range(0, 24, 2)); ax.legend(frameon=False)
    ax.set_title("Average daily price shape: solar midday dip deepens over time")
    fig.tight_layout(); fig.savefig(out / "fig3_hourly_profile.svg"); plt.close(fig)

    # 4) Forecast residual load vs price (binned means + scatter sample)
    sample = df.sample(min(6000, len(df)), random_state=0)
    bins = pd.qcut(df["fc_residual_load_mw"], 40)
    binned = df.groupby(bins, observed=True).agg(
        x=("fc_residual_load_mw", "mean"), y=("price_eur_mwh", "mean"),
        neg=("price_eur_mwh", lambda s: (s < 0).mean()))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.scatter(sample["fc_residual_load_mw"] / 1000, sample["price_eur_mwh"].clip(-150, 500),
               s=3, alpha=0.25, color="#7f7f7f")
    ax.plot(binned["x"] / 1000, binned["y"], color="#1f4e79", lw=2.2, label="binned mean")
    ax.axhline(0, color="#c0504d", lw=1.2)
    ax.set_xlim(-15, 70)
    ax.set_xlabel("forecast residual load (GW) = forecast load - forecast wind & solar")
    ax.set_ylabel("day-ahead price (EUR/MWh, clipped)")
    ax.legend(frameon=False)
    ax.set_title("Residual load is the main price-formation driver")
    fig.tight_layout(); fig.savefig(out / "fig4_residual_vs_price.svg"); plt.close(fig)

    # 5) Weekday/weekend + seasonal pattern
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[0].bar(dow_names, df.groupby("dow")["price_eur_mwh"].mean(), color="#1f4e79")
    axes[0].set_title("Mean price by weekday"); axes[0].set_ylabel("EUR/MWh")
    axes[1].bar(range(1, 13), df.groupby(berlin.month)["price_eur_mwh"].mean(), color="#1f4e79")
    axes[1].set_xticks(range(1, 13)); axes[1].set_title("Mean price by month")
    fig.tight_layout(); fig.savefig(out / "fig5_weekday_month.svg"); plt.close(fig)

    print("charts written to", out)


if __name__ == "__main__":
    main()

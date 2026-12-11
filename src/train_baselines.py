"""Phase-1 baselines with a strict time-based split (no shuffling).

Models: lag-24 naive, lag-168 seasonal naive, Ridge, HistGradientBoosting.
Primary metric MAE; also RMSE, median AE, bias, and negative-price
classification (predicted price < 0 vs actual price < 0).
Writes metrics, error analysis, importance and charts into --out.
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import FEATURES, TARGET, add_features, load_dataset, split_masks

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
ONEHOT = ["hour", "dow", "month"]


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    neg_y, neg_p = y < 0, pred < 0
    tp = int((neg_y & neg_p).sum()); fp = int((~neg_y & neg_p).sum()); fn = int((neg_y & ~neg_p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "median_ae": float(np.median(np.abs(err))),
        "bias": float(np.mean(err)),
        "neg_price_prevalence": float(neg_y.mean()),
        "neg_precision": float(precision),
        "neg_recall": float(recall),
        "neg_f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/hourly.csv.gz")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = add_features(load_dataset(args.data))
    train_m, val_m, test_m = split_masks(df)
    usable = df[FEATURES + [TARGET]].notna().all(axis=1)
    splits = {"train": df[train_m & usable], "validation": df[val_m & usable],
              "test": df[test_m & usable]}
    print({k: len(v) for k, v in splits.items()})

    numeric = [c for c in FEATURES if c not in ONEHOT]
    ridge = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ONEHOT),
        ])),
        ("model", Ridge(alpha=10.0)),
    ])
    hgb = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=600, learning_rate=0.05,
        max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=False, random_state=0)

    models = {"ridge": ridge, "hist_gradient_boosting": hgb}
    preds: dict[str, dict[str, np.ndarray]] = {}
    for name, model in models.items():
        model.fit(splits["train"][FEATURES], splits["train"][TARGET])
        preds[name] = {s: model.predict(d[FEATURES]) for s, d in splits.items()}
    for lag_col, name in [("price_lag_24", "naive_lag24"), ("price_lag_168", "naive_lag168")]:
        preds[name] = {s: d[lag_col].to_numpy() for s, d in splits.items()}

    rows = []
    for name, by_split in preds.items():
        for split in ("validation", "test"):
            rows.append({"model": name, "split": split,
                         **metrics(splits[split][TARGET].to_numpy(), by_split[split])})
    table = pd.DataFrame(rows).sort_values(["split", "mae"])
    table.to_csv(out / "baseline_metrics.csv", index=False)
    print(table.round(3).to_string(index=False))

    best = table[table["split"] == "validation"].iloc[0]["model"]
    if best.startswith("naive"):
        best = "hist_gradient_boosting"
    eval_df = pd.concat([splits["validation"], splits["test"]]).copy()
    eval_df["pred"] = np.concatenate([preds[best]["validation"], preds[best]["test"]])
    eval_df["abs_err"] = (eval_df["pred"] - eval_df[TARGET]).abs()
    berlin = eval_df.index.tz_convert("Europe/Berlin")
    eval_df["year"], eval_df["month_num"], eval_df["hour_num"] = berlin.year, berlin.month, berlin.hour

    error = {
        "best_model_by_validation_mae": best,
        "mae_by_year": {int(y): float(g["abs_err"].mean()) for y, g in eval_df.groupby("year")},
        "mae_by_month": {int(m): float(g["abs_err"].mean()) for m, g in eval_df.groupby("month_num")},
        "mae_by_hour": {int(h): float(g["abs_err"].mean()) for h, g in eval_df.groupby("hour_num")},
        "mae_negative_hours": float(eval_df.loc[eval_df[TARGET] < 0, "abs_err"].mean()),
        "mae_top_decile_price": float(
            eval_df.loc[eval_df[TARGET] >= eval_df[TARGET].quantile(0.9), "abs_err"].mean()),
        "mae_middle_80pct_price": float(eval_df.loc[
            eval_df[TARGET].between(eval_df[TARGET].quantile(0.1),
                                   eval_df[TARGET].quantile(0.9)), "abs_err"].mean()),
    }
    (out / "error_analysis.json").write_text(json.dumps(error, indent=2))
    print(json.dumps(error, indent=2))

    # Permutation importance (HGB, validation subsample) + Ridge coefficients.
    val = splits["validation"]
    sub = val.sample(min(4000, len(val)), random_state=0)
    imp = permutation_importance(hgb, sub[FEATURES], sub[TARGET],
                                 n_repeats=3, random_state=0,
                                 scoring="neg_mean_absolute_error")
    pd.DataFrame({"feature": FEATURES, "mae_increase": imp.importances_mean}) \
        .sort_values("mae_increase", ascending=False) \
        .to_csv(out / "permutation_importance.csv", index=False)

    prep = ridge.named_steps["prep"]
    cat_names = list(prep.named_transformers_["cat"].get_feature_names_out(ONEHOT))
    coef = pd.DataFrame({"feature": numeric + cat_names,
                         "coefficient": ridge.named_steps["model"].coef_})
    coef.reindex(coef["coefficient"].abs().sort_values(ascending=False).index) \
        .to_csv(out / "ridge_coefficients.csv", index=False)

    # Predictions for the phase-2 comparison (validation + test).
    pred_out = eval_df[["timestamp_berlin", "date_berlin", TARGET]].copy()
    for name in preds:
        pred_out[f"pred_{name}"] = np.concatenate([preds[name]["validation"], preds[name]["test"]])
    pred_out.to_csv(out / "baseline_predictions.csv")

    # Charts: MAE by month (best model) and a sample test week.
    monthly = eval_df.groupby(eval_df["date_berlin"].str[:7])["abs_err"].mean()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(range(len(monthly)), monthly.values, color="#1f4e79")
    ax.set_xticks(range(0, len(monthly), 2))
    ax.set_xticklabels(monthly.index[::2], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("MAE (EUR/MWh)")
    ax.set_title(f"{best}: monthly MAE on validation (2025) + test (2026)")
    fig.tight_layout(); fig.savefig(out / "fig6_monthly_mae.svg"); plt.close(fig)

    test = splits["test"].copy()
    test["pred"] = preds[best]["test"]
    week = test.iloc[-24 * 14:]  # last two weeks of the test period
    # Reindex to a continuous hourly grid so data gaps break the line
    # instead of being bridged by a misleading straight segment.
    week = week.reindex(pd.date_range(week.index.min(), week.index.max(),
                                      freq="h", tz="UTC"))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(week.index, week[TARGET], lw=1.4, label="actual")
    ax.plot(week.index, week["pred"], lw=1.2, label=f"predicted ({best})")
    fig.autofmt_xdate(rotation=30)
    ax.axhline(0, color="#c0504d", lw=1)
    ax.set_ylabel("EUR/MWh"); ax.legend(frameon=False)
    ax.set_title("Actual vs predicted price, last 14 days of test period (UTC axis)")
    fig.tight_layout(); fig.savefig(out / "fig7_actual_vs_pred.svg"); plt.close(fig)

    summary = {"split_sizes": {k: int(len(v)) for k, v in splits.items()},
               "split_ranges_berlin": {k: [v["timestamp_berlin"].iloc[0],
                                           v["timestamp_berlin"].iloc[-1]]
                                       for k, v in splits.items()},
               "features": FEATURES, "best_model_by_validation_mae": best}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

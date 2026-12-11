# Forecasting German Day-Ahead Electricity Prices

Can the hourly German day-ahead electricity price be explained and forecast
from day-ahead forecasts of load and renewable generation, calendar effects,
and lagged prices? This project builds a reproducible pipeline on public
SMARD data (2021-2026), establishes honest non-neural baselines with a strict
time-based split, and compares them against GPU-trained neural networks
(MLP + causal TCN on a Kaggle Tesla T4).

- **Kaggle notebook (self-contained reproduction, GPU run):**
  https://www.kaggle.com/code/hastingshan/forecasting-german-day-ahead-electricity-prices
- **GitHub repository:**
  https://github.com/Hanjiaming-dev/german-electricity-price-forecasting

![Residual load vs day-ahead price](results/fig4_residual_vs_price.svg)

![Validation vs test MAE by model](results/fig8_model_comparison.svg)

> **Framing / leakage caveat.** This is a day-ahead *price-formation and
> scenario-forecasting* study, not a tradable trading system. The day-ahead
> auction for delivery day D clears around midday on D-1. Lagged prices
> (>= 24 h) and calendar features are unambiguously known by then. TSO
> load/wind/solar forecasts for day D are also published day-ahead, but
> SMARD archives them **without a publication vintage**, so I cannot prove
> the archived values are byte-identical to what was public before the
> auction. Results should be read with that caveat. Realised (actual)
> load/generation is used for EDA and error analysis only, never as a
> same-hour predictive feature.

## Data

- Source: [SMARD](https://www.smard.de) public chart API, no authentication.
  **Data: Bundesnetzagentur | SMARD.de, licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).**
- Hourly series (SMARD filter IDs): day-ahead price DE-LU (4169, EUR/MWh),
  forecast load (411), forecast wind onshore (123), forecast wind offshore
  (3791), forecast solar (125), forecast wind+solar (5097), plus actuals for
  EDA (410, 4359, 4067, 1225, 4068). Load/generation in MW.
- Coverage after cleaning: **52,080 hourly rows, 2021-01-01 00:00 to
  2026-12-10 23:00 Europe/Berlin** (latest complete day when fetched on
  2026-12-11; 2026-12-11 was excluded because its wind/solar forecasts were
  not yet published).
- Timezones: SMARD timestamps are epoch milliseconds. The dataset index is
  UTC (continuous, no duplicates); Europe/Berlin local time is derived for
  calendar features. Berlin DST days have 23/25 local hours, which the UTC
  grid handles naturally.
- Data quality: the only gap is the price on **2026-11-21** (24 h missing in
  SMARD). All forecast/actual series are otherwise complete. Rows whose lag
  features touch the gap are dropped from modelling, not imputed.

## What the data looks like

- Mean price 120.8 EUR/MWh, median 99.1, range -500 to +936.9.
  **3.8% of hours (2,001 h) have negative prices**, rising from 0.8% in 2022
  to 6.5% in 2025 as solar capacity grows.
- Yearly mean price: 2021: 96.8, **2022: 235.4 (energy crisis)**, 2023: 95.2,
  2024: 78.5, 2025: 89.3, 2026 YTD: 130.1 EUR/MWh.
- Forecast residual load (forecast load minus forecast wind+solar) is the
  dominant price driver (correlation 0.58; renewable share -0.52). Prices
  collapse towards/below zero when residual load approaches zero and rise
  steeply at high residual load (merit-order effect, [`results/fig4_residual_vs_price.svg`](results/fig4_residual_vs_price.svg)).
- The daily shape has a deepening midday solar dip and an evening peak
  ([`results/fig3_hourly_profile.svg`](results/fig3_hourly_profile.svg)). Forecast accuracy itself: load MAE ~2.1 GW,
  wind+solar MAE ~1.6 GW against actuals.

## Method

Features (24): forecast load/wind/solar, derived forecast residual load and
renewable share; calendar (hour, weekday, month, weekend, German federal
holiday, cyclical encodings); lagged prices (24/48/168 h), rolling mean/std
of prices shifted >= 24 h, lagged forecast residual load. No shuffling
anywhere.

Time-based split: **train 2021-2024 (34,873 h), validation 2025 (8,760 h),
test 2026-01-01 to 2026-12-10 (8,041 h)**.

Baselines: naive lag-24, seasonal naive lag-168, Ridge (one-hot calendar),
HistGradientBoosting (absolute-error loss). Phase 2 adds a PyTorch MLP on the
same 24 tabular features and a causal TCN over 72-hour windows (price channel
shifted 24 h), trained on a Kaggle Tesla T4 with seed 0 and early stopping on
validation loss only. Primary metric: MAE.

## Results (EUR/MWh)

| Model | Val MAE | Val RMSE | Test MAE | Test RMSE | Test median AE | Test neg-price F1 |
|---|---|---|---|---|---|---|
| Naive lag-24 | 25.97 | 40.45 | 35.53 | 59.15 | 20.25 | 0.52 |
| Naive lag-168 | 32.83 | 49.33 | 47.37 | 75.79 | 28.88 | 0.40 |
| Ridge | 17.60 | 24.41 | **21.21** | **37.67** | **14.74** | 0.70 |
| HistGradientBoosting | **13.26** | 21.31 | 25.33 | 41.67 | 15.12 | **0.72** |
| MLP (GPU) | 13.46 | 21.34 | 24.11 | 39.50 | 15.19 | 0.71 |
| TCN (GPU) | 13.30 | **20.85** | 24.64 | 39.32 | 16.69 | 0.68 |

Negative-price prevalence: 6.5% (validation), 5.7% (test).

Key findings:

1. **Forecast residual load dominates.** Permuting it raises validation MAE
   by ~24.6 EUR/MWh, far ahead of lag-24 price (~7.7) and lagged residual
   load (~6.2). The model has essentially learned the merit-order curve.
2. **Distribution shift hurts the flexible model most.** Gradient boosting
   wins clearly on 2025 but degrades on 2026 (MAE 13.3 -> 25.3, bias
   -14.0 EUR/MWh): 2026 prices shifted up (mean 130 vs 89 in 2025, with an
   autumn spike), and a tree model cannot extrapolate beyond its training
   price range. The linear Ridge extrapolates and wins the test year.
   This is the single most instructive result of phase 1.
3. **Neural networks mitigated, but did not solve, the regime shift.** Both
   networks nearly matched gradient boosting on 2025 validation (TCN 13.30,
   MLP 13.46 vs 13.26) and beat it on the 2026 test year (MLP 24.11, TCN
   24.64 vs 25.33), but neither came close to Ridge (21.21). The bias column
   tells the story: the MLP under-predicted 2026 by 14.01 EUR/MWh on average,
   essentially the same systematic failure as gradient boosting (-14.03),
   while the TCN's bias was smaller (-9.45) but still large. Flexible
   non-linear models learned the 2021-2024 price-formation curve very well;
   when the price level shifted up in 2026, they anchored too strongly to
   the old regime. Non-linearity was not the binding constraint —
   extrapolation under distribution shift was.
4. **Errors concentrate where physics is hardest:** evening ramp hours
   (19:00-20:00 MAE ~24), autumn/winter months, negative-price hours
   (MAE 18.1) and the top price decile (MAE 47.9 vs 15.7 in the middle 80%).

Full metrics, error breakdowns and predictions are in `results/`.

## Phase 2 (GPU neural networks, completed 2026-12-11)

`phase2/train_torch.py` trains a PyTorch MLP (tabular features) and a causal
TCN (72 h window; price channel shifted 24 h to prevent leakage) on the
identical splits/features. The verified run executed on a Kaggle Tesla T4
(PyTorch 2.11.0+cu130, seed 0, early stopping on validation Huber loss; MLP
best epoch 19, TCN best epoch 13; notebook runtime ~200 s). Metrics and
predictions are in `results/phase2_metrics.json`,
`results/phase2_predictions.csv`, and the combined
`results/all_metrics.csv`; the model-comparison chart is
[`results/fig8_model_comparison.svg`](results/fig8_model_comparison.svg). A self-contained Kaggle notebook that
downloads the SMARD data and reproduces baselines + phase 2 end to end is in
`kaggle/` and published on Kaggle: https://www.kaggle.com/code/hastingshan/forecasting-german-day-ahead-electricity-prices

Answer to the phase-1 question: no — the neural networks did not combine
boosting's non-linearity with Ridge's extrapolation. They improved on
boosting in the shifted 2026 regime but remained clearly behind the linear
model, with substantial negative bias. See finding 3 above.

## Reproduce

```bash
pip install -r requirements.txt
python src/download_data.py --start 2021-01-01 --end 2026-12-11 --out data/raw
python src/build_dataset.py --raw data/raw --out data/processed/hourly.csv.gz
python src/eda.py --data data/processed/hourly.csv.gz --out results
python src/train_baselines.py --data data/processed/hourly.csv.gz --out results
# phase 2 (needs PyTorch; GPU optional but intended):
python phase2/train_torch.py --data data/processed/hourly.csv.gz --out results_phase2
# or run kaggle/forecasting-german-day-ahead-electricity-prices.ipynb on
# Kaggle (GPU + internet on) for a fully self-contained reproduction.
```

Downloads are cached chunk-by-chunk, so re-runs only fetch missing weeks.

## Limitations

- Forecast-vintage caveat above; a tradable system would need archived
  forecast vintages (e.g. ENTSO-E transparency data with timestamps).
- No fuel/CO2 prices, interconnector flows or neighbouring-zone prices,
  which matter especially in high-price regimes (2022, autumn 2026).
- Single fixed split and a single seed for the neural networks;
  rolling-origin evaluation and seed averaging would give tighter
  uncertainty estimates. Hyperparameters are sensible defaults, not tuned
  on the test set.
- 24 h lags are UTC-based, so on the two DST transition days per year the
  "same local hour yesterday" is off by one hour.
- Federal holidays only; regional holidays ignored.
- This project was built with substantial AI coding assistance. The
  modelling choices, leakage controls, and interpretation are documented
  here so the author can check and defend them.

## Charts

All charts are in `results/` as SVG:
[monthly price](results/fig1_monthly_price.svg),
[price distribution](results/fig2_price_distribution.svg),
[daily profile](results/fig3_hourly_profile.svg),
[residual load vs price](results/fig4_residual_vs_price.svg),
[weekday/month pattern](results/fig5_weekday_month.svg),
[monthly MAE](results/fig6_monthly_mae.svg),
[actual vs predicted](results/fig7_actual_vs_pred.svg),
[model comparison](results/fig8_model_comparison.svg).
Predictions are in `results/baseline_predictions.csv` and
`results/phase2_predictions.csv`; metrics in `results/all_metrics.csv`,
`results/baseline_metrics.csv` and `results/phase2_metrics.json`.

## License and data attribution

- **Code** in this repository is licensed under the
  [Apache License 2.0](LICENSE), the same license as the Kaggle notebook.
- **Data** is not covered by the code license: the underlying SMARD data is
  **Bundesnetzagentur | SMARD.de**, licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Charts and
  prediction files in `results/` are derived from that data and carry the
  same attribution.

## 中文摘要（给 Jiaming）

这个项目用德国官方 SMARD 的公开数据（2021-2026 年、每小时一条、共
52,080 条），预测德国日前电价。核心逻辑是"残余负荷"：用电需求减去
风电光伏出力，剩下的部分要靠火电等可调电源补，残余负荷越高电价越贵，
接近零时电价甚至为负（2025 年有 6.5% 的小时是负电价）。

方法上严格按时间划分训练/验证/测试（2021-2024 / 2025 / 2026），不做
随机打乱，避免"偷看未来"。四个基线模型中，梯度提升在 2025 年验证集
最好（MAE 13.3 EUR/MWh），但在 2026 年测试集上被简单的线性 Ridge
反超（21.2 vs 25.3）：因为 2026 年电价整体上移，树模型无法外推到
训练数据没见过的价格区间。这是第一阶段最有价值的一个发现。

第二阶段已在 Kaggle 的 T4 显卡上完成：PyTorch 神经网络（MLP + TCN）
用完全相同的划分和特征与基线对比。MLP 验证集 MAE 13.46、测试集
24.11；TCN 验证集 13.30、测试集 24.64。两者在 2025 年接近梯度提升，
2026 年也优于梯度提升（25.33），但仍明显输给 Ridge（21.21），且
系统性低估（MLP 偏差 -14.01，TCN -9.45 EUR/MWh）。结论是：神经网络
缓解了但没有解决价格区间上移带来的外推问题。

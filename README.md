# Sensor Calibration & Drift Analysis

**Calibrating a low-cost chemical sensor array against a reference instrument using machine learning.**

This project investigates how well a model trained on early measurements estimates carbon monoxide (CO) in later measurements, when environmental conditions and sensor responses may have changed. It uses actual historical air-quality measurements, not simulated data or National MagLab measurements.

![Four-panel calibration evaluation showing predicted CO, weekly error, feature distribution shift, and the holdout time series.](results/calibration_report.png)

## Research question

Can multiple inexpensive sensors and environmental readings produce better CO estimates than a single-channel linear calibration, when tested on a later section of the measurement record?

A sensor calibration model maps current instrument readings to a reference measurement. This is **not** a future CO forecast.

## Dataset

The included unmodified CSV is the UCI Air Quality dataset, recorded in an Italian city in 2004–2005. It contains hourly metal-oxide sensor readings, reference-analyzer measurements, and temperature/humidity measurements. See [data attribution and license](data/README.md).

- **Target:** reference CO concentration (mg/m³).
- **Inputs:** five raw sensor channels plus temperature, relative humidity, and absolute humidity.
- **Cleaning:** the source's -200 missing-value sentinel is converted to NaN; rows without valid timestamps are removed; records are sorted by timestamp. Labels are never imputed.
- **Leakage prevention:** other reference analyzer outputs are excluded from model inputs. The first 80% of timestamped observations are allocated to training, the final 20% to testing, *before* removing missing target values. Baseline imputation and scaling are fitted using training data only. The nonlinear model handles missing features natively. No random train/test shuffle.
- **Record count:** 9,357 valid timestamped observations in the downloaded CSV; 5,893 labeled training records and 1,781 labeled holdout records. The holdout spans January 16 to April 4, 2005.

## Models and results

Three prespecified models are evaluated on exactly the same chronological holdout. Hyperparameters are fixed, not chosen by optimizing on the test period.

| Model | MAE (mg/m³) ↓ | RMSE (mg/m³) ↓ | R² ↑ |
|---|---:|---:|---:|
| Training median (no learned sensor calibration) | 1.044 | 1.375 | -0.002 |
| Single-channel Ridge regression | 0.615 | 0.869 | 0.600 |
| Multi-sensor gradient-boosted trees | **0.459** | **0.732** | **0.716** |

The multi-sensor model reduces MAE by about **25% relative to the single-channel Ridge baseline**. This comparison changes both model family and input set, so it cannot isolate which difference is responsible.

**How to read the diagnostics**

- **Calibration scatter:** closeness to the diagonal indicates agreement with the reference, not proof of out-of-sample generalization elsewhere.
- **Weekly holdout error:** the array model's overall mean signed error is +0.173 mg/m³ (prediction minus reference); the week ending January 23 had much larger MAE (1.047 mg/m³). Partial weeks have fewer observations; inspect counts in `results/weekly_error.csv`.
- **Feature shift:** mean values of the fourth sensor channel, absolute humidity and temperature moved by more than one training standard deviation. This difference is evidence of changing input distributions, not proof of intrinsic instrument drift. Weather and seasonal changes may explain part of it.
- **Time series:** compare estimates against the co-located reference analyzer over the held-out observation period.

## Run locally

Install [Python 3.12](https://www.python.org/downloads/) and open a terminal in this repository.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell (use instead of the preceding line):
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python calibrate.py
python -m unittest discover -s tests -v
```

No API key, GPU or network access is required once the dependencies are installed. The data is included. Use `python calibrate.py --help` to select a different CSV or output directory.

## Repository

```text
calibrate.py          # data cleaning, temporal splitting, models, evaluation, plots
data/
  AirQualityUCI.csv   # original public dataset
  README.md           # dataset source and license
results/
  metrics.json
  calibration_report.png
  holdout_predictions.csv
  weekly_error.csv
  input_shift.csv
tests/
  test_calibrate.py
.github/workflows/ci.yml
requirements.txt
```

## Limitations & next experiments

- Measurements are from one deployment; predictions are not validated on a new location, device, or modern sensor.
- Missing reference measurements are excluded, so reported accuracy applies only to labeled intervals.
- Input distribution changes do not establish the physical cause of sensor drift.
- The model is not a certified air-quality monitor. Do not use it for health or safety decisions.
- To isolate sensor fusion vs. model complexity, add a multi-input Ridge model and a single-channel tree model. Then select any new hyperparameters using rolling time-series validation on the *training period only*.
- Compare a recently recalibrated model with a static calibration using sequential windows and newly available reference labels.

## Discussion / interview

Be ready to explain why random shuffling makes a poor estimate of later-period performance, why reference-only features would be unavailable to a standalone instrument, and why a model's error changing over time is not proof of hardware degradation. Re-run the experiments, inspect the raw CSV and the residuals, and implement your own ablation before representing this work as your own independent research.

## Attribution

Vito, S. (2008). *Air Quality* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C59K5F. CC BY 4.0. No National MagLab affiliation or endorsement is implied.

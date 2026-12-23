"""Calibrate a metal-oxide sensor array against hourly reference CO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "CO(GT)"
FEATURES = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)",
            "PT08.S4(NO2)", "PT08.S5(O3)", "T", "RH", "AH"]
# Reference-instrument concentrations (other than the label) are deliberately
# omitted: they would not be available on a standalone low-cost sensor array.


def load_data(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=";", decimal=",")
    timestamp = pd.to_datetime(raw["Date"].astype(str) + " " + raw["Time"].astype(str),
                               format="%d/%m/%Y %H.%M.%S", errors="coerce")
    frame = raw[[TARGET, *FEATURES]].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace(-200, np.nan)  # UCI's missing-value marker
    frame["timestamp"] = timestamp
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    if frame["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in input")
    return frame.reset_index(drop=True)


def chronological_split(frame: pd.DataFrame):
    """Allocate first 80% of time records to train before discarding labels."""
    boundary = int(len(frame) * 0.8)
    train = frame.iloc[:boundary].dropna(subset=[TARGET]).copy()
    test = frame.iloc[boundary:].dropna(subset=[TARGET]).copy()
    if len(train) < 2 or len(test) < 2:
        raise ValueError("Insufficient labeled observations")
    return train, test


def score(y, predictions):
    return {"mae": float(mean_absolute_error(y, predictions)),
            "rmse": float(root_mean_squared_error(y, predictions)),
            "r2": float(r2_score(y, predictions)),
            "bias": float(np.mean(predictions - np.asarray(y)))}


def build_models():
    return {
        "median": (FEATURES, make_pipeline(SimpleImputer(strategy="median"),
                                          DummyRegressor(strategy="median"))),
        "one_sensor_ridge": ([FEATURES[0]], make_pipeline(SimpleImputer(strategy="median"),
                                                          StandardScaler(), Ridge(alpha=1.0))),
        "array_gradient_boosting": (FEATURES, HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=30,
            learning_rate=0.06, random_state=42, early_stopping=False)),
    }


def evaluate(train, test):
    results = {}
    predictions = pd.DataFrame({"timestamp": test["timestamp"], "reference": test[TARGET]})
    for name, (columns, model) in build_models().items():
        model.fit(train[columns], train[TARGET])
        predictions[name] = model.predict(test[columns]).clip(min=0)
        results[name] = score(test[TARGET], predictions[name])
    return results, predictions


def analyze(train, test, predictions, out):
    model = "array_gradient_boosting"
    weekly = predictions.set_index("timestamp").assign(
        residual=lambda d: d[model] - d["reference"],
        absolute_error=lambda d: (d[model] - d["reference"]).abs()
    ).resample("W").agg(mae=("absolute_error", "mean"), bias=("residual", "mean"),
                         count=("reference", "size"))
    weekly.to_csv(out / "weekly_error.csv")

    shifts = ((test[FEATURES].mean() - train[FEATURES].mean()) /
              train[FEATURES].std().replace(0, np.nan))
    drift = pd.DataFrame({"standardized_mean_shift": shifts,
                          "train_missing_fraction": train[FEATURES].isna().mean(),
                          "test_missing_fraction": test[FEATURES].isna().mean()})
    drift.to_csv(out / "input_shift.csv")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle("CO sensor calibration | chronological holdout", fontsize=17, weight="bold")
    ax[0, 0].scatter(predictions["reference"], predictions[model], alpha=.25, s=12, color="#2563eb")
    lim = max(predictions["reference"].max(), predictions[model].max())
    ax[0, 0].plot([0, lim], [0, lim], color="#64748b", linestyle="--")
    ax[0, 0].set(xlabel="Reference CO (mg/m³)", ylabel="Predicted CO (mg/m³)", title="Calibration on later observations")
    ax[0, 1].plot(weekly.index, weekly["mae"], marker="o", color="#2563eb", label="MAE")
    ax[0, 1].plot(weekly.index, weekly["bias"], marker="o", color="#ea580c", label="Signed bias")
    ax[0, 1].axhline(0, color="#64748b", linewidth=1)
    ax[0, 1].set(title="Weekly error & bias", ylabel="CO error (mg/m³)")
    ax[0, 1].legend()
    ax[0, 1].tick_params(axis="x", rotation=35)
    ax[1, 0].barh(shifts.index, shifts, color=np.where(shifts > 0, "#2563eb", "#ea580c"))
    ax[1, 0].set(title="Input distribution shift", xlabel="Mean change / training standard deviation")
    ax[1, 1].plot(predictions["timestamp"], predictions["reference"], color="#94a3b8", alpha=.8, label="Reference")
    ax[1, 1].plot(predictions["timestamp"], predictions[model], color="#2563eb", alpha=.7, label="Model")
    ax[1, 1].set(title="Holdout time series", ylabel="CO (mg/m³)")
    ax[1, 1].tick_params(axis="x", rotation=35)
    ax[1, 1].legend()
    fig.savefig(out / "calibration_report.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/AirQualityUCI.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load_data(args.data)
    train, test = chronological_split(frame)
    metrics, predictions = evaluate(train, test)
    report = {"raw_timestamped_rows": len(frame), "labeled_train_rows": len(train),
              "labeled_test_rows": len(test), "train_start": str(train.timestamp.min()),
              "train_end": str(train.timestamp.max()),
              "test_start": str(test.timestamp.min()), "test_end": str(test.timestamp.max()),
              "models": metrics}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    predictions.to_csv(args.output / "holdout_predictions.csv", index=False)
    analyze(train, test, predictions, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

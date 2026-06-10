"""Diagnose RSS contribution on the v3/v6 future-stability benchmark."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str((Path("results/logs/matplotlib_cache")).resolve()))

import matplotlib

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import scipy
import sklearn

from src.experiments.berlin_cellular_dqi_downlink import (
    ANALYSIS_COLUMNS,
    FULL_FEATURES,
    METADATA_COLUMNS,
    RANDOM_SEED,
    RANKING_TARGET_COLUMN,
    TARGET_COLUMN,
    fit_predict_model,
    load_samples,
    split_samples,
    to_jsonable,
)
from src.experiments.berlin_cellular_dqi_downlink_v2_baseline_ci import group_size_distribution
from src.experiments.berlin_cellular_dqi_downlink_v3_future_stability import (
    FUTURE_TARGET_COLUMN,
    FUTURE_THROUGHPUT_COLUMN,
    PRIMARY_HORIZON,
    add_future_labels,
    evaluate_future_predictions,
    rows_for_horizon,
)
from src.experiments.berlin_cellular_dqi_downlink_v6_feature_subset_future_stability import (
    aggregate_future_group_metrics,
    fast_bootstrap_confidence_intervals,
    future_group_metric_frame,
    model_frames_for_future_target,
)


RUN_ID = "berlin_cellular_dqi_downlink_v8_rss_future_contribution"
TABLE_DIR = Path("reports/tables/2026-06-10_v8_rss_diagnostics")
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "snr_only": ("snr_db",),
    "rss_only": ("rss_dbm",),
    "bandwidth_only": ("bandwidth_mhz",),
    "snr_rss": ("snr_db", "rss_dbm"),
    "snr_bw": ("snr_db", "bandwidth_mhz"),
    "rss_bw": ("rss_dbm", "bandwidth_mhz"),
    "snr_rss_bw": ("snr_db", "rss_dbm", "bandwidth_mhz"),
    "snr_bw_cci": ("snr_db", "bandwidth_mhz", "cci"),
    "snr_rss_bw_cci": ("snr_db", "rss_dbm", "bandwidth_mhz", "cci"),
}
PAIRED_COMPARISONS = (
    ("ridge_snr_rss", "ridge_snr_only"),
    ("ridge_rss_bw", "ridge_bandwidth_only"),
    ("ridge_snr_rss_bw", "ridge_snr_bw"),
    ("ridge_snr_rss_bw_cci", "ridge_snr_bw_cci"),
)
DELTA_METRICS = ("mae", "ranking_accuracy", "top1_gain_vs_random_mbps", "mean_regret_mbps")
PAPER_RUNS = (
    "ridge_snr_only",
    "ridge_rss_only",
    "ridge_bandwidth_only",
    "ridge_snr_bw",
    "ridge_rss_bw",
    "ridge_snr_rss",
    "ridge_snr_rss_bw",
    "ridge_snr_bw_cci",
    "ridge_snr_rss_bw_cci",
)


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    bootstrap_ci_table_path: Path
    paired_delta_ci_table_path: Path
    group_size_table_path: Path
    paper_table_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet"))
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--holdout-device", default="pc4")
    parser.add_argument("--min-holdout-rows", type=int, default=1000)
    parser.add_argument("--min-ranking-groups", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=PRIMARY_HORIZON)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    run_id = args.run_id
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{run_id}_predictions.csv",
        metrics_table_path=TABLE_DIR / f"{run_id}_metrics.csv",
        bootstrap_ci_table_path=TABLE_DIR / f"{run_id}_bootstrap_ci.csv",
        paired_delta_ci_table_path=TABLE_DIR / f"{run_id}_paired_delta_ci.csv",
        group_size_table_path=TABLE_DIR / f"{run_id}_group_sizes.csv",
        paper_table_path=TABLE_DIR / f"{run_id}_paper_table.csv",
    )


def metric_values(group_metrics: pd.DataFrame, metric: str) -> np.ndarray:
    if metric == "mae":
        return (
            group_metrics["abs_error_sum"].to_numpy(dtype=float)
            / group_metrics["row_count"].replace(0, np.nan).to_numpy(dtype=float)
        )
    if metric == "ranking_accuracy":
        return group_metrics["ranking_accuracy"].to_numpy(dtype=float)
    if metric == "top1_gain_vs_random_mbps":
        return group_metrics["top1_gain_vs_random_mbps"].to_numpy(dtype=float)
    if metric == "mean_regret_mbps":
        return group_metrics["regret_mbps"].to_numpy(dtype=float)
    raise KeyError(metric)


def paired_delta_confidence_intervals(
    predictions: pd.DataFrame,
    prediction_columns: tuple[str, ...],
    point_metrics: dict[str, dict[str, Any]],
    n_bootstrap: int,
    seed: int,
    horizon: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + horizon + 7103)
    per_group = {
        column: future_group_metric_frame(predictions, column).set_index("timestamp")
        for column in prediction_columns
    }
    rows: list[dict[str, Any]] = []
    for left, right in PAIRED_COMPARISONS:
        if left not in per_group or right not in per_group:
            continue
        common = per_group[left].index.intersection(per_group[right].index)
        if len(common) < 2:
            continue
        left_frame = per_group[left].loc[common]
        right_frame = per_group[right].loc[common]
        for metric in DELTA_METRICS:
            left_values = metric_values(left_frame, metric)
            right_values = metric_values(right_frame, metric)
            delta = left_values - right_values
            delta = delta[np.isfinite(delta)]
            if len(delta) < 2:
                continue
            sampled = rng.integers(0, len(delta), size=(n_bootstrap, len(delta)))
            samples = np.nanmean(delta[sampled], axis=1)
            point_delta = point_metrics[left][metric] - point_metrics[right][metric]
            rows.append(
                {
                    "horizon_seconds": horizon,
                    "left_run": left,
                    "right_run": right,
                    "metric": metric,
                    "point_delta_left_minus_right": point_delta,
                    "ci_low": float(np.nanpercentile(samples, 2.5)),
                    "ci_high": float(np.nanpercentile(samples, 97.5)),
                    "bootstrap_samples": n_bootstrap,
                    "paired_groups": int(len(delta)),
                    "direction": "negative_better" if metric in {"mae", "mean_regret_mbps"} else "positive_better",
                }
            )
    return pd.DataFrame(rows)


def build_paper_table(metrics: pd.DataFrame, delta_ci: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    top1_delta = delta_ci[delta_ci["metric"] == "top1_gain_vs_random_mbps"].copy()
    delta_by_left = {
        row["left_run"]: row
        for _, row in top1_delta.iterrows()
    }
    for run in PAPER_RUNS:
        if run not in set(metrics["run"]):
            continue
        row = metrics[metrics["run"] == run].iloc[0]
        delta_row = delta_by_left.get(run)
        rows.append(
            {
                "run": run,
                "features": row["features"],
                "mse": float(row["mse"]),
                "mae": float(row["mae"]),
                "pearson": float(row["pearson"]),
                "spearman": float(row["spearman"]),
                "ranking_accuracy": float(row["ranking_accuracy"]),
                "top1_gain_vs_random_mbps": float(row["top1_gain_vs_random_mbps"]),
                "mean_regret_mbps": float(row["mean_regret_mbps"]),
                "rss_top1_delta_vs_no_rss_mbps": float(delta_row["point_delta_left_minus_right"]) if delta_row is not None else float("nan"),
                "rss_top1_delta_ci_low": float(delta_row["ci_low"]) if delta_row is not None else float("nan"),
                "rss_top1_delta_ci_high": float(delta_row["ci_high"]) if delta_row is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    paths = make_paths(args)
    for path in (
        paths.config_path,
        paths.metrics_json_path,
        paths.predictions_path,
        paths.metrics_table_path,
        paths.bootstrap_ci_table_path,
        paths.paired_delta_ci_table_path,
        paths.group_size_table_path,
        paths.paper_table_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    df = load_samples(paths.input_path)
    train_raw, test_raw, split_info = split_samples(
        df,
        holdout_device=args.holdout_device,
        min_holdout_rows=args.min_holdout_rows,
        min_ranking_groups=args.min_ranking_groups,
    )
    horizons = (int(args.horizon),)
    train = add_future_labels(train_raw, horizons)
    test = add_future_labels(test_raw, horizons)
    train_h = rows_for_horizon(train, args.horizon)
    test_h = rows_for_horizon(test, args.horizon)
    train_model, test_model = model_frames_for_future_target(train_h, test_h)

    base_columns = list(
        dict.fromkeys(
            list(METADATA_COLUMNS)
            + [TARGET_COLUMN, RANKING_TARGET_COLUMN, FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN]
            + list(FULL_FEATURES)
            + list(ANALYSIS_COLUMNS)
        )
    )
    predictions = test_model.loc[:, base_columns].copy()
    predictions["horizon_seconds"] = args.horizon
    model_details: dict[str, Any] = {}
    metadata_rows: list[dict[str, Any]] = []

    for subset_name, features in FEATURE_SETS.items():
        run = f"ridge_{subset_name}"
        y_pred, model_info = fit_predict_model(
            train_model,
            test_model,
            model_name="ridge",
            features=features,
            seed=args.seed,
            max_mlp_iter=1,
        )
        predictions[run] = y_pred
        model_details[run] = {"target": "future_target", **model_info}
        metadata_rows.append(
            {
                "run": run,
                "model_name": "ridge",
                "feature_subset": subset_name,
                "features": ",".join(features),
            }
        )

    metrics_rows: list[dict[str, Any]] = []
    point_metrics: dict[str, dict[str, Any]] = {}
    for meta in metadata_rows:
        run = str(meta["run"])
        metrics = evaluate_future_predictions(predictions, run)
        metrics_rows.append({"horizon_seconds": args.horizon, **meta, **metrics})
        point_metrics[run] = metrics
    metrics_table = pd.DataFrame(metrics_rows)
    prediction_columns = tuple(str(row["run"]) for row in metadata_rows)

    bootstrap_ci = fast_bootstrap_confidence_intervals(
        predictions=predictions,
        horizon=args.horizon,
        prediction_columns=prediction_columns,
        point_metrics=point_metrics,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
    )
    delta_ci = paired_delta_confidence_intervals(
        predictions=predictions,
        prediction_columns=prediction_columns,
        point_metrics=point_metrics,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
        horizon=args.horizon,
    )
    group_sizes = pd.concat(
        [
            group_size_distribution(train_h, "train").assign(horizon_seconds=args.horizon),
            group_size_distribution(test_h, "test").assign(horizon_seconds=args.horizon),
        ],
        ignore_index=True,
    )
    paper_table = build_paper_table(metrics_table, delta_ci)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "horizon_seconds": args.horizon,
        "split": split_info,
        "feature_sets": {key: list(value) for key, value in FEATURE_SETS.items()},
        "paired_comparisons": [{"left_run": left, "right_run": right} for left, right in PAIRED_COMPARISONS],
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resample_unit": "timestamp_group",
            "confidence_interval": "percentile 95%",
        },
        "versions": {
            "python_packages": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
            }
        },
    }
    metrics_json = {
        "config": config,
        "model_details": model_details,
        "metrics": metrics_table.to_dict(orient="records"),
        "bootstrap_ci": bootstrap_ci.to_dict(orient="records"),
        "paired_delta_ci": delta_ci.to_dict(orient="records"),
        "paper_table": paper_table.to_dict(orient="records"),
    }

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions.to_csv(paths.predictions_path, index=False)
    metrics_table.to_csv(paths.metrics_table_path, index=False)
    bootstrap_ci.to_csv(paths.bootstrap_ci_table_path, index=False)
    delta_ci.to_csv(paths.paired_delta_ci_table_path, index=False)
    group_sizes.to_csv(paths.group_size_table_path, index=False)
    paper_table.to_csv(paths.paper_table_path, index=False)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote paired delta CI table: {paths.paired_delta_ci_table_path}")
    print(f"Wrote paper table: {paths.paper_table_path}")
    return metrics_json


def main() -> int:
    args = parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

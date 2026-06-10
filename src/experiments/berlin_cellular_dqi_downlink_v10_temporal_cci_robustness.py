"""Evaluate temporal-history features for CCI-aware future-DQI robustness."""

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
from src.experiments.berlin_cellular_dqi_downlink_v2_baseline_ci import (
    add_rule_baselines,
    group_size_distribution,
)
from src.experiments.berlin_cellular_dqi_downlink_v3_future_stability import (
    FUTURE_TARGET_COLUMN,
    FUTURE_THROUGHPUT_COLUMN,
    PRIMARY_HORIZON,
    add_future_labels,
    evaluate_future_predictions,
    rows_for_horizon,
)
from src.experiments.berlin_cellular_dqi_downlink_v6_feature_subset_future_stability import (
    fast_bootstrap_confidence_intervals,
    future_group_metric_frame,
)


RUN_ID = "berlin_cellular_dqi_downlink_v10_temporal_cci_robustness"
TABLE_DIR = Path("reports/tables/2026-06-10_v10_temporal_cci_robustness")
DEFAULT_HORIZONS = (3, 5, 10)
HISTORY_WINDOWS_SECONDS = (10, 30, 60)
CCI_BINS = (-0.001, 0.75, 0.90, 1.001)
CCI_LABELS = ("low_coherence_high_doppler", "mid_coherence", "high_coherence_low_doppler")
SPEED_BINS = (-0.001, 5.0, 30.0, 60.0, float("inf"))
SPEED_LABELS = ("0-5", "5-30", "30-60", ">60")
BASE_FEATURES = ("snr_db", "bandwidth_mhz")
CCI_INTERACTION_FEATURES = ("snr_db", "bandwidth_mhz", "cci", "snr_db_x_cci", "bandwidth_mhz_x_cci")
TEMPORAL_ALL_FEATURES = CCI_INTERACTION_FEATURES + tuple(
    f"{name}_{window}s"
    for window in HISTORY_WINDOWS_SECONDS
    for name in (
        "hist_count",
        "hist_snr_mean",
        "hist_snr_std",
        "hist_snr_delta",
        "hist_cci_mean",
        "hist_cci_min",
        "hist_cci_delta",
        "hist_throughput_mean",
        "hist_throughput_std",
        "hist_throughput_delta",
        "hist_target_mean",
        "hist_target_delta",
    )
)
TEMPORAL_30S_FEATURES = CCI_INTERACTION_FEATURES + tuple(
    f"{name}_30s"
    for name in (
        "hist_count",
        "hist_snr_mean",
        "hist_snr_std",
        "hist_snr_delta",
        "hist_cci_mean",
        "hist_cci_min",
        "hist_cci_delta",
        "hist_throughput_mean",
        "hist_throughput_std",
        "hist_throughput_delta",
        "hist_target_mean",
        "hist_target_delta",
    )
)
RULE_RUNS = (
    "snr_bandwidth_rule",
    "snr_bandwidth_rule_soft_cci_penalty",
    "hist_target_mean_30s_fallback",
    "hist_target_mean_60s_fallback",
)
MODEL_RUNS = (
    "ridge_snr_bw",
    "ridge_snr_bw_cci_interactions",
    "ridge_temporal_30s",
    "ridge_temporal_all",
)
PAIRED_COMPARISONS = (
    ("ridge_snr_bw_cci_interactions", "ridge_snr_bw"),
    ("ridge_temporal_30s", "ridge_snr_bw_cci_interactions"),
    ("ridge_temporal_all", "ridge_snr_bw_cci_interactions"),
    ("hist_target_mean_30s_fallback", "snr_bandwidth_rule"),
    ("hist_target_mean_60s_fallback", "snr_bandwidth_rule"),
)
DELTA_METRICS = ("mae", "ranking_accuracy", "top1_gain_vs_random_mbps", "mean_regret_mbps")


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    bootstrap_ci_table_path: Path
    paired_delta_ci_table_path: Path
    stratified_metrics_table_path: Path
    history_coverage_table_path: Path
    channel_holdout_table_path: Path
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
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--channel-holdout-top-n", type=int, default=8)
    parser.add_argument("--min-channel-holdout-rows", type=int, default=300)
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
        stratified_metrics_table_path=TABLE_DIR / f"{run_id}_stratified_metrics.csv",
        history_coverage_table_path=TABLE_DIR / f"{run_id}_history_coverage.csv",
        channel_holdout_table_path=TABLE_DIR / f"{run_id}_channel_holdout.csv",
        group_size_table_path=TABLE_DIR / f"{run_id}_group_sizes.csv",
        paper_table_path=TABLE_DIR / f"{run_id}_paper_table.csv",
    )


def add_interaction_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["snr_db_x_cci"] = result["snr_db"].to_numpy(dtype=float) * result["cci"].to_numpy(dtype=float)
    result["bandwidth_mhz_x_cci"] = result["bandwidth_mhz"].to_numpy(dtype=float) * result["cci"].to_numpy(dtype=float)
    return result


def _history_for_group(group: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    group = group.sort_values("timestamp").copy()
    indexed = group.set_index("timestamp", drop=False)
    pieces: list[pd.DataFrame] = []
    for window in windows:
        prefix = f"{window}s"
        rolling = indexed[["snr_db", "cci", RANKING_TARGET_COLUMN, TARGET_COLUMN]].rolling(
            f"{window}s",
            closed="left",
            min_periods=1,
        )
        summary = pd.DataFrame(index=indexed.index)
        summary[f"hist_count_{prefix}"] = rolling["snr_db"].count()
        summary[f"hist_snr_mean_{prefix}"] = rolling["snr_db"].mean()
        summary[f"hist_snr_std_{prefix}"] = rolling["snr_db"].std()
        summary[f"hist_cci_mean_{prefix}"] = rolling["cci"].mean()
        summary[f"hist_cci_min_{prefix}"] = rolling["cci"].min()
        summary[f"hist_throughput_mean_{prefix}"] = rolling[RANKING_TARGET_COLUMN].mean()
        summary[f"hist_throughput_std_{prefix}"] = rolling[RANKING_TARGET_COLUMN].std()
        summary[f"hist_target_mean_{prefix}"] = rolling[TARGET_COLUMN].mean()
        last = indexed[["snr_db", "cci", RANKING_TARGET_COLUMN, TARGET_COLUMN]].shift(1)
        summary[f"hist_snr_delta_{prefix}"] = indexed["snr_db"] - last["snr_db"]
        summary[f"hist_cci_delta_{prefix}"] = indexed["cci"] - last["cci"]
        summary[f"hist_throughput_delta_{prefix}"] = indexed[RANKING_TARGET_COLUMN] - last[RANKING_TARGET_COLUMN]
        summary[f"hist_target_delta_{prefix}"] = indexed[TARGET_COLUMN] - last[TARGET_COLUMN]
        pieces.append(summary)
    return pd.concat(pieces, axis=1).reset_index(drop=True)


def add_temporal_history_features(df: pd.DataFrame, windows: tuple[int, ...] = HISTORY_WINDOWS_SECONDS) -> pd.DataFrame:
    frame = df.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.sort_values(["device", "channel_id", "timestamp"]).reset_index(drop=True)
    history_parts: list[pd.DataFrame] = []
    for _, group in frame.groupby(["device", "channel_id"], sort=False):
        history_parts.append(_history_for_group(group, windows))
    history = pd.concat(history_parts, ignore_index=True)
    result = pd.concat([frame.reset_index(drop=True), history.reset_index(drop=True)], axis=1)
    for window in windows:
        result[f"hist_target_mean_{window}s_fallback"] = result[f"hist_target_mean_{window}s"]
    return result


def add_strata(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["cci_bin"] = pd.cut(result["cci"], bins=CCI_BINS, labels=CCI_LABELS, include_lowest=True, right=True)
    result["speed_bin_kmh"] = pd.cut(result["speed_kmh"], bins=SPEED_BINS, labels=SPEED_LABELS, include_lowest=True, right=True)
    timestamps = pd.Series(pd.to_datetime(result["timestamp"]).rank(method="dense"), index=result.index)
    try:
        result["test_time_block"] = pd.qcut(
            timestamps.rank(method="first"),
            q=3,
            labels=("early_test", "mid_test", "late_test"),
        )
    except ValueError:
        result["test_time_block"] = "all_test"
    return result


def model_frames_for_future_target(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_model = train.copy()
    test_model = test.copy()
    train_model[TARGET_COLUMN] = train_model[FUTURE_TARGET_COLUMN]
    test_model[TARGET_COLUMN] = test_model[FUTURE_TARGET_COLUMN]
    return add_interaction_features(train_model), add_interaction_features(test_model)


def impute_features(train: pd.DataFrame, test: pd.DataFrame, features: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    train_result = train.copy()
    test_result = test.copy()
    fill_values: dict[str, float] = {}
    for feature in features:
        values = train_result[feature].to_numpy(dtype=float)
        fill = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
        fill_values[feature] = fill
        train_result[feature] = train_result[feature].fillna(fill)
        test_result[feature] = test_result[feature].fillna(fill)
    return train_result, test_result, fill_values


def add_rule_scores(train_h: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, Any]:
    rule_info = add_rule_baselines(train_h, predictions)
    predictions["snr_bandwidth_rule_soft_cci_penalty"] = np.clip(
        predictions["snr_bandwidth_rule"].to_numpy(dtype=float) * (0.5 + 0.5 * predictions["cci"].to_numpy(dtype=float)),
        0.0,
        1.0,
    )
    for window in (30, 60):
        source = f"hist_target_mean_{window}s"
        target = f"hist_target_mean_{window}s_fallback"
        predictions[target] = predictions[source].fillna(predictions["snr_bandwidth_rule"]).clip(0.0, 1.0)
    rule_info["snr_bandwidth_rule_soft_cci_penalty"] = {
        "type": "cci_penalty",
        "formula": "snr_bandwidth_rule * (0.5 + 0.5 * cci)",
    }
    rule_info["hist_target_mean_30s_fallback"] = {
        "type": "temporal_rule",
        "formula": "past-30s mean target_value for same device/channel, fallback to snr_bandwidth_rule",
    }
    rule_info["hist_target_mean_60s_fallback"] = {
        "type": "temporal_rule",
        "formula": "past-60s mean target_value for same device/channel, fallback to snr_bandwidth_rule",
    }
    return rule_info


def fit_temporal_models(
    train_h: pd.DataFrame,
    test_h: pd.DataFrame,
    predictions: pd.DataFrame,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train_model, test_model = model_frames_for_future_target(train_h, test_h)
    specs = (
        ("ridge_snr_bw", BASE_FEATURES),
        ("ridge_snr_bw_cci_interactions", CCI_INTERACTION_FEATURES),
        ("ridge_temporal_30s", TEMPORAL_30S_FEATURES),
        ("ridge_temporal_all", TEMPORAL_ALL_FEATURES),
    )
    metadata_rows: list[dict[str, Any]] = []
    model_details: dict[str, Any] = {}
    for run, features in specs:
        train_fit, test_fit, fill_values = impute_features(train_model, test_model, features)
        y_pred, model_info = fit_predict_model(
            train_fit,
            test_fit,
            model_name="ridge",
            features=features,
            seed=seed,
            max_mlp_iter=1,
        )
        predictions[run] = y_pred
        model_details[run] = {"target": "future_target", "fill_values": fill_values, **model_info}
        metadata_rows.append(
            {
                "run": run,
                "model_name": "ridge",
                "features": ",".join(features),
                "temporal_mode": "none" if run.startswith("ridge_snr") else "history_summary",
            }
        )
    return metadata_rows, model_details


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
    rng = np.random.default_rng(seed + horizon + 10019)
    per_group = {
        column: future_group_metric_frame(predictions, column).set_index("timestamp")
        for column in prediction_columns
        if column in predictions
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
            delta = metric_values(left_frame, metric) - metric_values(right_frame, metric)
            delta = delta[np.isfinite(delta)]
            if len(delta) < 2:
                continue
            sampled = rng.integers(0, len(delta), size=(n_bootstrap, len(delta)))
            samples = np.nanmean(delta[sampled], axis=1)
            rows.append(
                {
                    "horizon_seconds": horizon,
                    "left_run": left,
                    "right_run": right,
                    "metric": metric,
                    "point_delta_left_minus_right": point_metrics[left][metric] - point_metrics[right][metric],
                    "ci_low": float(np.nanpercentile(samples, 2.5)),
                    "ci_high": float(np.nanpercentile(samples, 97.5)),
                    "bootstrap_samples": n_bootstrap,
                    "paired_groups": int(len(delta)),
                    "direction": "negative_better" if metric in {"mae", "mean_regret_mbps"} else "positive_better",
                }
            )
    return pd.DataFrame(rows)


def evaluate_prediction_columns(
    predictions: pd.DataFrame,
    horizon: int,
    metadata_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    point_metrics: dict[str, dict[str, Any]] = {}
    for meta in metadata_rows:
        run = str(meta["run"])
        metrics = evaluate_future_predictions(predictions, run)
        rows.append({"horizon_seconds": horizon, **meta, **metrics})
        point_metrics[run] = metrics
    return pd.DataFrame(rows), point_metrics


def stratified_metrics(predictions: pd.DataFrame, horizon: int, metadata_rows: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for stratifier in ("cci_bin", "speed_bin_kmh", "test_time_block"):
        for stratum, sub in predictions.groupby(stratifier, observed=False, sort=True):
            if sub.empty:
                continue
            for meta in metadata_rows:
                run = str(meta["run"])
                metrics = evaluate_future_predictions(sub, run)
                rows.append(
                    {
                        "horizon_seconds": horizon,
                        "stratifier": stratifier,
                        "stratum": str(stratum),
                        "candidate_rows": int(len(sub)),
                        "mean_cci": float(sub["cci"].mean()),
                        "mean_speed_kmh": float(sub["speed_kmh"].mean()),
                        **meta,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def history_coverage(frame: pd.DataFrame, split: str, horizon: int | None = None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for window in HISTORY_WINDOWS_SECONDS:
        count_col = f"hist_count_{window}s"
        rows.append(
            {
                "split": split,
                "horizon_seconds": horizon,
                "window_seconds": window,
                "rows": int(len(frame)),
                "rows_with_history": int((frame[count_col].fillna(0) > 0).sum()),
                "history_share": float((frame[count_col].fillna(0) > 0).mean()) if len(frame) else float("nan"),
                "mean_hist_count": float(frame[count_col].fillna(0).mean()) if len(frame) else float("nan"),
                "median_hist_count": float(frame[count_col].fillna(0).median()) if len(frame) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def evaluate_horizon(
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    seed: int,
    bootstrap_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train_h = rows_for_horizon(train, horizon)
    test_h = rows_for_horizon(test, horizon)
    if train_h.empty or test_h.empty:
        raise ValueError(f"Horizon {horizon}s produced an empty train or test partition.")

    base_columns = list(
        dict.fromkeys(
            list(METADATA_COLUMNS)
            + [TARGET_COLUMN, RANKING_TARGET_COLUMN, FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN]
            + list(FULL_FEATURES)
            + list(ANALYSIS_COLUMNS)
            + list(TEMPORAL_ALL_FEATURES)
            + ["hist_target_mean_30s", "hist_target_mean_60s"]
        )
    )
    predictions = test_h.loc[:, [column for column in base_columns if column in test_h.columns]].copy()
    predictions = add_interaction_features(predictions)
    rule_info = add_rule_scores(train_h, predictions)
    rule_metadata = [
        {"run": run, "model_name": "rule", "features": "", "temporal_mode": "history_rule" if run.startswith("hist_") else "none"}
        for run in RULE_RUNS
    ]
    model_metadata, model_details = fit_temporal_models(train_h, test_h, predictions, seed)
    metadata_rows = rule_metadata + model_metadata
    predictions = add_strata(predictions)
    predictions["horizon_seconds"] = horizon

    metrics, point_metrics = evaluate_prediction_columns(predictions, horizon, metadata_rows)
    prediction_columns = tuple(str(row["run"]) for row in metadata_rows)
    bootstrap_ci = fast_bootstrap_confidence_intervals(
        predictions=predictions,
        horizon=horizon,
        prediction_columns=prediction_columns,
        point_metrics=point_metrics,
        n_bootstrap=bootstrap_samples,
        seed=seed,
    )
    paired_delta = paired_delta_confidence_intervals(
        predictions=predictions,
        prediction_columns=prediction_columns,
        point_metrics=point_metrics,
        n_bootstrap=bootstrap_samples,
        seed=seed,
        horizon=horizon,
    )
    strata = stratified_metrics(predictions, horizon, metadata_rows) if horizon == PRIMARY_HORIZON else pd.DataFrame()
    group_sizes = pd.concat(
        [
            group_size_distribution(train_h, "train").assign(horizon_seconds=horizon),
            group_size_distribution(test_h, "test").assign(horizon_seconds=horizon),
        ],
        ignore_index=True,
    )
    coverage = pd.concat(
        [
            history_coverage(train_h, "train", horizon),
            history_coverage(test_h, "test", horizon),
        ],
        ignore_index=True,
    )
    details = {
        "horizon_seconds": horizon,
        "train_rows_with_future_label": int(len(train_h)),
        "test_rows_with_future_label": int(len(test_h)),
        "rule_baselines": rule_info,
        "models": model_details,
    }
    return predictions, metrics, bootstrap_ci, paired_delta, strata, group_sizes, coverage, details


def channel_holdout_analysis(
    df: pd.DataFrame,
    horizons: tuple[int, ...],
    top_n: int,
    min_rows: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    top_channels = tuple(df["channel_id"].astype(str).value_counts().head(top_n).index.tolist())
    with_future = add_future_labels(df, horizons)
    for horizon in horizons:
        frame_h = rows_for_horizon(with_future, horizon)
        for channel_id in top_channels:
            test_h = frame_h[frame_h["channel_id"].astype(str) == channel_id].copy()
            train_h = frame_h[frame_h["channel_id"].astype(str) != channel_id].copy()
            if len(test_h) < min_rows or len(train_h) < min_rows:
                continue
            predictions = test_h.loc[
                :,
                [
                    column
                    for column in list(
                        dict.fromkeys(
                            list(METADATA_COLUMNS)
                            + [TARGET_COLUMN, RANKING_TARGET_COLUMN, FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN]
                            + list(FULL_FEATURES)
                            + list(ANALYSIS_COLUMNS)
                            + list(TEMPORAL_ALL_FEATURES)
                        )
                    )
                    if column in test_h.columns
                ],
            ].copy()
            predictions = add_interaction_features(predictions)
            add_rule_scores(train_h, predictions)
            fit_temporal_models(train_h, test_h, predictions, seed)
            metrics_by_run: dict[str, dict[str, Any]] = {}
            runs = ("snr_bandwidth_rule", "snr_bandwidth_rule_soft_cci_penalty", "ridge_snr_bw_cci_interactions", "ridge_temporal_30s", "ridge_temporal_all")
            for run in runs:
                metrics = evaluate_future_predictions(predictions, run)
                metrics_by_run[run] = metrics
                rows.append(
                    {
                        "horizon_seconds": int(horizon),
                        "holdout_channel_id": channel_id,
                        "test_rows": int(len(test_h)),
                        "train_rows": int(len(train_h)),
                        "run": run,
                        "is_delta": False,
                        **metrics,
                    }
                )
            for left, right in (
                ("ridge_temporal_30s", "ridge_snr_bw_cci_interactions"),
                ("ridge_temporal_all", "ridge_snr_bw_cci_interactions"),
                ("snr_bandwidth_rule_soft_cci_penalty", "snr_bandwidth_rule"),
            ):
                rows.append(
                    {
                        "horizon_seconds": int(horizon),
                        "holdout_channel_id": channel_id,
                        "test_rows": int(len(test_h)),
                        "train_rows": int(len(train_h)),
                        "run": f"{left} - {right}",
                        "is_delta": True,
                        "mae": metrics_by_run[left]["mae"] - metrics_by_run[right]["mae"],
                        "spearman": metrics_by_run[left]["spearman"] - metrics_by_run[right]["spearman"],
                        "ranking_accuracy": metrics_by_run[left]["ranking_accuracy"] - metrics_by_run[right]["ranking_accuracy"],
                        "top1_gain_vs_random_mbps": metrics_by_run[left]["top1_gain_vs_random_mbps"] - metrics_by_run[right]["top1_gain_vs_random_mbps"],
                        "mean_regret_mbps": metrics_by_run[left]["mean_regret_mbps"] - metrics_by_run[right]["mean_regret_mbps"],
                    }
                )
    return pd.DataFrame(rows)


def build_paper_table(metrics: pd.DataFrame, delta_ci: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    primary = metrics[metrics["horizon_seconds"] == PRIMARY_HORIZON].copy()
    top1_delta = delta_ci[(delta_ci["horizon_seconds"] == PRIMARY_HORIZON) & (delta_ci["metric"] == "top1_gain_vs_random_mbps")]
    delta_by_left = {row["left_run"]: row for _, row in top1_delta.iterrows()}
    for run in RULE_RUNS + MODEL_RUNS:
        if run not in set(primary["run"]):
            continue
        row = primary[primary["run"] == run].iloc[0]
        delta_row = delta_by_left.get(run)
        rows.append(
            {
                "horizon_seconds": PRIMARY_HORIZON,
                "run": run,
                "temporal_mode": row["temporal_mode"],
                "mae": float(row["mae"]),
                "spearman": float(row["spearman"]),
                "ranking_accuracy": float(row["ranking_accuracy"]),
                "top1_gain_vs_random_mbps": float(row["top1_gain_vs_random_mbps"]),
                "mean_regret_mbps": float(row["mean_regret_mbps"]),
                "top1_delta_vs_reference_mbps": float(delta_row["point_delta_left_minus_right"]) if delta_row is not None else float("nan"),
                "top1_delta_ci_low": float(delta_row["ci_low"]) if delta_row is not None else float("nan"),
                "top1_delta_ci_high": float(delta_row["ci_high"]) if delta_row is not None else float("nan"),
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
        paths.stratified_metrics_table_path,
        paths.history_coverage_table_path,
        paths.channel_holdout_table_path,
        paths.group_size_table_path,
        paths.paper_table_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    horizons = tuple(sorted({int(value) for value in args.horizons}))
    if PRIMARY_HORIZON not in horizons:
        raise ValueError(f"The primary horizon {PRIMARY_HORIZON}s must be included in --horizons.")

    df = load_samples(paths.input_path)
    df = add_temporal_history_features(df)
    base_coverage = history_coverage(df, "all", None)
    train_raw, test_raw, split_info = split_samples(
        df,
        holdout_device=args.holdout_device,
        min_holdout_rows=args.min_holdout_rows,
        min_ranking_groups=args.min_ranking_groups,
    )
    train = add_future_labels(train_raw, horizons)
    test = add_future_labels(test_raw, horizons)

    all_predictions: list[pd.DataFrame] = []
    all_metrics: list[pd.DataFrame] = []
    all_bootstrap: list[pd.DataFrame] = []
    all_delta: list[pd.DataFrame] = []
    all_strata: list[pd.DataFrame] = []
    all_group_sizes: list[pd.DataFrame] = []
    all_coverage: list[pd.DataFrame] = [base_coverage]
    horizon_details: list[dict[str, Any]] = []

    for horizon in horizons:
        predictions, metrics, bootstrap_ci, paired_delta, strata, group_sizes, coverage, details = evaluate_horizon(
            train=train,
            test=test,
            horizon=horizon,
            seed=args.seed,
            bootstrap_samples=args.bootstrap_samples,
        )
        all_predictions.append(predictions)
        all_metrics.append(metrics)
        all_bootstrap.append(bootstrap_ci)
        all_delta.append(paired_delta)
        all_strata.append(strata)
        all_group_sizes.append(group_sizes)
        all_coverage.append(coverage)
        horizon_details.append(details)

    predictions_table = pd.concat(all_predictions, ignore_index=True)
    metrics_table = pd.concat(all_metrics, ignore_index=True)
    bootstrap_ci = pd.concat(all_bootstrap, ignore_index=True)
    paired_delta_ci = pd.concat(all_delta, ignore_index=True)
    stratified_metrics_table = pd.concat(all_strata, ignore_index=True) if any(not item.empty for item in all_strata) else pd.DataFrame()
    group_sizes_table = pd.concat(all_group_sizes, ignore_index=True)
    coverage_table = pd.concat(all_coverage, ignore_index=True)
    channel_holdout = channel_holdout_analysis(
        df=df,
        horizons=horizons,
        top_n=args.channel_holdout_top_n,
        min_rows=args.min_channel_holdout_rows,
        seed=args.seed,
    )
    paper_table = build_paper_table(metrics_table, paired_delta_ci)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "target_kind": "future_dqi_temporal_robustness",
        "future_label_policy": {
            "constructed_after_split": True,
            "horizons_seconds": list(horizons),
            "primary_horizon_seconds": PRIMARY_HORIZON,
            "match_keys": ["device", "channel_id", "timestamp + horizon_seconds"],
            "interpolation": "none",
        },
        "history_feature_policy": {
            "windows_seconds": list(HISTORY_WINDOWS_SECONDS),
            "group_keys": ["device", "channel_id"],
            "strictly_past": True,
            "rolling_window_closed": "left",
            "built_before_split": "past-only features are computed on the full ordered trace; no future rows enter a sample's history.",
        },
        "split": split_info,
        "rule_runs": list(RULE_RUNS),
        "model_runs": list(MODEL_RUNS),
        "paired_comparisons": [{"left_run": left, "right_run": right} for left, right in PAIRED_COMPARISONS],
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resample_unit": "timestamp_group",
            "confidence_interval": "percentile 95%",
        },
        "channel_holdout": {
            "top_n": args.channel_holdout_top_n,
            "min_test_rows": args.min_channel_holdout_rows,
        },
        "horizon_details": horizon_details,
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
        "metrics": metrics_table.to_dict(orient="records"),
        "bootstrap_ci": bootstrap_ci.to_dict(orient="records"),
        "paired_delta_ci": paired_delta_ci.to_dict(orient="records"),
        "stratified_metrics": stratified_metrics_table.to_dict(orient="records"),
        "history_coverage": coverage_table.to_dict(orient="records"),
        "channel_holdout": channel_holdout.to_dict(orient="records"),
        "paper_table": paper_table.to_dict(orient="records"),
    }

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions_table.to_csv(paths.predictions_path, index=False)
    metrics_table.to_csv(paths.metrics_table_path, index=False)
    bootstrap_ci.to_csv(paths.bootstrap_ci_table_path, index=False)
    paired_delta_ci.to_csv(paths.paired_delta_ci_table_path, index=False)
    stratified_metrics_table.to_csv(paths.stratified_metrics_table_path, index=False)
    coverage_table.to_csv(paths.history_coverage_table_path, index=False)
    channel_holdout.to_csv(paths.channel_holdout_table_path, index=False)
    group_sizes_table.to_csv(paths.group_size_table_path, index=False)
    paper_table.to_csv(paths.paper_table_path, index=False)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote paired delta CI table: {paths.paired_delta_ci_table_path}")
    print(f"Wrote stratified metrics table: {paths.stratified_metrics_table_path}")
    print(f"Wrote history coverage table: {paths.history_coverage_table_path}")
    print(f"Wrote channel holdout table: {paths.channel_holdout_table_path}")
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

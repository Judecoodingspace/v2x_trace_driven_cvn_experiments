"""Audit CCI as a future-DQI stability factor on Berlin cellular downlink traces."""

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
    safe_correlation,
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


RUN_ID = "berlin_cellular_dqi_downlink_v9_cci_future_stability_audit"
TABLE_DIR = Path("reports/tables/2026-06-10_v9_cci_future_stability")
DEFAULT_HORIZONS = (1, 3, 5)
CCI_BINS = (-0.001, 0.75, 0.90, 1.001)
CCI_LABELS = ("low_coherence_high_doppler", "mid_coherence", "high_coherence_low_doppler")
SPEED_BINS = (-0.001, 5.0, 30.0, 60.0, float("inf"))
SPEED_LABELS = ("0-5", "5-30", "30-60", ">60")
INSTANT_DQI_LABELS = ("low_instant_dqi", "mid_instant_dqi", "high_instant_dqi")
DROP_THRESHOLDS_MBPS = (10.0, 20.0, 50.0)
MODEL_RUNS = (
    "snr_bandwidth_rule",
    "snr_bandwidth_rule_cci_penalty",
    "snr_bandwidth_rule_soft_cci_penalty",
    "ridge_snr_bw",
    "ridge_snr_bw_cci",
    "ridge_snr_bw_cci_interactions",
    "mlp_snr_bw",
    "mlp_snr_bw_cci",
)
PAIRED_COMPARISONS = (
    ("snr_bandwidth_rule_cci_penalty", "snr_bandwidth_rule"),
    ("snr_bandwidth_rule_soft_cci_penalty", "snr_bandwidth_rule"),
    ("ridge_snr_bw_cci", "ridge_snr_bw"),
    ("ridge_snr_bw_cci_interactions", "ridge_snr_bw"),
    ("mlp_snr_bw_cci", "mlp_snr_bw"),
)
DELTA_METRICS = ("mae", "ranking_accuracy", "top1_gain_vs_random_mbps", "mean_regret_mbps")
PAPER_RUNS = (
    "snr_bandwidth_rule",
    "snr_bandwidth_rule_soft_cci_penalty",
    "ridge_snr_bw",
    "ridge_snr_bw_cci",
    "ridge_snr_bw_cci_interactions",
    "mlp_snr_bw",
    "mlp_snr_bw_cci",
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
    stratified_metrics_table_path: Path
    stratified_delta_ci_table_path: Path
    stability_by_cci_table_path: Path
    instant_dqi_cci_interaction_table_path: Path
    cci_decay_gap_ci_table_path: Path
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
    parser.add_argument(
        "--model-strata-horizons",
        type=int,
        nargs="+",
        default=[PRIMARY_HORIZON],
        help="Horizons for expensive model-by-stratum ranking tables. Stability summaries still use every horizon.",
    )
    parser.add_argument("--include-mlp", action="store_true", help="Fit MLP baselines in addition to rule/Ridge scorers.")
    parser.add_argument("--max-mlp-iter", type=int, default=50)
    parser.add_argument("--max-mlp-train-rows", type=int, default=50000)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument(
        "--stratified-bootstrap-samples",
        type=int,
        default=0,
        help="Optional paired bootstrap samples inside strata. Default 0 writes stratified point metrics only.",
    )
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
        stratified_delta_ci_table_path=TABLE_DIR / f"{run_id}_stratified_delta_ci.csv",
        stability_by_cci_table_path=TABLE_DIR / f"{run_id}_stability_by_cci.csv",
        instant_dqi_cci_interaction_table_path=TABLE_DIR / f"{run_id}_instant_dqi_cci_interaction.csv",
        cci_decay_gap_ci_table_path=TABLE_DIR / f"{run_id}_cci_decay_gap_ci.csv",
        channel_holdout_table_path=TABLE_DIR / f"{run_id}_channel_holdout.csv",
        group_size_table_path=TABLE_DIR / f"{run_id}_group_sizes.csv",
        paper_table_path=TABLE_DIR / f"{run_id}_paper_table.csv",
    )


def add_interaction_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["snr_db_x_cci"] = result["snr_db"].to_numpy(dtype=float) * result["cci"].to_numpy(dtype=float)
    result["bandwidth_mhz_x_cci"] = result["bandwidth_mhz"].to_numpy(dtype=float) * result["cci"].to_numpy(dtype=float)
    return result


def model_frames_for_future_target(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_model = train.copy()
    test_model = test.copy()
    train_model[TARGET_COLUMN] = train_model[FUTURE_TARGET_COLUMN]
    test_model[TARGET_COLUMN] = test_model[FUTURE_TARGET_COLUMN]
    return add_interaction_features(train_model), add_interaction_features(test_model)


def training_frame_for_model(train_model: pd.DataFrame, model_name: str, max_rows: int, seed: int) -> pd.DataFrame:
    if model_name != "mlp" or len(train_model) <= max_rows:
        return train_model
    return train_model.sample(n=max_rows, random_state=seed).sort_index().copy()


def add_time_blocks(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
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


def add_group_level_bandwidth_stratum(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    stratum_by_timestamp: dict[Any, str] = {}
    for timestamp, group in result.groupby("timestamp", sort=False):
        stratum_by_timestamp[timestamp] = "same_bandwidth" if group["bandwidth_mhz"].nunique(dropna=True) == 1 else "different_bandwidth"
    result["bandwidth_stratum"] = result["timestamp"].map(stratum_by_timestamp)
    return result


def add_channel_group(frame: pd.DataFrame, top_channels: tuple[str, ...]) -> pd.DataFrame:
    result = frame.copy()
    channel = result["channel_id"].astype(str)
    result["channel_group"] = np.where(channel.isin(top_channels), channel, "other_channel")
    return result


def add_stability_columns(frame: pd.DataFrame, horizon: int, top_channels: tuple[str, ...]) -> pd.DataFrame:
    result = frame.copy()
    result["horizon_seconds"] = horizon
    result["throughput_decay_mbps"] = result[RANKING_TARGET_COLUMN].to_numpy(dtype=float) - result[FUTURE_THROUGHPUT_COLUMN].to_numpy(dtype=float)
    result["target_decay"] = result[TARGET_COLUMN].to_numpy(dtype=float) - result[FUTURE_TARGET_COLUMN].to_numpy(dtype=float)
    result["abs_throughput_change_mbps"] = result["throughput_decay_mbps"].abs()
    for threshold in DROP_THRESHOLDS_MBPS:
        result[f"drop_gt_{int(threshold)}mbps"] = result["throughput_decay_mbps"] > threshold
    result["stable_abs_change_le_10mbps"] = result["abs_throughput_change_mbps"] <= 10.0
    current = result[RANKING_TARGET_COLUMN].to_numpy(dtype=float)
    future = result[FUTURE_THROUGHPUT_COLUMN].to_numpy(dtype=float)
    result["future_current_retention_ratio"] = np.divide(
        future,
        current,
        out=np.full(len(result), np.nan, dtype=float),
        where=current > 1e-9,
    )
    result["cci_bin"] = pd.cut(result["cci"], bins=CCI_BINS, labels=CCI_LABELS, include_lowest=True, right=True)
    result["speed_bin_kmh"] = pd.cut(result["speed_kmh"], bins=SPEED_BINS, labels=SPEED_LABELS, include_lowest=True, right=True)
    result["instant_dqi_bin"] = pd.qcut(
        result["snr_bandwidth_rule"].rank(method="first"),
        q=3,
        labels=INSTANT_DQI_LABELS,
    )
    result = add_time_blocks(result)
    result = add_group_level_bandwidth_stratum(result)
    result = add_channel_group(result, top_channels)
    return result


def add_predictions_for_horizon(
    train_h: pd.DataFrame,
    test_h: pd.DataFrame,
    seed: int,
    include_mlp: bool,
    max_mlp_iter: int,
    max_mlp_train_rows: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    base_columns = list(
        dict.fromkeys(
            list(METADATA_COLUMNS)
            + [TARGET_COLUMN, RANKING_TARGET_COLUMN, FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN]
            + list(FULL_FEATURES)
            + list(ANALYSIS_COLUMNS)
        )
    )
    predictions = test_h.loc[:, base_columns].copy()
    model_details: dict[str, Any] = {}
    metadata_rows: list[dict[str, Any]] = []

    rule_info = add_rule_baselines(train_h, predictions)
    predictions["snr_bandwidth_rule_cci_penalty"] = np.clip(
        predictions["snr_bandwidth_rule"].to_numpy(dtype=float) * predictions["cci"].to_numpy(dtype=float),
        0.0,
        1.0,
    )
    predictions["snr_bandwidth_rule_soft_cci_penalty"] = np.clip(
        predictions["snr_bandwidth_rule"].to_numpy(dtype=float) * (0.5 + 0.5 * predictions["cci"].to_numpy(dtype=float)),
        0.0,
        1.0,
    )
    model_details["rule_baselines"] = {
        **rule_info,
        "snr_bandwidth_rule_cci_penalty": {
            "base_score": "snr_bandwidth_rule",
            "formula": "score = snr_bandwidth_rule * cci",
        },
        "snr_bandwidth_rule_soft_cci_penalty": {
            "base_score": "snr_bandwidth_rule",
            "formula": "score = snr_bandwidth_rule * (0.5 + 0.5 * cci)",
        },
    }
    for run, features, mode in (
        ("snr_bandwidth_rule", ("snr_db", "bandwidth_mhz"), "no_cci"),
        ("snr_bandwidth_rule_cci_penalty", ("snr_db", "bandwidth_mhz", "cci"), "multiplicative_penalty"),
        ("snr_bandwidth_rule_soft_cci_penalty", ("snr_db", "bandwidth_mhz", "cci"), "soft_multiplicative_penalty"),
    ):
        metadata_rows.append(
            {
                "run": run,
                "model_name": "rule",
                "features": ",".join(features),
                "cci_mode": mode,
            }
        )

    train_model, test_model = model_frames_for_future_target(train_h, test_h)
    model_specs = [
        ("ridge_snr_bw", "ridge", ("snr_db", "bandwidth_mhz"), "absent"),
        ("ridge_snr_bw_cci", "ridge", ("snr_db", "bandwidth_mhz", "cci"), "ordinary_feature"),
        (
            "ridge_snr_bw_cci_interactions",
            "ridge",
            ("snr_db", "bandwidth_mhz", "cci", "snr_db_x_cci", "bandwidth_mhz_x_cci"),
            "interaction_terms",
        ),
    ]
    if include_mlp:
        model_specs.extend(
            [
                ("mlp_snr_bw", "mlp", ("snr_db", "bandwidth_mhz"), "absent"),
                ("mlp_snr_bw_cci", "mlp", ("snr_db", "bandwidth_mhz", "cci"), "ordinary_feature"),
            ]
        )
    for run, model_name, features, cci_mode in model_specs:
        fit_train = training_frame_for_model(train_model, model_name, max_mlp_train_rows, seed)
        y_pred, model_info = fit_predict_model(
            fit_train,
            test_model,
            model_name=model_name,
            features=features,
            seed=seed,
            max_mlp_iter=max_mlp_iter,
        )
        predictions[run] = y_pred
        model_info["train_rows_used"] = int(len(fit_train))
        model_info["train_rows_available"] = int(len(train_model))
        model_details[run] = {"target": "future_target", **model_info}
        metadata_rows.append(
            {
                "run": run,
                "model_name": model_name,
                "features": ",".join(features),
                "cci_mode": cci_mode,
            }
        )
    return predictions, metadata_rows, model_details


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
    comparisons: tuple[tuple[str, str], ...] = PAIRED_COMPARISONS,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + horizon + 9017)
    per_group = {
        column: future_group_metric_frame(predictions, column).set_index("timestamp")
        for column in prediction_columns
        if column in predictions
    }
    rows: list[dict[str, Any]] = []
    for left, right in comparisons:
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
    strata = (
        "cci_bin",
        "speed_bin_kmh",
        "instant_dqi_bin",
        "bandwidth_stratum",
        "test_time_block",
        "channel_group",
    )
    for stratifier in strata:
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


def stratified_delta_confidence_intervals(
    predictions: pd.DataFrame,
    metadata_rows: list[dict[str, Any]],
    horizon: int,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    if n_bootstrap <= 0:
        return pd.DataFrame()
    prediction_columns = tuple(str(row["run"]) for row in metadata_rows)
    rows: list[pd.DataFrame] = []
    for stratifier in ("cci_bin", "speed_bin_kmh", "instant_dqi_bin", "bandwidth_stratum", "test_time_block"):
        for stratum, sub in predictions.groupby(stratifier, observed=False, sort=True):
            if len(sub) < 2:
                continue
            metrics_table, point_metrics = evaluate_prediction_columns(sub, horizon, metadata_rows)
            if metrics_table.empty:
                continue
            delta = paired_delta_confidence_intervals(
                predictions=sub,
                prediction_columns=prediction_columns,
                point_metrics=point_metrics,
                n_bootstrap=n_bootstrap,
                seed=seed + len(rows) + 17,
                horizon=horizon,
            )
            if delta.empty:
                continue
            delta.insert(1, "stratifier", stratifier)
            delta.insert(2, "stratum", str(stratum))
            delta.insert(3, "candidate_rows", int(len(sub)))
            rows.append(delta)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def stability_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for by in ("cci_bin", "speed_bin_kmh", "instant_dqi_bin", "channel_group"):
        for (horizon, stratum), group in frame.groupby(["horizon_seconds", by], observed=False, sort=True):
            if group.empty:
                continue
            rows.append(
                {
                    "horizon_seconds": int(horizon),
                    "stratifier": by,
                    "stratum": str(stratum),
                    "rows": int(len(group)),
                    "mean_cci": float(group["cci"].mean()),
                    "mean_speed_kmh": float(group["speed_kmh"].mean()),
                    "mean_current_throughput_mbps": float(group[RANKING_TARGET_COLUMN].mean()),
                    "mean_future_throughput_mbps": float(group[FUTURE_THROUGHPUT_COLUMN].mean()),
                    "mean_throughput_decay_mbps": float(group["throughput_decay_mbps"].mean()),
                    "median_throughput_decay_mbps": float(group["throughput_decay_mbps"].median()),
                    "mean_abs_change_mbps": float(group["abs_throughput_change_mbps"].mean()),
                    "stable_abs_change_le_10mbps_rate": float(group["stable_abs_change_le_10mbps"].mean()),
                    "drop_gt_10mbps_rate": float(group["drop_gt_10mbps"].mean()),
                    "drop_gt_20mbps_rate": float(group["drop_gt_20mbps"].mean()),
                    "drop_gt_50mbps_rate": float(group["drop_gt_50mbps"].mean()),
                    "median_retention_ratio": float(group["future_current_retention_ratio"].median()),
                    "cci_decay_spearman": safe_correlation(
                        group["cci"].to_numpy(dtype=float),
                        group["throughput_decay_mbps"].to_numpy(dtype=float),
                        "spearman",
                    ),
                }
            )
    return pd.DataFrame(rows)


def instant_dqi_cci_interaction(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (horizon, instant_bin, cci_bin), group in frame.groupby(
        ["horizon_seconds", "instant_dqi_bin", "cci_bin"],
        observed=False,
        sort=True,
    ):
        if group.empty:
            continue
        rows.append(
            {
                "horizon_seconds": int(horizon),
                "instant_dqi_bin": str(instant_bin),
                "cci_bin": str(cci_bin),
                "rows": int(len(group)),
                "mean_cci": float(group["cci"].mean()),
                "mean_speed_kmh": float(group["speed_kmh"].mean()),
                "mean_current_throughput_mbps": float(group[RANKING_TARGET_COLUMN].mean()),
                "mean_future_throughput_mbps": float(group[FUTURE_THROUGHPUT_COLUMN].mean()),
                "mean_throughput_decay_mbps": float(group["throughput_decay_mbps"].mean()),
                "stable_abs_change_le_10mbps_rate": float(group["stable_abs_change_le_10mbps"].mean()),
                "drop_gt_20mbps_rate": float(group["drop_gt_20mbps"].mean()),
                "median_retention_ratio": float(group["future_current_retention_ratio"].median()),
            }
        )
    return pd.DataFrame(rows)


def cci_decay_gap_confidence_intervals(frame: pd.DataFrame, n_bootstrap: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 131)
    rows: list[dict[str, Any]] = []
    for (horizon, instant_bin), group in frame.groupby(["horizon_seconds", "instant_dqi_bin"], observed=False, sort=True):
        low = group[group["cci_bin"].astype(str) == "low_coherence_high_doppler"]
        high = group[group["cci_bin"].astype(str) == "high_coherence_low_doppler"]
        if len(low) < 20 or len(high) < 20:
            continue
        low_decay = low["throughput_decay_mbps"].to_numpy(dtype=float)
        high_decay = high["throughput_decay_mbps"].to_numpy(dtype=float)
        low_drop20 = low["drop_gt_20mbps"].astype(float).to_numpy(dtype=float)
        high_drop20 = high["drop_gt_20mbps"].astype(float).to_numpy(dtype=float)
        low_stable10 = low["stable_abs_change_le_10mbps"].astype(float).to_numpy(dtype=float)
        high_stable10 = high["stable_abs_change_le_10mbps"].astype(float).to_numpy(dtype=float)
        samples_low = rng.integers(0, len(low), size=(n_bootstrap, len(low)))
        samples_high = rng.integers(0, len(high), size=(n_bootstrap, len(high)))
        metrics = {
            "mean_decay_low_minus_high_mbps": (
                float(np.nanmean(low_decay) - np.nanmean(high_decay)),
                np.nanmean(low_decay[samples_low], axis=1) - np.nanmean(high_decay[samples_high], axis=1),
                "positive_means_low_cci_more_decay",
            ),
            "drop20_rate_low_minus_high": (
                float(np.nanmean(low_drop20) - np.nanmean(high_drop20)),
                np.nanmean(low_drop20[samples_low], axis=1) - np.nanmean(high_drop20[samples_high], axis=1),
                "positive_means_low_cci_more_drops",
            ),
            "stable10_rate_low_minus_high": (
                float(np.nanmean(low_stable10) - np.nanmean(high_stable10)),
                np.nanmean(low_stable10[samples_low], axis=1) - np.nanmean(high_stable10[samples_high], axis=1),
                "negative_means_low_cci_less_stable",
            ),
        }
        for metric, (point, samples, direction) in metrics.items():
            rows.append(
                {
                    "horizon_seconds": int(horizon),
                    "instant_dqi_bin": str(instant_bin),
                    "metric": metric,
                    "point_delta_low_minus_high": point,
                    "ci_low": float(np.nanpercentile(samples, 2.5)),
                    "ci_high": float(np.nanpercentile(samples, 97.5)),
                    "low_rows": int(len(low)),
                    "high_rows": int(len(high)),
                    "bootstrap_samples": n_bootstrap,
                    "resample_unit": "candidate_row_within_instant_dqi_bin",
                    "direction": direction,
                }
            )
    return pd.DataFrame(rows)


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
        frame_h = add_interaction_features(frame_h)
        for channel_id in top_channels:
            test_h = frame_h[frame_h["channel_id"].astype(str) == channel_id].copy()
            train_h = frame_h[frame_h["channel_id"].astype(str) != channel_id].copy()
            if len(test_h) < min_rows or len(train_h) < min_rows:
                continue
            train_model = train_h.copy()
            test_model = test_h.copy()
            train_model[TARGET_COLUMN] = train_model[FUTURE_TARGET_COLUMN]
            test_model[TARGET_COLUMN] = test_model[FUTURE_TARGET_COLUMN]
            predictions = test_model.loc[
                :,
                list(
                    dict.fromkeys(
                        list(METADATA_COLUMNS)
                        + [TARGET_COLUMN, RANKING_TARGET_COLUMN, FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN]
                        + list(FULL_FEATURES)
                        + list(ANALYSIS_COLUMNS)
                    )
                ),
            ].copy()
            add_rule_baselines(train_h, predictions)
            predictions["snr_bandwidth_rule_soft_cci_penalty"] = np.clip(
                predictions["snr_bandwidth_rule"].to_numpy(dtype=float) * (0.5 + 0.5 * predictions["cci"].to_numpy(dtype=float)),
                0.0,
                1.0,
            )
            for run, features in (
                ("ridge_snr_bw", ("snr_db", "bandwidth_mhz")),
                ("ridge_snr_bw_cci", ("snr_db", "bandwidth_mhz", "cci")),
                ("ridge_snr_bw_cci_interactions", ("snr_db", "bandwidth_mhz", "cci", "snr_db_x_cci", "bandwidth_mhz_x_cci")),
            ):
                predictions[run], _ = fit_predict_model(
                    train_model,
                    test_model,
                    model_name="ridge",
                    features=features,
                    seed=seed,
                    max_mlp_iter=1,
                )
            metrics_by_run: dict[str, dict[str, Any]] = {}
            for run in ("snr_bandwidth_rule", "snr_bandwidth_rule_soft_cci_penalty", "ridge_snr_bw", "ridge_snr_bw_cci", "ridge_snr_bw_cci_interactions"):
                metrics = evaluate_future_predictions(predictions, run)
                metrics_by_run[run] = metrics
                rows.append(
                    {
                        "horizon_seconds": int(horizon),
                        "holdout_channel_id": channel_id,
                        "test_rows": int(len(test_h)),
                        "train_rows": int(len(train_h)),
                        "run": run,
                        **metrics,
                    }
                )
            for left, right in (
                ("snr_bandwidth_rule_soft_cci_penalty", "snr_bandwidth_rule"),
                ("ridge_snr_bw_cci", "ridge_snr_bw"),
                ("ridge_snr_bw_cci_interactions", "ridge_snr_bw"),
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


def build_paper_table(metrics: pd.DataFrame, delta_ci: pd.DataFrame, cci_gap: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    primary = metrics[metrics["horizon_seconds"] == PRIMARY_HORIZON].copy()
    primary_delta = delta_ci[(delta_ci["horizon_seconds"] == PRIMARY_HORIZON) & (delta_ci["metric"] == "top1_gain_vs_random_mbps")]
    delta_by_left = {row["left_run"]: row for _, row in primary_delta.iterrows()}
    for run in PAPER_RUNS:
        if run not in set(primary["run"]):
            continue
        row = primary[primary["run"] == run].iloc[0]
        delta_row = delta_by_left.get(run)
        rows.append(
            {
                "section": "future_ranking",
                "horizon_seconds": PRIMARY_HORIZON,
                "run": run,
                "features": row["features"],
                "cci_mode": row["cci_mode"],
                "mae": float(row["mae"]),
                "spearman": float(row["spearman"]),
                "ranking_accuracy": float(row["ranking_accuracy"]),
                "top1_gain_vs_random_mbps": float(row["top1_gain_vs_random_mbps"]),
                "mean_regret_mbps": float(row["mean_regret_mbps"]),
                "top1_delta_vs_no_cci_mbps": float(delta_row["point_delta_left_minus_right"]) if delta_row is not None else float("nan"),
                "top1_delta_ci_low": float(delta_row["ci_low"]) if delta_row is not None else float("nan"),
                "top1_delta_ci_high": float(delta_row["ci_high"]) if delta_row is not None else float("nan"),
            }
        )
    gap_primary = cci_gap[(cci_gap["horizon_seconds"] == PRIMARY_HORIZON) & (cci_gap["metric"] == "mean_decay_low_minus_high_mbps")]
    for _, row in gap_primary.iterrows():
        rows.append(
            {
                "section": "cci_decay_gap",
                "horizon_seconds": PRIMARY_HORIZON,
                "run": f"low_vs_high_cci_{row['instant_dqi_bin']}",
                "features": "snr_bandwidth_rule bins",
                "cci_mode": "stability_stratifier",
                "mae": float("nan"),
                "spearman": float("nan"),
                "ranking_accuracy": float("nan"),
                "top1_gain_vs_random_mbps": float("nan"),
                "mean_regret_mbps": float("nan"),
                "top1_delta_vs_no_cci_mbps": float(row["point_delta_low_minus_high"]),
                "top1_delta_ci_low": float(row["ci_low"]),
                "top1_delta_ci_high": float(row["ci_high"]),
            }
        )
    return pd.DataFrame(rows)


def evaluate_horizon(
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    top_channels: tuple[str, ...],
    seed: int,
    include_mlp: bool,
    max_mlp_iter: int,
    max_mlp_train_rows: int,
    bootstrap_samples: int,
    stratified_bootstrap_samples: int,
    compute_model_strata: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train_h = rows_for_horizon(train, horizon)
    test_h = rows_for_horizon(test, horizon)
    if train_h.empty or test_h.empty:
        raise ValueError(f"Horizon {horizon}s produced an empty train or test partition.")
    predictions, metadata_rows, model_details = add_predictions_for_horizon(
        train_h=train_h,
        test_h=test_h,
        seed=seed,
        include_mlp=include_mlp,
        max_mlp_iter=max_mlp_iter,
        max_mlp_train_rows=max_mlp_train_rows,
    )
    predictions = add_stability_columns(predictions, horizon, top_channels)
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
    if compute_model_strata:
        stratified = stratified_metrics(predictions, horizon, metadata_rows)
        stratified_delta = stratified_delta_confidence_intervals(
            predictions=predictions,
            metadata_rows=metadata_rows,
            horizon=horizon,
            n_bootstrap=stratified_bootstrap_samples,
            seed=seed,
        )
    else:
        stratified = pd.DataFrame()
        stratified_delta = pd.DataFrame()
    stability = stability_summary(predictions)
    interaction = instant_dqi_cci_interaction(predictions)
    group_sizes = pd.concat(
        [
            group_size_distribution(train_h, "train").assign(horizon_seconds=horizon),
            group_size_distribution(test_h, "test").assign(horizon_seconds=horizon),
        ],
        ignore_index=True,
    )
    details = {
        "horizon_seconds": horizon,
        "train_rows_with_future_label": int(len(train_h)),
        "test_rows_with_future_label": int(len(test_h)),
        "models": model_details,
    }
    return predictions, metrics, bootstrap_ci, paired_delta, stratified, stratified_delta, stability, interaction, group_sizes, details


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
        paths.stratified_delta_ci_table_path,
        paths.stability_by_cci_table_path,
        paths.instant_dqi_cci_interaction_table_path,
        paths.cci_decay_gap_ci_table_path,
        paths.channel_holdout_table_path,
        paths.group_size_table_path,
        paths.paper_table_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    horizons = tuple(sorted({int(value) for value in args.horizons}))
    model_strata_horizons = set(int(value) for value in args.model_strata_horizons)
    if PRIMARY_HORIZON not in horizons:
        raise ValueError(f"The primary horizon {PRIMARY_HORIZON}s must be included in --horizons.")

    df = load_samples(paths.input_path)
    top_channels = tuple(df["channel_id"].astype(str).value_counts().head(args.channel_holdout_top_n).index.tolist())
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
    all_stratified: list[pd.DataFrame] = []
    all_stratified_delta: list[pd.DataFrame] = []
    all_stability: list[pd.DataFrame] = []
    all_interaction: list[pd.DataFrame] = []
    all_group_sizes: list[pd.DataFrame] = []
    horizon_details: list[dict[str, Any]] = []

    for horizon in horizons:
        (
            predictions,
            metrics,
            bootstrap_ci,
            paired_delta,
            stratified,
            stratified_delta,
            stability,
            interaction,
            group_sizes,
            details,
        ) = evaluate_horizon(
            train=train,
            test=test,
            horizon=horizon,
            top_channels=top_channels,
            seed=args.seed,
            include_mlp=args.include_mlp,
            max_mlp_iter=args.max_mlp_iter,
            max_mlp_train_rows=args.max_mlp_train_rows,
            bootstrap_samples=args.bootstrap_samples,
            stratified_bootstrap_samples=args.stratified_bootstrap_samples,
            compute_model_strata=horizon in model_strata_horizons,
        )
        all_predictions.append(predictions)
        all_metrics.append(metrics)
        all_bootstrap.append(bootstrap_ci)
        all_delta.append(paired_delta)
        all_stratified.append(stratified)
        all_stratified_delta.append(stratified_delta)
        all_stability.append(stability)
        all_interaction.append(interaction)
        all_group_sizes.append(group_sizes)
        horizon_details.append(details)

    predictions_table = pd.concat(all_predictions, ignore_index=True)
    metrics_table = pd.concat(all_metrics, ignore_index=True)
    bootstrap_ci = pd.concat(all_bootstrap, ignore_index=True)
    paired_delta_ci = pd.concat(all_delta, ignore_index=True)
    stratified_metrics_table = pd.concat(all_stratified, ignore_index=True) if any(not item.empty for item in all_stratified) else pd.DataFrame()
    stratified_delta_ci = pd.concat(all_stratified_delta, ignore_index=True) if any(not item.empty for item in all_stratified_delta) else pd.DataFrame()
    stability_table = pd.concat(all_stability, ignore_index=True)
    interaction_table = pd.concat(all_interaction, ignore_index=True)
    group_sizes_table = pd.concat(all_group_sizes, ignore_index=True)
    cci_gap_ci = cci_decay_gap_confidence_intervals(predictions_table, args.bootstrap_samples, args.seed)
    channel_holdout = channel_holdout_analysis(
        df=df,
        horizons=horizons,
        top_n=args.channel_holdout_top_n,
        min_rows=args.min_channel_holdout_rows,
        seed=args.seed,
    )
    paper_table = build_paper_table(metrics_table, paired_delta_ci, cci_gap_ci)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "target_kind": "future_dqi_stability",
        "future_label_policy": {
            "constructed_after_split": True,
            "horizons_seconds": list(horizons),
            "primary_horizon_seconds": PRIMARY_HORIZON,
            "match_keys": ["device", "channel_id", "timestamp + horizon_seconds"],
            "interpolation": "none",
        },
        "split": split_info,
        "cci_interpretation": "CCI is treated as a temporal stability/coherence factor, not as a primary instantaneous throughput feature.",
        "model_runs": sorted(metrics_table["run"].dropna().astype(str).unique().tolist()),
        "include_mlp": bool(args.include_mlp),
        "paired_comparisons": [{"left_run": left, "right_run": right} for left, right in PAIRED_COMPARISONS],
        "cci_bins": list(CCI_LABELS),
        "speed_bins_kmh": list(SPEED_LABELS),
        "instant_dqi_bins": list(INSTANT_DQI_LABELS),
        "model_strata_horizons": sorted(model_strata_horizons),
        "top_channel_groups": list(top_channels),
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "stratified_samples": args.stratified_bootstrap_samples,
            "resample_unit": "timestamp_group for ranking deltas; candidate_row for decay-gap diagnostics",
            "confidence_interval": "percentile 95%",
        },
        "channel_holdout": {
            "top_n": args.channel_holdout_top_n,
            "min_test_rows": args.min_channel_holdout_rows,
            "models": ["snr_bandwidth_rule", "snr_bandwidth_rule_soft_cci_penalty", "ridge_snr_bw", "ridge_snr_bw_cci", "ridge_snr_bw_cci_interactions"],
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
        "stability_by_cci": stability_table.to_dict(orient="records"),
        "instant_dqi_cci_interaction": interaction_table.to_dict(orient="records"),
        "cci_decay_gap_ci": cci_gap_ci.to_dict(orient="records"),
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
    stratified_delta_ci.to_csv(paths.stratified_delta_ci_table_path, index=False)
    stability_table.to_csv(paths.stability_by_cci_table_path, index=False)
    interaction_table.to_csv(paths.instant_dqi_cci_interaction_table_path, index=False)
    cci_gap_ci.to_csv(paths.cci_decay_gap_ci_table_path, index=False)
    channel_holdout.to_csv(paths.channel_holdout_table_path, index=False)
    group_sizes_table.to_csv(paths.group_size_table_path, index=False)
    paper_table.to_csv(paths.paper_table_path, index=False)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote paired delta CI table: {paths.paired_delta_ci_table_path}")
    print(f"Wrote stability table: {paths.stability_by_cci_table_path}")
    print(f"Wrote interaction table: {paths.instant_dqi_cci_interaction_table_path}")
    print(f"Wrote CCI decay gap CI table: {paths.cci_decay_gap_ci_table_path}")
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

"""Run Berlin V2X cellular DQI v3 future-stability experiments."""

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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from src.experiments.berlin_cellular_dqi_downlink import (
    ANALYSIS_COLUMNS,
    FIGURE_FORMATS,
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
from src.paper_figure_style import FIG_DOUBLE, FIG_SINGLE, PALETTE, apply_paper_style, save_paper_figure


RUN_ID = "berlin_cellular_dqi_downlink_v3_future_stability"
DEFAULT_HORIZONS = (1, 3, 5)
PRIMARY_HORIZON = 3
FUTURE_TARGET_COLUMN = "future_target_value"
FUTURE_THROUGHPUT_COLUMN = "future_throughput_mbps"
BOOTSTRAP_METRICS = (
    "mae",
    "spearman",
    "ranking_accuracy",
    "top1_gain_vs_random_mbps",
    "mean_regret_mbps",
)
MODEL_COLUMNS = (
    "weighted_future",
    "ridge_future",
    "mlp_future",
    "ridge_future_remove_cci",
    "mlp_future_remove_cci",
)
RULE_COLUMNS = (
    "bandwidth_only",
    "max_snr",
    "max_rsrp",
    "snr_bandwidth_rule",
)
PENALTY_COLUMNS = (
    "bandwidth_only_cci_penalty",
    "snr_bandwidth_rule_cci_penalty",
    "mlp_current_cci_penalty",
)
CURRENT_COLUMNS = ("mlp_current",)
PREDICTION_COLUMNS = MODEL_COLUMNS + RULE_COLUMNS + CURRENT_COLUMNS + PENALTY_COLUMNS


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    bootstrap_ci_table_path: Path
    group_size_table_path: Path
    bandwidth_strata_table_path: Path
    candidate_audit_table_path: Path
    top1_gain_fig_stem: Path
    cci_ablation_fig_stem: Path
    bandwidth_strata_fig_stem: Path
    bootstrap_ci_fig_stem: Path
    group_size_fig_stem: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet"),
        help="Processed Berlin V2X cellular downlink DQI sample parquet.",
    )
    parser.add_argument("--run-id", default=RUN_ID, help="Run identifier used in output filenames.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed for reproducibility.")
    parser.add_argument("--holdout-device", default="pc4", help="Device held out for the primary split.")
    parser.add_argument("--min-holdout-rows", type=int, default=1000, help="Minimum rows required for device holdout.")
    parser.add_argument(
        "--min-ranking-groups",
        type=int,
        default=100,
        help="Minimum multi-candidate timestamp groups required in the test split.",
    )
    parser.add_argument("--max-mlp-iter", type=int, default=80, help="Maximum MLP training iterations.")
    parser.add_argument("--bootstrap-samples", type=int, default=1000, help="Timestamp-group bootstrap iterations.")
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=list(DEFAULT_HORIZONS),
        help="Future horizons in seconds. The primary paper horizon is 3 seconds.",
    )
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    run_id = args.run_id
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{run_id}_predictions.csv",
        metrics_table_path=Path("reports/tables") / f"{run_id}_metrics.csv",
        bootstrap_ci_table_path=Path("reports/tables") / f"{run_id}_bootstrap_ci.csv",
        group_size_table_path=Path("reports/tables") / f"{run_id}_group_sizes.csv",
        bandwidth_strata_table_path=Path("reports/tables") / f"{run_id}_bandwidth_strata.csv",
        candidate_audit_table_path=Path("reports/tables") / f"{run_id}_candidate_audit.csv",
        top1_gain_fig_stem=Path("reports/figures/cellular/baseline_comparison") / f"{run_id}_future_top1_gain",
        cci_ablation_fig_stem=Path("reports/figures/cellular/feature_ablation") / f"{run_id}_cci_ablation",
        bandwidth_strata_fig_stem=Path("reports/figures/cellular/stratified_analysis") / f"{run_id}_bandwidth_strata",
        bootstrap_ci_fig_stem=Path("reports/figures/cellular/evaluation_diagnostics") / f"{run_id}_bootstrap_ci",
        group_size_fig_stem=Path("reports/figures/cellular/evaluation_diagnostics") / f"{run_id}_group_sizes",
    )


def add_future_labels(split: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    frame = split.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    future_base = frame[["device", "channel_id", "timestamp", TARGET_COLUMN, RANKING_TARGET_COLUMN]].copy()
    for horizon in horizons:
        future = future_base.copy()
        future["timestamp"] = future["timestamp"] - pd.Timedelta(seconds=horizon)
        future = future.rename(
            columns={
                TARGET_COLUMN: f"future_target_value_{horizon}s",
                RANKING_TARGET_COLUMN: f"future_throughput_mbps_{horizon}s",
            }
        )
        frame = frame.merge(future, on=["device", "channel_id", "timestamp"], how="left")
    return frame


def rows_for_horizon(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    target_col = f"future_target_value_{horizon}s"
    throughput_col = f"future_throughput_mbps_{horizon}s"
    result = frame.dropna(subset=[target_col, throughput_col]).copy()
    result[FUTURE_TARGET_COLUMN] = result[target_col].astype(float)
    result[FUTURE_THROUGHPUT_COLUMN] = result[throughput_col].astype(float)
    return result


def model_frames_for_future_target(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_model = train.copy()
    test_model = test.copy()
    train_model[TARGET_COLUMN] = train_model[FUTURE_TARGET_COLUMN]
    test_model[TARGET_COLUMN] = test_model[FUTURE_TARGET_COLUMN]
    return train_model, test_model


def add_cci_penalty_scores(predictions: pd.DataFrame) -> dict[str, dict[str, Any]]:
    for base_column in ("bandwidth_only", "snr_bandwidth_rule", "mlp_current"):
        penalty_column = f"{base_column}_cci_penalty"
        predictions[penalty_column] = np.clip(
            predictions[base_column].to_numpy(dtype=float) * predictions["cci"].to_numpy(dtype=float),
            0.0,
            1.0,
        )
    return {
        "bandwidth_only_cci_penalty": {
            "base_score": "bandwidth_only",
            "formula": "score = bandwidth_only * cci",
            "interpretation": "CCI as a future-quality confidence penalty on bandwidth-only selection.",
        },
        "snr_bandwidth_rule_cci_penalty": {
            "base_score": "snr_bandwidth_rule",
            "formula": "score = snr_bandwidth_rule * cci",
            "interpretation": "CCI as a future-quality confidence penalty on the SNR+bandwidth rule.",
        },
        "mlp_current_cci_penalty": {
            "base_score": "mlp_current",
            "formula": "score = mlp_current * cci",
            "interpretation": "CCI as a future-quality confidence penalty on the current-throughput MLP score.",
        },
    }


def deterministic_future_ranking_metrics(frame: pd.DataFrame, prediction_column: str) -> dict[str, Any]:
    groups_considered = 0
    best_hits = 0
    selected_values: list[float] = []
    random_values: list[float] = []
    oracle_values: list[float] = []
    regrets: list[float] = []

    for _, group in frame.groupby("timestamp", sort=False):
        if len(group) < 2:
            continue
        groups_considered += 1
        true_values = group[FUTURE_THROUGHPUT_COLUMN].to_numpy(dtype=float)
        pred_values = group[prediction_column].to_numpy(dtype=float)
        pred_best_index = int(np.argmax(pred_values))
        selected = float(true_values[pred_best_index])
        random_expected = float(np.mean(true_values))
        oracle = float(np.max(true_values))
        if selected >= oracle - 1e-12:
            best_hits += 1
        selected_values.append(selected)
        random_values.append(random_expected)
        oracle_values.append(oracle)
        regrets.append(oracle - selected)

    selected_mean = float(np.mean(selected_values)) if selected_values else float("nan")
    random_mean = float(np.mean(random_values)) if random_values else float("nan")
    oracle_mean = float(np.mean(oracle_values)) if oracle_values else float("nan")
    return {
        "ranking_groups": groups_considered,
        "ranking_accuracy": best_hits / groups_considered if groups_considered else float("nan"),
        "top1_predicted_future_throughput_mbps": selected_mean,
        "top1_random_future_throughput_mbps": random_mean,
        "top1_oracle_future_throughput_mbps": oracle_mean,
        "top1_gain_vs_random_mbps": selected_mean - random_mean,
        "top1_gap_to_oracle_mbps": oracle_mean - selected_mean,
        "mean_regret_mbps": float(np.mean(regrets)) if regrets else float("nan"),
        "median_regret_mbps": float(np.median(regrets)) if regrets else float("nan"),
        "p90_regret_mbps": float(np.quantile(regrets, 0.9)) if regrets else float("nan"),
    }


def evaluate_future_predictions(frame: pd.DataFrame, prediction_column: str) -> dict[str, Any]:
    valid = frame.dropna(subset=[FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN, prediction_column]).copy()
    if valid.empty:
        return {
            "mse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            "ranking_groups": 0,
            "ranking_accuracy": float("nan"),
        }
    y_true = valid[FUTURE_TARGET_COLUMN].to_numpy(dtype=float)
    y_pred = valid[prediction_column].to_numpy(dtype=float)
    metrics = {
        "mse": float(np.mean(np.square(y_true - y_pred))),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "pearson": safe_correlation(y_true, y_pred, "pearson"),
        "spearman": safe_correlation(y_true, y_pred, "spearman"),
    }
    metrics.update(deterministic_future_ranking_metrics(valid, prediction_column))
    return metrics


def bandwidth_stratum_frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    group_sizes = frame.groupby("timestamp", sort=False).size()
    eligible_timestamps = set(group_sizes[group_sizes >= 2].index)
    same_bandwidth: list[Any] = []
    different_bandwidth: list[Any] = []
    for timestamp, group in frame[frame["timestamp"].isin(eligible_timestamps)].groupby("timestamp", sort=False):
        if group["bandwidth_mhz"].nunique(dropna=True) == 1:
            same_bandwidth.append(timestamp)
        else:
            different_bandwidth.append(timestamp)
    return {
        "same_bandwidth": frame[frame["timestamp"].isin(same_bandwidth)].copy(),
        "different_bandwidth": frame[frame["timestamp"].isin(different_bandwidth)].copy(),
    }


def bandwidth_stratified_metrics(
    predictions: pd.DataFrame,
    horizon: int,
    prediction_columns: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for stratum, frame in bandwidth_stratum_frames(predictions).items():
        for column in prediction_columns:
            metrics = evaluate_future_predictions(frame, column)
            rows.append(
                {
                    "horizon_seconds": horizon,
                    "stratum": stratum,
                    "run": column,
                    "rows": int(frame[column].notna().sum()) if column in frame else 0,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def precompute_group_arrays(predictions: pd.DataFrame, prediction_columns: tuple[str, ...]) -> dict[str, dict[str, np.ndarray]]:
    rows: dict[str, dict[str, list[float]]] = {
        column: {
            "valid": [],
            "hit": [],
            "selected": [],
            "random": [],
            "oracle": [],
            "regret": [],
            "gain": [],
        }
        for column in prediction_columns
    }
    for _, group in predictions.groupby("timestamp", sort=False):
        valid = len(group) >= 2
        true_values = group[FUTURE_THROUGHPUT_COLUMN].to_numpy(dtype=float)
        random_expected = float(np.mean(true_values)) if valid else float("nan")
        oracle = float(np.max(true_values)) if valid else float("nan")
        for column in prediction_columns:
            rows[column]["valid"].append(float(valid))
            if not valid:
                for key in ("hit", "selected", "random", "oracle", "regret", "gain"):
                    rows[column][key].append(float("nan"))
                continue
            pred_values = group[column].to_numpy(dtype=float)
            pred_best_index = int(np.argmax(pred_values))
            selected = float(true_values[pred_best_index])
            hit = 1.0 if selected >= oracle - 1e-12 else 0.0
            rows[column]["hit"].append(hit)
            rows[column]["selected"].append(selected)
            rows[column]["random"].append(random_expected)
            rows[column]["oracle"].append(oracle)
            rows[column]["regret"].append(oracle - selected)
            rows[column]["gain"].append(selected - random_expected)

    return {
        column: {key: np.asarray(values, dtype=float) for key, values in column_rows.items()}
        for column, column_rows in rows.items()
    }


def bootstrap_confidence_intervals(
    predictions: pd.DataFrame,
    horizon: int,
    prediction_columns: tuple[str, ...],
    point_metrics: dict[str, dict[str, Any]],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + horizon)
    grouped_indices = [group.index.to_numpy(dtype=int) for _, group in predictions.groupby("timestamp", sort=False)]
    n_groups = len(grouped_indices)
    group_arrays = precompute_group_arrays(predictions, prediction_columns)
    rows: list[dict[str, Any]] = []

    for column in prediction_columns:
        samples: dict[str, list[float]] = {metric: [] for metric in BOOTSTRAP_METRICS}
        for _ in range(n_bootstrap):
            sampled_group_ids = rng.integers(0, n_groups, size=n_groups)
            sampled_row_indices = np.concatenate([grouped_indices[index] for index in sampled_group_ids])
            frame = predictions.loc[sampled_row_indices]
            y_true = frame[FUTURE_TARGET_COLUMN].to_numpy(dtype=float)
            y_pred = frame[column].to_numpy(dtype=float)
            samples["mae"].append(float(np.mean(np.abs(y_true - y_pred))))
            samples["spearman"].append(safe_correlation(y_true, y_pred, "spearman"))

            valid_mask = group_arrays[column]["valid"][sampled_group_ids].astype(bool)
            if valid_mask.any():
                samples["ranking_accuracy"].append(float(np.nanmean(group_arrays[column]["hit"][sampled_group_ids][valid_mask])))
                samples["top1_gain_vs_random_mbps"].append(float(np.nanmean(group_arrays[column]["gain"][sampled_group_ids][valid_mask])))
                samples["mean_regret_mbps"].append(float(np.nanmean(group_arrays[column]["regret"][sampled_group_ids][valid_mask])))
            else:
                samples["ranking_accuracy"].append(float("nan"))
                samples["top1_gain_vs_random_mbps"].append(float("nan"))
                samples["mean_regret_mbps"].append(float("nan"))

        for metric, values in samples.items():
            array = np.asarray(values, dtype=float)
            rows.append(
                {
                    "horizon_seconds": horizon,
                    "run": column,
                    "metric": metric,
                    "point_estimate": point_metrics[column].get(metric, float("nan")),
                    "ci_low": float(np.nanpercentile(array, 2.5)),
                    "ci_high": float(np.nanpercentile(array, 97.5)),
                    "bootstrap_samples": n_bootstrap,
                    "resample_unit": "timestamp_group",
                }
            )
    return pd.DataFrame(rows)


def candidate_audit(df: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(scope: str, metric: str, value: Any, note: str) -> None:
        rows.append({"scope": scope, "metric": metric, "value": value, "note": note})

    for scope, frame in (("all", df), ("train", train), ("test", test)):
        timestamp_sizes = frame.groupby("timestamp", sort=False).size()
        timestamp_device_sizes = frame.groupby(["timestamp", "device"], sort=False).size()
        add(scope, "rows", int(len(frame)), "Rows before future-label filtering.")
        add(scope, "timestamp_groups", int(len(timestamp_sizes)), "Groups used for approximate timestamp ranking.")
        add(scope, "timestamp_groups_size_ge_2", int((timestamp_sizes >= 2).sum()), "Ranking-eligible timestamp groups.")
        add(scope, "timestamp_device_groups", int(len(timestamp_device_sizes)), "Strict same-device timestamp groups.")
        add(
            scope,
            "timestamp_device_groups_size_ge_2",
            int((timestamp_device_sizes >= 2).sum()),
            "If zero, the trace has no same-device simultaneous multi-candidate group.",
        )
        add(scope, "timestamp_device_max_size", int(timestamp_device_sizes.max()), "Maximum same-device candidates per timestamp.")

    for horizon in horizons:
        for scope, frame in (("train", train), ("test", test)):
            horizon_frame = rows_for_horizon(frame, horizon)
            add(f"{scope}_{horizon}s", "future_label_rows", int(len(horizon_frame)), "Rows with exact same device/channel future label.")
            add(
                f"{scope}_{horizon}s",
                "future_label_share",
                float(len(horizon_frame) / len(frame)) if len(frame) else float("nan"),
                "Share retained after exact future-label matching.",
            )
            add(
                f"{scope}_{horizon}s",
                "future_ranking_groups",
                int((horizon_frame.groupby("timestamp", sort=False).size() >= 2).sum()),
                "Ranking-eligible groups after future-label filtering.",
            )

    return pd.DataFrame(rows)


def display_name(column: str) -> str:
    names = {
        "weighted_future": "Weighted future",
        "ridge_future": "Ridge future",
        "mlp_future": "MLP future",
        "ridge_future_remove_cci": "Ridge no CCI",
        "mlp_future_remove_cci": "MLP no CCI",
        "bandwidth_only": "Bandwidth only",
        "max_snr": "Max SNR",
        "max_rsrp": "Max RSRP",
        "snr_bandwidth_rule": "SNR+BW rule",
        "mlp_current": "MLP current",
        "bandwidth_only_cci_penalty": "BW x CCI",
        "snr_bandwidth_rule_cci_penalty": "SNR+BW x CCI",
        "mlp_current_cci_penalty": "MLP current x CCI",
    }
    return names.get(column, column)


def write_top1_gain_figure(metrics_table: pd.DataFrame, output_stem: Path, primary_horizon: int) -> None:
    rows = metrics_table[metrics_table["horizon_seconds"] == primary_horizon].copy()
    rows = rows[rows["run"].isin(("weighted_future", "ridge_future", "mlp_future", "bandwidth_only", "snr_bandwidth_rule", "bandwidth_only_cci_penalty", "snr_bandwidth_rule_cci_penalty", "mlp_current_cci_penalty"))]
    rows["label"] = rows["run"].map(display_name)
    rows = rows.sort_values("top1_gain_vs_random_mbps", ascending=False)

    fig, axis = plt.subplots(figsize=FIG_DOUBLE)
    axis.bar(rows["label"], rows["top1_gain_vs_random_mbps"], color=PALETTE["blue"])
    axis.set_ylabel("Top-1 future gain vs random (Mbps)")
    axis.set_xlabel("Method")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_cci_ablation_figure(metrics_table: pd.DataFrame, output_stem: Path, primary_horizon: int) -> None:
    rows = metrics_table[metrics_table["horizon_seconds"] == primary_horizon].copy()
    rows = rows[rows["run"].isin(("ridge_future", "ridge_future_remove_cci", "mlp_future", "mlp_future_remove_cci"))]
    rows["label"] = rows["run"].map(display_name)

    fig, axis = plt.subplots(figsize=FIG_SINGLE)
    axis.bar(rows["label"], rows["spearman"], color=PALETTE["blue"])
    axis.set_ylabel("Spearman vs future target")
    axis.set_xlabel("CCI ablation")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_bandwidth_strata_figure(strata_table: pd.DataFrame, output_stem: Path, primary_horizon: int) -> None:
    rows = strata_table[strata_table["horizon_seconds"] == primary_horizon].copy()
    rows = rows[rows["run"].isin(("bandwidth_only", "mlp_future", "mlp_future_remove_cci", "mlp_current_cci_penalty"))]
    if rows.empty:
        return
    pivot = rows.pivot(index="run", columns="stratum", values="top1_gain_vs_random_mbps").reindex(
        ["bandwidth_only", "mlp_future", "mlp_future_remove_cci", "mlp_current_cci_penalty"]
    )
    pivot = pivot.dropna(how="all")
    x = np.arange(len(pivot))
    width = 0.36

    fig, axis = plt.subplots(figsize=FIG_DOUBLE)
    for offset, stratum in ((-width / 2, "same_bandwidth"), (width / 2, "different_bandwidth")):
        if stratum in pivot:
            axis.bar(x + offset, pivot[stratum], width=width, label=stratum.replace("_", " "), color=PALETTE["blue"] if stratum == "same_bandwidth" else PALETTE["orange"])
    axis.set_xticks(x)
    axis.set_xticklabels([display_name(item) for item in pivot.index], rotation=25, ha="right")
    axis.set_ylabel("Top-1 future gain vs random (Mbps)")
    axis.set_xlabel("Method")
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    axis.legend(loc="best")
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_bootstrap_ci_figure(bootstrap_ci: pd.DataFrame, output_stem: Path, primary_horizon: int) -> None:
    rows = bootstrap_ci[
        (bootstrap_ci["horizon_seconds"] == primary_horizon)
        & (bootstrap_ci["metric"] == "top1_gain_vs_random_mbps")
        & (bootstrap_ci["run"].isin(("weighted_future", "mlp_future", "bandwidth_only", "bandwidth_only_cci_penalty", "mlp_current_cci_penalty")))
    ].copy()
    rows["label"] = rows["run"].map(display_name)
    rows = rows.sort_values("point_estimate", ascending=False)
    x = np.arange(len(rows))
    lower_error = rows["point_estimate"].to_numpy(dtype=float) - rows["ci_low"].to_numpy(dtype=float)
    upper_error = rows["ci_high"].to_numpy(dtype=float) - rows["point_estimate"].to_numpy(dtype=float)

    fig, axis = plt.subplots(figsize=FIG_DOUBLE)
    axis.errorbar(
        x,
        rows["point_estimate"],
        yerr=np.vstack([lower_error, upper_error]),
        fmt="o",
        color=PALETTE["blue"],
        ecolor=PALETTE["black"],
        elinewidth=1,
        capsize=3,
    )
    axis.set_xticks(x)
    axis.set_xticklabels(rows["label"], rotation=25, ha="right")
    axis.set_ylabel("Top-1 future gain vs random (Mbps)")
    axis.set_xlabel("Method")
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_group_size_figure(group_sizes: pd.DataFrame, output_stem: Path, primary_horizon: int) -> None:
    rows = group_sizes[
        (group_sizes["horizon_seconds"] == primary_horizon)
        & (group_sizes["split"] == "test")
        & (group_sizes["group_size"] != "all")
    ].copy()
    fig, axis = plt.subplots(figsize=FIG_SINGLE)
    axis.bar(rows["group_size"], rows["timestamp_groups"], color=PALETTE["blue"])
    axis.set_xlabel("Future-label timestamp group size")
    axis.set_ylabel("Groups")
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def evaluate_horizon(
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    seed: int,
    max_mlp_iter: int,
    bootstrap_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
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
        )
    )
    predictions = test_h.loc[:, base_columns].copy()
    predictions["horizon_seconds"] = horizon
    metrics_rows: list[dict[str, Any]] = []
    metrics_by_run: dict[str, dict[str, Any]] = {}
    model_details: dict[str, Any] = {}

    y_pred, model_info = fit_predict_model(
        train_h,
        test_h,
        model_name="mlp",
        features=FULL_FEATURES,
        seed=seed,
        max_mlp_iter=max_mlp_iter,
    )
    predictions["mlp_current"] = y_pred
    model_details["mlp_current"] = {"target": "current_target_value", **model_info}

    train_future, test_future = model_frames_for_future_target(train_h, test_h)
    for model_name in ("weighted", "ridge", "mlp"):
        label = f"{model_name}_future"
        y_pred, model_info = fit_predict_model(
            train_future,
            test_future,
            model_name=model_name,
            features=FULL_FEATURES,
            seed=seed,
            max_mlp_iter=max_mlp_iter,
        )
        predictions[label] = y_pred
        model_details[label] = {"target": f"future_target_value_{horizon}s", **model_info}

    no_cci_features = tuple(feature for feature in FULL_FEATURES if feature != "cci")
    for model_name in ("ridge", "mlp"):
        label = f"{model_name}_future_remove_cci"
        y_pred, model_info = fit_predict_model(
            train_future,
            test_future,
            model_name=model_name,
            features=no_cci_features,
            seed=seed,
            max_mlp_iter=max_mlp_iter,
        )
        predictions[label] = y_pred
        model_details[label] = {"target": f"future_target_value_{horizon}s", "removed_feature": "cci", **model_info}

    rule_info = add_rule_baselines(train_h, predictions)
    penalty_info = add_cci_penalty_scores(predictions)

    for column in PREDICTION_COLUMNS:
        metric = evaluate_future_predictions(predictions, column)
        kind = "model"
        if column in RULE_COLUMNS:
            kind = "rule"
        elif column in PENALTY_COLUMNS:
            kind = "cci_penalty"
        elif column in CURRENT_COLUMNS:
            kind = "current_score"
        row = {"horizon_seconds": horizon, "run": column, "kind": kind, **metric}
        if column.endswith("_remove_cci"):
            row["removed_feature"] = "cci"
        metrics_rows.append(row)
        metrics_by_run[column] = metric

    metrics_table = pd.DataFrame(metrics_rows)
    bootstrap_ci = bootstrap_confidence_intervals(
        predictions=predictions,
        horizon=horizon,
        prediction_columns=PREDICTION_COLUMNS,
        point_metrics=metrics_by_run,
        n_bootstrap=bootstrap_samples,
        seed=seed,
    )
    strata = bandwidth_stratified_metrics(predictions, horizon, PREDICTION_COLUMNS)
    group_sizes = pd.concat(
        [
            group_size_distribution(train_h, "train").assign(horizon_seconds=horizon),
            group_size_distribution(test_h, "test").assign(horizon_seconds=horizon),
        ],
        ignore_index=True,
    )
    details = {
        "horizon_seconds": horizon,
        "train_rows_with_future_label": len(train_h),
        "test_rows_with_future_label": len(test_h),
        "future_label_rule": f"Exact timestamp + {horizon}s match within same device and channel_id, constructed after split.",
        "models": model_details,
        "rule_baselines": rule_info,
        "cci_penalties": penalty_info,
    }
    return predictions, metrics_table, bootstrap_ci, group_sizes, {"details": details, "bandwidth_strata": strata}


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    apply_paper_style()
    random.seed(args.seed)
    np.random.seed(args.seed)
    paths = make_paths(args)
    for path in (
        paths.config_path,
        paths.metrics_json_path,
        paths.predictions_path,
        paths.metrics_table_path,
        paths.bootstrap_ci_table_path,
        paths.group_size_table_path,
        paths.bandwidth_strata_table_path,
        paths.candidate_audit_table_path,
        paths.top1_gain_fig_stem,
        paths.cci_ablation_fig_stem,
        paths.bandwidth_strata_fig_stem,
        paths.bootstrap_ci_fig_stem,
        paths.group_size_fig_stem,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    horizons = tuple(sorted({int(value) for value in args.horizons}))
    if PRIMARY_HORIZON not in horizons:
        raise ValueError(f"The primary horizon {PRIMARY_HORIZON}s must be included in --horizons.")

    df = load_samples(paths.input_path)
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
    all_group_sizes: list[pd.DataFrame] = []
    all_strata: list[pd.DataFrame] = []
    horizon_details: list[dict[str, Any]] = []

    for horizon in horizons:
        predictions, metrics_table, bootstrap_ci, group_sizes, extras = evaluate_horizon(
            train=train,
            test=test,
            horizon=horizon,
            seed=args.seed,
            max_mlp_iter=args.max_mlp_iter,
            bootstrap_samples=args.bootstrap_samples,
        )
        all_predictions.append(predictions)
        all_metrics.append(metrics_table)
        all_bootstrap.append(bootstrap_ci)
        all_group_sizes.append(group_sizes)
        all_strata.append(extras["bandwidth_strata"])
        horizon_details.append(extras["details"])

    predictions_table = pd.concat(all_predictions, ignore_index=True)
    metrics_table = pd.concat(all_metrics, ignore_index=True)
    bootstrap_ci = pd.concat(all_bootstrap, ignore_index=True)
    group_sizes = pd.concat(all_group_sizes, ignore_index=True)
    bandwidth_strata = pd.concat(all_strata, ignore_index=True)
    audit_table = candidate_audit(df, train, test, horizons)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "target_kind": "future_throughput_stability",
        "current_target": TARGET_COLUMN,
        "ranking_and_gain_column": FUTURE_THROUGHPUT_COLUMN,
        "future_label_policy": {
            "constructed_after_split": True,
            "match_keys": ["device", "channel_id", "timestamp + horizon_seconds"],
            "interpolation": "none",
            "missing_future_rows": "dropped per horizon",
            "primary_horizon_seconds": PRIMARY_HORIZON,
            "horizons_seconds": list(horizons),
        },
        "features": list(FULL_FEATURES),
        "max_mlp_iter": args.max_mlp_iter,
        "split": split_info,
        "ranking_policy": {
            "ranking_unit": "timestamp_group",
            "eligible_group_rule": "group size >= 2 after future-label filtering",
            "candidate_semantics": "Approximate same-timestamp PCell ranking across observed records; not same-device simultaneous multi-cell selection.",
        },
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resample_unit": "timestamp_group",
            "confidence_interval": "percentile 95%",
            "metrics": list(BOOTSTRAP_METRICS),
        },
        "horizon_details": horizon_details,
        "figure_formats": list(FIGURE_FORMATS),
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
        "group_sizes": group_sizes.to_dict(orient="records"),
        "bandwidth_strata": bandwidth_strata.to_dict(orient="records"),
        "candidate_audit": audit_table.to_dict(orient="records"),
    }

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions_table.to_csv(paths.predictions_path, index=False)
    metrics_table.to_csv(paths.metrics_table_path, index=False)
    bootstrap_ci.to_csv(paths.bootstrap_ci_table_path, index=False)
    group_sizes.to_csv(paths.group_size_table_path, index=False)
    bandwidth_strata.to_csv(paths.bandwidth_strata_table_path, index=False)
    audit_table.to_csv(paths.candidate_audit_table_path, index=False)

    write_top1_gain_figure(metrics_table, paths.top1_gain_fig_stem, PRIMARY_HORIZON)
    write_cci_ablation_figure(metrics_table, paths.cci_ablation_fig_stem, PRIMARY_HORIZON)
    write_bandwidth_strata_figure(bandwidth_strata, paths.bandwidth_strata_fig_stem, PRIMARY_HORIZON)
    write_bootstrap_ci_figure(bootstrap_ci, paths.bootstrap_ci_fig_stem, PRIMARY_HORIZON)
    write_group_size_figure(group_sizes, paths.group_size_fig_stem, PRIMARY_HORIZON)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote bootstrap CI table: {paths.bootstrap_ci_table_path}")
    print(f"Wrote group-size table: {paths.group_size_table_path}")
    print(f"Wrote bandwidth strata table: {paths.bandwidth_strata_table_path}")
    print(f"Wrote candidate audit table: {paths.candidate_audit_table_path}")
    print(
        "Wrote figure stems: "
        f"{paths.top1_gain_fig_stem}, {paths.cci_ablation_fig_stem}, "
        f"{paths.bandwidth_strata_fig_stem}, {paths.bootstrap_ci_fig_stem}, {paths.group_size_fig_stem}"
    )
    return metrics_json


def main() -> int:
    args = parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

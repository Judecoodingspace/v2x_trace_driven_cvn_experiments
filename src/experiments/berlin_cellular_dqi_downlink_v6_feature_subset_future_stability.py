"""Run v6 cellular DQI feature-subset and CCI future-stability experiments."""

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
    RULE_COLUMNS,
    add_rule_baselines,
    group_size_distribution,
)
from src.experiments.berlin_cellular_dqi_downlink_v3_future_stability import (
    FUTURE_TARGET_COLUMN,
    FUTURE_THROUGHPUT_COLUMN,
    PRIMARY_HORIZON,
    add_future_labels,
    bandwidth_stratified_metrics,
    candidate_audit,
    evaluate_future_predictions,
    rows_for_horizon,
)


RUN_ID = "berlin_cellular_dqi_downlink_v6_feature_subset_future_stability"
DEFAULT_HORIZONS = (1, 3, 5)
FEATURE_SUBSETS: dict[str, tuple[str, ...]] = {
    "snr_only": ("snr_db",),
    "rss_only": ("rss_dbm",),
    "bandwidth_only": ("bandwidth_mhz",),
    "cci_only": ("cci",),
    "snr_rss": ("snr_db", "rss_dbm"),
    "snr_bw": ("snr_db", "bandwidth_mhz"),
    "rss_bw": ("rss_dbm", "bandwidth_mhz"),
    "snr_rss_bw": ("snr_db", "rss_dbm", "bandwidth_mhz"),
    "snr_bw_cci": ("snr_db", "bandwidth_mhz", "cci"),
    "snr_rss_bw_cci": ("snr_db", "rss_dbm", "bandwidth_mhz", "cci"),
}
INTERACTION_FEATURES = (
    "snr_db",
    "rss_dbm",
    "bandwidth_mhz",
    "snr_db_x_cci",
    "rss_dbm_x_cci",
    "bandwidth_mhz_x_cci",
)
SPEED_BINS = (-0.001, 5.0, 30.0, 60.0, float("inf"))
SPEED_LABELS = ("0-5", "5-30", "30-60", ">60")
CCI_BINS = (-0.001, 0.33, 0.66, 1.0)
CCI_LABELS = ("low", "mid", "high")
FAST_BOOTSTRAP_METRICS = (
    "mae",
    "ranking_accuracy",
    "top1_gain_vs_random_mbps",
    "mean_regret_mbps",
)
STRATIFIED_RUNS = (
    "bandwidth_only",
    "snr_bandwidth_rule",
    "snr_bandwidth_rule_cci_penalty",
    "ridge_snr_bw",
    "ridge_snr_bw_cci",
    "ridge_snr_rss_bw",
    "ridge_snr_rss_bw_cci",
    "ridge_snr_rss_bw_x_cci",
    "ridge_snr_rss_bw_cci_interactions",
    "mlp_snr_rss_bw",
    "mlp_snr_rss_bw_cci",
    "mlp_snr_rss_bw_x_cci",
    "mlp_snr_rss_bw_cci_interactions",
)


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
    cci_speed_strata_table_path: Path
    candidate_audit_table_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet"))
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--holdout-device", default="pc4")
    parser.add_argument("--min-holdout-rows", type=int, default=1000)
    parser.add_argument("--min-ranking-groups", type=int, default=100)
    parser.add_argument("--max-mlp-iter", type=int, default=40)
    parser.add_argument(
        "--max-mlp-train-rows",
        type=int,
        default=50000,
        help="Deterministic train-row cap for MLP fitting. Linear/rule baselines use all rows.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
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
        cci_speed_strata_table_path=Path("reports/tables") / f"{run_id}_cci_speed_strata.csv",
        candidate_audit_table_path=Path("reports/tables") / f"{run_id}_candidate_audit.csv",
    )


def add_interaction_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["snr_db_x_cci"] = result["snr_db"].to_numpy(dtype=float) * result["cci"].to_numpy(dtype=float)
    result["rss_dbm_x_cci"] = result["rss_dbm"].to_numpy(dtype=float) * result["cci"].to_numpy(dtype=float)
    result["bandwidth_mhz_x_cci"] = result["bandwidth_mhz"].to_numpy(dtype=float) * result["cci"].to_numpy(dtype=float)
    return result


def model_frames_for_future_target(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_model = train.copy()
    test_model = test.copy()
    train_model[TARGET_COLUMN] = train_model[FUTURE_TARGET_COLUMN]
    test_model[TARGET_COLUMN] = test_model[FUTURE_TARGET_COLUMN]
    return add_interaction_features(train_model), add_interaction_features(test_model)


def prediction_metadata(
    run: str,
    kind: str,
    model_name: str | None,
    feature_subset: str | None,
    features: tuple[str, ...],
    cci_mode: str,
) -> dict[str, Any]:
    return {
        "run": run,
        "kind": kind,
        "model_name": model_name,
        "feature_subset": feature_subset,
        "features": ",".join(features),
        "cci_mode": cci_mode,
    }


def training_frame_for_model(
    train_model: pd.DataFrame,
    model_name: str,
    max_mlp_train_rows: int,
    seed: int,
) -> pd.DataFrame:
    if model_name != "mlp" or len(train_model) <= max_mlp_train_rows:
        return train_model
    return train_model.sample(n=max_mlp_train_rows, random_state=seed).sort_index().copy()


def add_subset_predictions(
    train_model: pd.DataFrame,
    test_model: pd.DataFrame,
    seed: int,
    max_mlp_iter: int,
    max_mlp_train_rows: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    predictions = test_model.copy()
    model_details: dict[str, dict[str, Any]] = {}
    metadata: list[dict[str, Any]] = []

    for subset_name, features in FEATURE_SUBSETS.items():
        for model_name in ("ridge", "mlp"):
            label = f"{model_name}_{subset_name}"
            fit_train = training_frame_for_model(train_model, model_name, max_mlp_train_rows, seed)
            y_pred, model_info = fit_predict_model(
                fit_train,
                test_model,
                model_name=model_name,
                features=features,
                seed=seed,
                max_mlp_iter=max_mlp_iter,
            )
            model_info["train_rows_used"] = int(len(fit_train))
            model_info["train_rows_available"] = int(len(train_model))
            predictions[label] = y_pred
            model_details[label] = {"target": "future_target", **model_info}
            metadata.append(
                prediction_metadata(
                    run=label,
                    kind="feature_subset",
                    model_name=model_name,
                    feature_subset=subset_name,
                    features=features,
                    cci_mode="ordinary_feature" if "cci" in features else "absent",
                )
            )

    for model_name in ("ridge", "mlp"):
        label = f"{model_name}_snr_rss_bw_cci_interactions"
        fit_train = training_frame_for_model(train_model, model_name, max_mlp_train_rows, seed)
        y_pred, model_info = fit_predict_model(
            fit_train,
            test_model,
            model_name=model_name,
            features=INTERACTION_FEATURES,
            seed=seed,
            max_mlp_iter=max_mlp_iter,
        )
        model_info["train_rows_used"] = int(len(fit_train))
        model_info["train_rows_available"] = int(len(train_model))
        predictions[label] = y_pred
        model_details[label] = {"target": "future_target", **model_info}
        metadata.append(
            prediction_metadata(
                run=label,
                kind="cci_interaction",
                model_name=model_name,
                feature_subset="snr_rss_bw_cci_interactions",
                features=INTERACTION_FEATURES,
                cci_mode="interaction_terms",
            )
        )

    for model_name in ("ridge", "mlp"):
        base_label = f"{model_name}_snr_rss_bw"
        label = f"{base_label}_x_cci"
        predictions[label] = np.clip(
            predictions[base_label].to_numpy(dtype=float) * predictions["cci"].to_numpy(dtype=float),
            0.0,
            1.0,
        )
        model_details[label] = {
            "target": "future_target",
            "base_score": base_label,
            "formula": f"{base_label} * cci",
        }
        metadata.append(
            prediction_metadata(
                run=label,
                kind="cci_penalty",
                model_name=model_name,
                feature_subset="snr_rss_bw",
                features=FEATURE_SUBSETS["snr_rss_bw"],
                cci_mode="multiplicative_penalty",
            )
        )

    return predictions, model_details, metadata


def add_rule_predictions(
    train_h: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    rule_info = add_rule_baselines(train_h, predictions)
    metadata: list[dict[str, Any]] = []
    for label in RULE_COLUMNS:
        metadata.append(
            prediction_metadata(
                run=label,
                kind="rule",
                model_name=None,
                feature_subset=label,
                features=tuple(rule_info[label]["source_features"]),
                cci_mode="absent",
            )
        )
    predictions["snr_bandwidth_rule_cci_penalty"] = np.clip(
        predictions["snr_bandwidth_rule"].to_numpy(dtype=float) * predictions["cci"].to_numpy(dtype=float),
        0.0,
        1.0,
    )
    rule_info["snr_bandwidth_rule_cci_penalty"] = {
        "type": "cci_penalty",
        "base_score": "snr_bandwidth_rule",
        "formula": "snr_bandwidth_rule * cci",
    }
    metadata.append(
        prediction_metadata(
            run="snr_bandwidth_rule_cci_penalty",
            kind="cci_penalty",
            model_name=None,
            feature_subset="snr_bw_rule",
            features=("snr_db", "bandwidth_mhz"),
            cci_mode="multiplicative_penalty",
        )
    )
    return rule_info, metadata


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


def future_group_metric_frame(frame: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    valid = frame.dropna(subset=[FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN, prediction_column]).copy()
    rows: list[dict[str, Any]] = []
    for timestamp, group in valid.groupby("timestamp", sort=False):
        row_count = int(len(group))
        abs_error_sum = float(np.abs(group[FUTURE_TARGET_COLUMN].to_numpy(dtype=float) - group[prediction_column].to_numpy(dtype=float)).sum())
        throughput = group[FUTURE_THROUGHPUT_COLUMN].to_numpy(dtype=float)
        if row_count >= 2:
            scores = group[prediction_column].to_numpy(dtype=float)
            selected_index = int(np.argmax(scores))
            selected = float(throughput[selected_index])
            random_expected = float(np.mean(throughput))
            oracle = float(np.max(throughput))
            ranking_accuracy = float(selected >= oracle - 1e-12)
            gain = selected - random_expected
            regret = oracle - selected
        else:
            selected = random_expected = oracle = ranking_accuracy = gain = regret = float("nan")
        rows.append(
            {
                "timestamp": timestamp,
                "valid_ranking_group": row_count >= 2,
                "row_count": row_count,
                "abs_error_sum": abs_error_sum,
                "ranking_accuracy": ranking_accuracy,
                "selected_throughput_mbps": selected,
                "random_throughput_mbps": random_expected,
                "oracle_throughput_mbps": oracle,
                "top1_gain_vs_random_mbps": gain,
                "regret_mbps": regret,
            }
        )
    return pd.DataFrame(rows)


def aggregate_future_group_metrics(group_metrics: pd.DataFrame) -> dict[str, float]:
    if group_metrics.empty:
        return {
            "mae": float("nan"),
            "ranking_accuracy": float("nan"),
            "top1_gain_vs_random_mbps": float("nan"),
            "mean_regret_mbps": float("nan"),
        }
    row_count = float(group_metrics["row_count"].sum())
    mae = float(group_metrics["abs_error_sum"].sum() / row_count) if row_count > 0.0 else float("nan")
    ranking_groups = group_metrics[group_metrics["valid_ranking_group"].astype(bool)]
    if ranking_groups.empty:
        return {
            "mae": mae,
            "ranking_accuracy": float("nan"),
            "top1_gain_vs_random_mbps": float("nan"),
            "mean_regret_mbps": float("nan"),
        }
    return {
        "mae": mae,
        "ranking_accuracy": float(ranking_groups["ranking_accuracy"].mean()),
        "top1_gain_vs_random_mbps": float(ranking_groups["top1_gain_vs_random_mbps"].mean()),
        "mean_regret_mbps": float(ranking_groups["regret_mbps"].mean()),
    }


def fast_bootstrap_confidence_intervals(
    predictions: pd.DataFrame,
    horizon: int,
    prediction_columns: tuple[str, ...],
    point_metrics: dict[str, dict[str, Any]],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + horizon)
    frame = predictions.reset_index(drop=True)
    grouped_indices = [group.index.to_numpy(dtype=int) for _, group in frame.groupby("timestamp", sort=False)]
    n_groups = len(grouped_indices)
    if n_groups == 0:
        return pd.DataFrame()
    sampled_group_ids = rng.integers(0, n_groups, size=(n_bootstrap, n_groups))
    target = frame[FUTURE_TARGET_COLUMN].to_numpy(dtype=float)
    throughput = frame[FUTURE_THROUGHPUT_COLUMN].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for column in prediction_columns:
        pred = frame[column].to_numpy(dtype=float)
        row_counts = np.zeros(n_groups, dtype=float)
        abs_error_sums = np.zeros(n_groups, dtype=float)
        valid_ranking = np.zeros(n_groups, dtype=bool)
        hit = np.full(n_groups, np.nan, dtype=float)
        gain = np.full(n_groups, np.nan, dtype=float)
        regret = np.full(n_groups, np.nan, dtype=float)
        for group_index, indices in enumerate(grouped_indices):
            valid_rows = np.isfinite(target[indices]) & np.isfinite(throughput[indices]) & np.isfinite(pred[indices])
            if not valid_rows.any():
                continue
            valid_indices = indices[valid_rows]
            row_counts[group_index] = float(len(valid_indices))
            abs_error_sums[group_index] = float(np.abs(target[valid_indices] - pred[valid_indices]).sum())
            if len(valid_indices) < 2:
                continue
            valid_ranking[group_index] = True
            values = throughput[valid_indices]
            scores = pred[valid_indices]
            selected = float(values[int(np.argmax(scores))])
            random_expected = float(np.mean(values))
            oracle = float(np.max(values))
            hit[group_index] = 1.0 if selected >= oracle - 1e-12 else 0.0
            gain[group_index] = selected - random_expected
            regret[group_index] = oracle - selected

        if not np.any(row_counts):
            continue
        sampled_row_counts = row_counts[sampled_group_ids]
        sampled_valid = valid_ranking[sampled_group_ids]
        sampled_valid_counts = sampled_valid.sum(axis=1)
        samples = {
            "mae": abs_error_sums[sampled_group_ids].sum(axis=1) / sampled_row_counts.sum(axis=1),
            "ranking_accuracy": np.divide(
                np.where(sampled_valid, hit[sampled_group_ids], 0.0).sum(axis=1),
                sampled_valid_counts,
                out=np.full(n_bootstrap, np.nan, dtype=float),
                where=sampled_valid_counts > 0,
            ),
            "top1_gain_vs_random_mbps": np.divide(
                np.where(sampled_valid, gain[sampled_group_ids], 0.0).sum(axis=1),
                sampled_valid_counts,
                out=np.full(n_bootstrap, np.nan, dtype=float),
                where=sampled_valid_counts > 0,
            ),
            "mean_regret_mbps": np.divide(
                np.where(sampled_valid, regret[sampled_group_ids], 0.0).sum(axis=1),
                sampled_valid_counts,
                out=np.full(n_bootstrap, np.nan, dtype=float),
                where=sampled_valid_counts > 0,
            ),
        }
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
                    "ranking_groups": int(valid_ranking.sum()),
                }
            )
    return pd.DataFrame(rows)


def stratified_metrics(
    predictions: pd.DataFrame,
    horizon: int,
    metadata_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    frame = predictions.copy()
    frame["speed_bin"] = pd.cut(frame["speed_kmh"], bins=SPEED_BINS, labels=SPEED_LABELS, include_lowest=True, right=True)
    frame["cci_bin"] = pd.cut(frame["cci"], bins=CCI_BINS, labels=CCI_LABELS, include_lowest=True, right=True)

    rows: list[dict[str, Any]] = []
    for stratifier, labels in (("speed_bin", SPEED_LABELS), ("cci_bin", CCI_LABELS)):
        for label in labels:
            sub = frame[frame[stratifier].astype(str) == str(label)].copy()
            if sub.empty:
                continue
            for meta in metadata_rows:
                run = str(meta["run"])
                metrics = evaluate_future_predictions(sub, run)
                rows.append(
                    {
                        "horizon_seconds": horizon,
                        "stratifier": stratifier,
                        "stratum": str(label),
                        "candidate_rows": int(len(sub)),
                        "mean_speed_kmh": float(sub["speed_kmh"].mean()),
                        "mean_cci": float(sub["cci"].mean()),
                        **meta,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def evaluate_horizon(
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    seed: int,
    max_mlp_iter: int,
    max_mlp_train_rows: int,
    bootstrap_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train_h = rows_for_horizon(train, horizon)
    test_h = rows_for_horizon(test, horizon)
    if train_h.empty or test_h.empty:
        raise ValueError(f"Horizon {horizon}s produced an empty train or test partition.")

    train_model, test_model = model_frames_for_future_target(train_h, test_h)
    prediction_base_columns = list(
        dict.fromkeys(
            list(METADATA_COLUMNS)
            + [TARGET_COLUMN, RANKING_TARGET_COLUMN, FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN]
            + list(FULL_FEATURES)
            + list(ANALYSIS_COLUMNS)
        )
    )
    predictions, model_details, metadata_rows = add_subset_predictions(
        train_model=train_model,
        test_model=test_model,
        seed=seed,
        max_mlp_iter=max_mlp_iter,
        max_mlp_train_rows=max_mlp_train_rows,
    )
    predictions = predictions.loc[:, list(dict.fromkeys(prediction_base_columns + [row["run"] for row in metadata_rows]))].copy()
    rule_info, rule_metadata = add_rule_predictions(train_h, predictions)
    metadata_rows.extend(rule_metadata)

    metrics_table, point_metrics = evaluate_prediction_columns(predictions, horizon, metadata_rows)
    prediction_columns = tuple(str(row["run"]) for row in metadata_rows)
    bootstrap_ci = fast_bootstrap_confidence_intervals(
        predictions=predictions,
        horizon=horizon,
        prediction_columns=prediction_columns,
        point_metrics=point_metrics,
        n_bootstrap=bootstrap_samples,
        seed=seed,
    )
    stratified_columns = tuple(column for column in prediction_columns if column in STRATIFIED_RUNS)
    stratified_metadata_rows = [row for row in metadata_rows if str(row["run"]) in STRATIFIED_RUNS]
    bandwidth_strata = bandwidth_stratified_metrics(predictions, horizon, stratified_columns)
    cci_speed_strata = stratified_metrics(predictions, horizon, stratified_metadata_rows)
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
        "models": model_details,
        "rule_baselines": rule_info,
    }
    predictions["horizon_seconds"] = horizon
    return predictions, metrics_table, bootstrap_ci, group_sizes, bandwidth_strata, cci_speed_strata, details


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
        paths.group_size_table_path,
        paths.bandwidth_strata_table_path,
        paths.cci_speed_strata_table_path,
        paths.candidate_audit_table_path,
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
    all_bandwidth_strata: list[pd.DataFrame] = []
    all_cci_speed_strata: list[pd.DataFrame] = []
    horizon_details: list[dict[str, Any]] = []

    for horizon in horizons:
        predictions, metrics, bootstrap_ci, group_sizes, bandwidth_strata, cci_speed_strata, details = evaluate_horizon(
            train=train,
            test=test,
            horizon=horizon,
            seed=args.seed,
            max_mlp_iter=args.max_mlp_iter,
            max_mlp_train_rows=args.max_mlp_train_rows,
            bootstrap_samples=args.bootstrap_samples,
        )
        all_predictions.append(predictions)
        all_metrics.append(metrics)
        all_bootstrap.append(bootstrap_ci)
        all_group_sizes.append(group_sizes)
        all_bandwidth_strata.append(bandwidth_strata)
        all_cci_speed_strata.append(cci_speed_strata)
        horizon_details.append(details)

    predictions_table = pd.concat(all_predictions, ignore_index=True)
    metrics_table = pd.concat(all_metrics, ignore_index=True)
    bootstrap_ci = pd.concat(all_bootstrap, ignore_index=True)
    group_sizes = pd.concat(all_group_sizes, ignore_index=True)
    bandwidth_strata = pd.concat(all_bandwidth_strata, ignore_index=True)
    cci_speed_strata = pd.concat(all_cci_speed_strata, ignore_index=True)
    audit_table = candidate_audit(df, train, test, horizons)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "target_kind": "future_throughput_stability",
        "future_label_policy": {
            "constructed_after_split": True,
            "primary_horizon_seconds": PRIMARY_HORIZON,
            "horizons_seconds": list(horizons),
            "match_keys": ["device", "channel_id", "timestamp + horizon_seconds"],
            "interpolation": "none",
        },
        "feature_subsets": {key: list(value) for key, value in FEATURE_SUBSETS.items()},
        "interaction_features": list(INTERACTION_FEATURES),
        "max_mlp_iter": args.max_mlp_iter,
        "max_mlp_train_rows": args.max_mlp_train_rows,
        "split": split_info,
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resample_unit": "timestamp_group",
            "confidence_interval": "percentile 95%",
            "metrics": list(FAST_BOOTSTRAP_METRICS),
            "implementation": "precomputed timestamp-group bootstrap; spearman CI is omitted for runtime and kept as a point metric",
        },
        "strata": {
            "speed_bins_kmh": list(SPEED_LABELS),
            "cci_bins": list(CCI_LABELS),
            "runs": list(STRATIFIED_RUNS),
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
        "group_sizes": group_sizes.to_dict(orient="records"),
        "bandwidth_strata": bandwidth_strata.to_dict(orient="records"),
        "cci_speed_strata": cci_speed_strata.to_dict(orient="records"),
        "candidate_audit": audit_table.to_dict(orient="records"),
    }

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions_table.to_csv(paths.predictions_path, index=False)
    metrics_table.to_csv(paths.metrics_table_path, index=False)
    bootstrap_ci.to_csv(paths.bootstrap_ci_table_path, index=False)
    group_sizes.to_csv(paths.group_size_table_path, index=False)
    bandwidth_strata.to_csv(paths.bandwidth_strata_table_path, index=False)
    cci_speed_strata.to_csv(paths.cci_speed_strata_table_path, index=False)
    audit_table.to_csv(paths.candidate_audit_table_path, index=False)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote bootstrap CI table: {paths.bootstrap_ci_table_path}")
    print(f"Wrote group-size table: {paths.group_size_table_path}")
    print(f"Wrote bandwidth strata table: {paths.bandwidth_strata_table_path}")
    print(f"Wrote CCI/speed strata table: {paths.cci_speed_strata_table_path}")
    print(f"Wrote candidate audit table: {paths.candidate_audit_table_path}")
    return metrics_json


def main() -> int:
    args = parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

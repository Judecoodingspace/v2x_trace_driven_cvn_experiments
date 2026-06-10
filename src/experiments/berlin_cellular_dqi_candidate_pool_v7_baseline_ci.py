"""Run v7 candidate-pool current-anchor and bootstrap CI experiments."""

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
    FULL_FEATURES,
    RANDOM_SEED,
    TARGET_COLUMN,
    fit_predict_model,
    safe_correlation,
    to_jsonable,
)
from src.experiments.berlin_cellular_dqi_downlink_v2_baseline_ci import (
    RULE_COLUMNS,
    add_rule_baselines,
    minmax_from_train,
)
from src.experiments.berlin_cellular_dqi_candidate_pool_v5_evidence import (
    DEFAULT_INPUT,
    GROUP_COLUMN,
    QOS_RANKING_COLUMN,
    QOS_TARGET_COLUMN,
    SPECTRAL_RANKING_COLUMN,
    SPECTRAL_TARGET_COLUMN,
    TRACKS,
    TrackSpec,
    candidate_audit,
    load_candidate_pool,
    model_frame,
    prepare_track_frames,
    training_frame_for_model,
)


RUN_ID = "berlin_cellular_dqi_candidate_pool_v7_baseline_ci"
FEATURE_SUBSETS: dict[str, tuple[str, ...]] = {
    "snr_bw": ("snr_db", "bandwidth_mhz"),
    "snr_bw_cci": ("snr_db", "bandwidth_mhz", "cci"),
    "snr_rss_bw": ("snr_db", "rss_dbm", "bandwidth_mhz"),
    "snr_rss_bw_cci": FULL_FEATURES,
}
FULL_MODEL_COLUMNS = ("weighted_full", "ridge_full", "mlp_full")
FEATURE_MODEL_COLUMNS = tuple(
    f"{model_name}_{subset_name}" for subset_name in FEATURE_SUBSETS for model_name in ("ridge", "mlp")
)
CURRENT_BASELINE_COLUMNS = ("current_anchor", "min_age", "recency_rank")
PENALTY_COLUMNS = ("snr_bandwidth_rule_cci_penalty",)
PREDICTION_COLUMNS = FULL_MODEL_COLUMNS + FEATURE_MODEL_COLUMNS + RULE_COLUMNS + PENALTY_COLUMNS + CURRENT_BASELINE_COLUMNS
BOOTSTRAP_METRICS = (
    "ranking_accuracy",
    "top1_gain_vs_random",
    "mean_regret",
    "p90_regret",
    "top3_oracle_hit",
    "ndcg3",
    "ndcg5",
    "regret_gt30_rate",
    "regret_gt50_rate",
)
PAIRED_DELTA_METRICS = ("ranking_accuracy", "top1_gain_vs_random", "mean_regret", "ndcg5")
PAIRED_LEFT_RUNS = (
    "snr_bandwidth_rule",
    "snr_bandwidth_rule_cci_penalty",
    "ridge_snr_bw",
    "ridge_snr_bw_cci",
    "ridge_snr_rss_bw",
    "ridge_snr_rss_bw_cci",
    "mlp_snr_rss_bw_cci",
    "mlp_full",
)
PAIRED_RIGHT_RUNS = ("current_anchor", "min_age", "bandwidth_only", "snr_bandwidth_rule")
AGE_BINS = (-0.001, 0.0, 60.0, 300.0, 600.0, 900.0)
AGE_LABELS = ("0", "0-60", "60-300", "300-600", "600-900")


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    topk_table_path: Path
    bootstrap_ci_table_path: Path
    paired_delta_ci_table_path: Path
    audit_table_path: Path
    bandwidth_strata_table_path: Path
    age_strata_table_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--max-mlp-iter", type=int, default=25)
    parser.add_argument(
        "--max-mlp-train-rows",
        type=int,
        default=50000,
        help="Deterministic train-row cap for MLP fitting. Linear/rule baselines use all rows.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    run_id = args.run_id
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{run_id}_predictions.csv",
        metrics_table_path=Path("reports/tables") / f"{run_id}_metrics.csv",
        topk_table_path=Path("reports/tables") / f"{run_id}_topk_metrics.csv",
        bootstrap_ci_table_path=Path("reports/tables") / f"{run_id}_bootstrap_ci.csv",
        paired_delta_ci_table_path=Path("reports/tables") / f"{run_id}_paired_delta_ci.csv",
        audit_table_path=Path("reports/tables") / f"{run_id}_candidate_audit.csv",
        bandwidth_strata_table_path=Path("reports/tables") / f"{run_id}_bandwidth_strata.csv",
        age_strata_table_path=Path("reports/tables") / f"{run_id}_age_strata.csv",
    )


def prediction_metadata(
    run: str,
    kind: str,
    model_name: str | None,
    feature_subset: str | None,
    features: tuple[str, ...],
    score_semantics: str,
) -> dict[str, Any]:
    return {
        "run": run,
        "kind": kind,
        "model_name": model_name,
        "feature_subset": feature_subset,
        "features": ",".join(features),
        "score_semantics": score_semantics,
    }


def add_current_baselines(train: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, dict[str, Any]]:
    exact_anchor = (
        (predictions["candidate_age_sec"].to_numpy(dtype=float) == 0.0)
        & (predictions["anchor_device"].astype(str).to_numpy() == predictions["candidate_source_device"].astype(str).to_numpy())
        & (predictions["anchor_channel_id"].astype(str).to_numpy() == predictions["channel_id"].astype(str).to_numpy())
    )
    current_anchor = exact_anchor.astype(float)
    groups_with_anchor = set(predictions.loc[exact_anchor, GROUP_COLUMN].astype(str))
    missing_anchor = ~predictions[GROUP_COLUMN].astype(str).isin(groups_with_anchor)
    if missing_anchor.any():
        min_age = predictions.groupby(GROUP_COLUMN)["candidate_age_sec"].transform("min")
        fallback = missing_anchor.to_numpy() & np.isclose(
            predictions["candidate_age_sec"].to_numpy(dtype=float),
            min_age.to_numpy(dtype=float),
        )
        current_anchor = np.where(fallback, 1.0, current_anchor)
    predictions["current_anchor"] = current_anchor

    max_age = float(train["candidate_age_sec"].max())
    if not np.isfinite(max_age) or max_age <= 0.0:
        predictions["min_age"] = 1.0
    else:
        predictions["min_age"] = np.clip(1.0 - predictions["candidate_age_sec"].to_numpy(dtype=float) / max_age, 0.0, 1.0)

    rank_upper = float(train["candidate_rank_recency"].max())
    if not np.isfinite(rank_upper) or rank_upper <= 1.0:
        predictions["recency_rank"] = 1.0
    else:
        predictions["recency_rank"] = np.clip(
            1.0 - (predictions["candidate_rank_recency"].to_numpy(dtype=float) - 1.0) / (rank_upper - 1.0),
            0.0,
            1.0,
        )

    return {
        "current_anchor": {
            "type": "baseline",
            "score": "1 for the anchor device/channel at age 0; if absent, fall back to the minimum-age candidate.",
            "source_features": ["candidate_age_sec", "anchor_device", "anchor_channel_id", "candidate_source_device", "channel_id"],
        },
        "min_age": {
            "type": "baseline",
            "score": "1 - candidate_age_sec / max_train_candidate_age_sec.",
            "source_features": ["candidate_age_sec"],
        },
        "recency_rank": {
            "type": "baseline",
            "score": "Descending normalized candidate_rank_recency.",
            "source_features": ["candidate_rank_recency"],
        },
    }


def add_all_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
    max_mlp_iter: int,
    max_mlp_train_rows: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    train_model = model_frame(train, QOS_TARGET_COLUMN)
    test_model = model_frame(test, QOS_TARGET_COLUMN)
    predictions = test.copy()
    details: dict[str, Any] = {"models": {}, "feature_subsets": {}, "rules": {}, "penalties": {}, "current_baselines": {}}
    metadata: list[dict[str, Any]] = []

    for model_name in ("weighted", "ridge", "mlp"):
        label = f"{model_name}_full"
        fit_train = training_frame_for_model(train_model, model_name, max_mlp_train_rows, seed)
        y_pred, model_info = fit_predict_model(
            fit_train,
            test_model,
            model_name=model_name,
            features=FULL_FEATURES,
            seed=seed,
            max_mlp_iter=max_mlp_iter,
        )
        model_info["train_rows_used"] = int(len(fit_train))
        model_info["train_rows_available"] = int(len(train_model))
        predictions[label] = y_pred
        details["models"][label] = model_info
        metadata.append(prediction_metadata(label, "model", model_name, "full", FULL_FEATURES, "supervised_qos_score"))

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
            details["feature_subsets"][label] = {"features": list(features), **model_info}
            metadata.append(
                prediction_metadata(label, "feature_subset", model_name, subset_name, features, "supervised_qos_score")
            )

    details["rules"] = add_rule_baselines(train_model, predictions)
    for label in RULE_COLUMNS:
        metadata.append(
            prediction_metadata(
                label,
                "rule",
                None,
                label,
                tuple(details["rules"][label]["source_features"]),
                "handcrafted_qos_proxy",
            )
        )

    predictions["snr_bandwidth_rule_cci_penalty"] = np.clip(
        predictions["snr_bandwidth_rule"].to_numpy(dtype=float) * predictions["cci"].to_numpy(dtype=float),
        0.0,
        1.0,
    )
    details["penalties"]["snr_bandwidth_rule_cci_penalty"] = {
        "type": "cci_penalty",
        "base_score": "snr_bandwidth_rule",
        "formula": "snr_bandwidth_rule * cci",
    }
    metadata.append(
        prediction_metadata(
            "snr_bandwidth_rule_cci_penalty",
            "cci_penalty",
            None,
            "snr_bw_rule",
            ("snr_db", "bandwidth_mhz", "cci"),
            "handcrafted_qos_proxy_with_cci_penalty",
        )
    )

    details["current_baselines"] = add_current_baselines(train_model, predictions)
    for label in CURRENT_BASELINE_COLUMNS:
        metadata.append(
            prediction_metadata(
                label,
                "current_baseline",
                None,
                label,
                tuple(details["current_baselines"][label]["source_features"]),
                "candidate_pool_sanity_baseline",
            )
        )

    return predictions, details, metadata


def dcg_at_k(relevance: np.ndarray, order: np.ndarray, k: int) -> float:
    if len(order) == 0:
        return float("nan")
    top_order = order[: min(k, len(order))]
    gains = relevance[top_order]
    discounts = np.log2(np.arange(2, len(top_order) + 2, dtype=float))
    return float(np.sum(gains / discounts))


def ndcg_at_k(relevance: np.ndarray, predicted_order: np.ndarray, k: int) -> float:
    ideal_order = np.argsort(-relevance, kind="mergesort")
    ideal = dcg_at_k(relevance, ideal_order, k)
    if not np.isfinite(ideal) or ideal <= 0.0:
        return float("nan")
    return dcg_at_k(relevance, predicted_order, k) / ideal


def group_metric_frame(
    frame: pd.DataFrame,
    prediction_column: str,
    target_column: str,
    ranking_column: str,
) -> pd.DataFrame:
    valid = frame.dropna(subset=[prediction_column, target_column, ranking_column]).copy()
    rows: list[dict[str, Any]] = []
    for group_id, group in valid.groupby(GROUP_COLUMN, sort=False):
        if len(group) < 2:
            continue
        ranking = group[ranking_column].to_numpy(dtype=float)
        scores = group[prediction_column].to_numpy(dtype=float)
        predicted_order = np.argsort(-scores, kind="mergesort")
        oracle_order = np.argsort(-ranking, kind="mergesort")
        selected = float(ranking[predicted_order[0]])
        random_expected = float(np.mean(ranking))
        oracle = float(ranking[oracle_order[0]])
        regret = oracle - selected
        rows.append(
            {
                GROUP_COLUMN: group_id,
                "group_size": int(len(group)),
                "selected_value": selected,
                "random_value": random_expected,
                "oracle_value": oracle,
                "top1_gain_vs_random": selected - random_expected,
                "regret": regret,
                "ranking_accuracy": float(selected >= oracle - 1e-12),
                "top3_oracle_hit": float(int(oracle_order[0]) in set(predicted_order[: min(3, len(group))])),
                "ndcg3": ndcg_at_k(ranking, predicted_order, 3),
                "ndcg5": ndcg_at_k(ranking, predicted_order, 5),
                "regret_gt30": float(regret > 30.0),
                "regret_gt50": float(regret > 50.0),
            }
        )
    return pd.DataFrame(rows)


def precompute_group_metric_frames(
    frame: pd.DataFrame,
    prediction_columns: tuple[str, ...],
    target_column: str,
    ranking_column: str,
) -> dict[str, pd.DataFrame]:
    needed = [target_column, ranking_column, GROUP_COLUMN, *prediction_columns]
    valid = frame.dropna(subset=needed).reset_index(drop=True).copy()
    rows_by_column: dict[str, list[dict[str, Any]]] = {column: [] for column in prediction_columns}
    if valid.empty:
        return {column: pd.DataFrame() for column in prediction_columns}

    ranking_values = valid[ranking_column].to_numpy(dtype=float)
    score_matrix = valid.loc[:, prediction_columns].to_numpy(dtype=float)
    grouped_indices = valid.groupby(GROUP_COLUMN, sort=False).indices
    for group_id, positions_raw in grouped_indices.items():
        positions = np.asarray(positions_raw, dtype=int)
        if len(positions) < 2:
            continue
        ranking = ranking_values[positions]
        random_expected = float(np.mean(ranking))
        oracle_index = int(np.argmax(ranking))
        oracle = float(ranking[oracle_index])
        group_scores = score_matrix[positions, :]
        group_scores = np.where(np.isfinite(group_scores), group_scores, -np.inf)
        best_indices = np.argmax(group_scores, axis=0)
        for column_index, column in enumerate(prediction_columns):
            scores = group_scores[:, column_index]
            predicted_order = np.argsort(-scores, kind="mergesort")
            selected = float(ranking[best_indices[column_index]])
            regret = oracle - selected
            rows_by_column[column].append(
                {
                    GROUP_COLUMN: group_id,
                    "group_size": int(len(positions)),
                    "selected_value": selected,
                    "random_value": random_expected,
                    "oracle_value": oracle,
                    "top1_gain_vs_random": selected - random_expected,
                    "regret": regret,
                    "ranking_accuracy": float(selected >= oracle - 1e-12),
                    "top3_oracle_hit": float(oracle_index in set(predicted_order[: min(3, len(positions))])),
                    "ndcg3": ndcg_at_k(ranking, predicted_order, 3),
                    "ndcg5": ndcg_at_k(ranking, predicted_order, 5),
                    "regret_gt30": float(regret > 30.0),
                    "regret_gt50": float(regret > 50.0),
                }
            )
    return {column: pd.DataFrame(rows) for column, rows in rows_by_column.items()}


def aggregate_group_metrics(group_metrics: pd.DataFrame) -> dict[str, Any]:
    if group_metrics.empty:
        return {
            "ranking_groups": 0,
            "ranking_accuracy": float("nan"),
            "top1_selected_value": float("nan"),
            "top1_random_value": float("nan"),
            "top1_oracle_value": float("nan"),
            "top1_gain_vs_random": float("nan"),
            "top1_gap_to_oracle": float("nan"),
            "mean_regret": float("nan"),
            "median_regret": float("nan"),
            "p90_regret": float("nan"),
            "top3_oracle_hit": float("nan"),
            "ndcg3": float("nan"),
            "ndcg5": float("nan"),
            "regret_gt30_rate": float("nan"),
            "regret_gt50_rate": float("nan"),
        }
    selected_mean = float(group_metrics["selected_value"].mean())
    random_mean = float(group_metrics["random_value"].mean())
    oracle_mean = float(group_metrics["oracle_value"].mean())
    return {
        "ranking_groups": int(len(group_metrics)),
        "ranking_accuracy": float(group_metrics["ranking_accuracy"].mean()),
        "top1_selected_value": selected_mean,
        "top1_random_value": random_mean,
        "top1_oracle_value": oracle_mean,
        "top1_gain_vs_random": selected_mean - random_mean,
        "top1_gap_to_oracle": oracle_mean - selected_mean,
        "mean_regret": float(group_metrics["regret"].mean()),
        "median_regret": float(group_metrics["regret"].median()),
        "p90_regret": float(group_metrics["regret"].quantile(0.9)),
        "top3_oracle_hit": float(group_metrics["top3_oracle_hit"].mean()),
        "ndcg3": float(group_metrics["ndcg3"].mean()),
        "ndcg5": float(group_metrics["ndcg5"].mean()),
        "regret_gt30_rate": float(group_metrics["regret_gt30"].mean()),
        "regret_gt50_rate": float(group_metrics["regret_gt50"].mean()),
    }


def evaluate_score(
    frame: pd.DataFrame,
    prediction_column: str,
    target_column: str,
    ranking_column: str,
    group_metrics: pd.DataFrame | None = None,
) -> dict[str, Any]:
    valid = frame.dropna(subset=[target_column, ranking_column, prediction_column]).copy()
    if valid.empty:
        return {
            "rows": 0,
            "mse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            **aggregate_group_metrics(pd.DataFrame()),
        }
    y_true = valid[target_column].to_numpy(dtype=float)
    y_pred = valid[prediction_column].to_numpy(dtype=float)
    metrics = {
        "rows": int(len(valid)),
        "mse": float(np.mean(np.square(y_true - y_pred))),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "pearson": safe_correlation(y_true, y_pred, "pearson"),
        "spearman": safe_correlation(y_true, y_pred, "spearman"),
    }
    if group_metrics is None:
        group_metrics = group_metric_frame(valid, prediction_column, target_column, ranking_column)
    metrics.update(aggregate_group_metrics(group_metrics))
    return metrics


def build_metrics(
    predictions: pd.DataFrame,
    spec: TrackSpec,
    metadata_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    qos_rows: list[dict[str, Any]] = []
    spectral_rows: list[dict[str, Any]] = []
    prediction_columns = tuple(str(row["run"]) for row in metadata_rows)
    qos_group_metrics = precompute_group_metric_frames(predictions, prediction_columns, QOS_TARGET_COLUMN, QOS_RANKING_COLUMN)
    spectral_group_metrics = precompute_group_metric_frames(
        predictions,
        prediction_columns,
        SPECTRAL_TARGET_COLUMN,
        SPECTRAL_RANKING_COLUMN,
    )
    for meta in metadata_rows:
        column = str(meta["run"])
        qos_rows.append(
            {
                "evaluation_track": spec.name,
                "pool_mode": spec.pool_mode,
                "label_type": "qos",
                "label_semantics": spec.label_semantics,
                "ranking_value_unit": "Mbps",
                **meta,
                **evaluate_score(predictions, column, QOS_TARGET_COLUMN, QOS_RANKING_COLUMN, qos_group_metrics[column]),
            }
        )
        spectral_rows.append(
            {
                "evaluation_track": spec.name,
                "pool_mode": spec.pool_mode,
                "label_type": "spectral_efficiency",
                "label_semantics": spec.label_semantics,
                "ranking_value_unit": "Mbps/MHz",
                **meta,
                **evaluate_score(
                    predictions,
                    column,
                    SPECTRAL_TARGET_COLUMN,
                    SPECTRAL_RANKING_COLUMN,
                    spectral_group_metrics[column],
                ),
            }
        )
    return pd.DataFrame(qos_rows), pd.DataFrame(spectral_rows)


def topk_metrics_table(metrics: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "evaluation_track",
        "pool_mode",
        "label_type",
        "run",
        "kind",
        "ranking_groups",
        "ranking_accuracy",
        "top1_gain_vs_random",
        "mean_regret",
        "p90_regret",
        "top3_oracle_hit",
        "ndcg3",
        "ndcg5",
        "regret_gt30_rate",
        "regret_gt50_rate",
    ]
    return metrics.loc[:, columns].copy()


def bootstrap_confidence_intervals(
    predictions: pd.DataFrame,
    spec: TrackSpec,
    prediction_columns: tuple[str, ...],
    metadata_rows: list[dict[str, Any]],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    meta_by_run = {str(row["run"]): row for row in metadata_rows}
    per_group = {
        column: group_metrics.set_index(GROUP_COLUMN)
        for column, group_metrics in precompute_group_metric_frames(
            predictions,
            prediction_columns,
            QOS_TARGET_COLUMN,
            QOS_RANKING_COLUMN,
        ).items()
    }
    rows: list[dict[str, Any]] = []
    for column, group_metrics in per_group.items():
        if group_metrics.empty:
            continue
        n_groups = len(group_metrics)
        point = aggregate_group_metrics(group_metrics.reset_index())
        sampled = rng.integers(0, n_groups, size=(n_bootstrap, n_groups))
        regret = group_metrics["regret"].to_numpy(dtype=float)
        samples = {
            "ranking_accuracy": group_metrics["ranking_accuracy"].to_numpy(dtype=float)[sampled].mean(axis=1),
            "top1_gain_vs_random": group_metrics["top1_gain_vs_random"].to_numpy(dtype=float)[sampled].mean(axis=1),
            "mean_regret": regret[sampled].mean(axis=1),
            "p90_regret": np.quantile(regret[sampled], 0.9, axis=1),
            "top3_oracle_hit": group_metrics["top3_oracle_hit"].to_numpy(dtype=float)[sampled].mean(axis=1),
            "ndcg3": np.nanmean(group_metrics["ndcg3"].to_numpy(dtype=float)[sampled], axis=1),
            "ndcg5": np.nanmean(group_metrics["ndcg5"].to_numpy(dtype=float)[sampled], axis=1),
            "regret_gt30_rate": group_metrics["regret_gt30"].to_numpy(dtype=float)[sampled].mean(axis=1),
            "regret_gt50_rate": group_metrics["regret_gt50"].to_numpy(dtype=float)[sampled].mean(axis=1),
        }
        for metric, values in samples.items():
            array = np.asarray(values, dtype=float)
            rows.append(
                {
                    "evaluation_track": spec.name,
                    "pool_mode": spec.pool_mode,
                    "label_type": "qos",
                    "run": column,
                    "kind": meta_by_run[column]["kind"],
                    "metric": metric,
                    "point": point[metric],
                    "ci_low": float(np.nanpercentile(array, 2.5)),
                    "ci_high": float(np.nanpercentile(array, 97.5)),
                    "bootstrap_samples": n_bootstrap,
                    "ranking_groups": int(n_groups),
                }
            )
    return pd.DataFrame(rows)


def paired_delta_confidence_intervals(
    predictions: pd.DataFrame,
    spec: TrackSpec,
    prediction_columns: tuple[str, ...],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 9173)
    per_group = {
        column: group_metrics.set_index(GROUP_COLUMN)
        for column, group_metrics in precompute_group_metric_frames(
            predictions,
            prediction_columns,
            QOS_TARGET_COLUMN,
            QOS_RANKING_COLUMN,
        ).items()
    }
    rows: list[dict[str, Any]] = []
    for left in PAIRED_LEFT_RUNS:
        if left not in per_group or per_group[left].empty:
            continue
        for right in PAIRED_RIGHT_RUNS:
            if left == right or right not in per_group or per_group[right].empty:
                continue
            common = per_group[left].index.intersection(per_group[right].index)
            if len(common) < 2:
                continue
            left_frame = per_group[left].loc[common]
            right_frame = per_group[right].loc[common]
            for metric in PAIRED_DELTA_METRICS:
                left_values = metric_values(left_frame, metric)
                right_values = metric_values(right_frame, metric)
                delta = left_values - right_values
                if np.all(np.isnan(delta)):
                    continue
                sampled = rng.integers(0, len(delta), size=(n_bootstrap, len(delta)))
                samples = np.nanmean(delta[sampled], axis=1)
                rows.append(
                    {
                        "evaluation_track": spec.name,
                        "pool_mode": spec.pool_mode,
                        "label_type": "qos",
                        "left_run": left,
                        "right_run": right,
                        "metric": metric,
                        "point_delta_left_minus_right": float(np.nanmean(delta)),
                        "ci_low": float(np.nanpercentile(samples, 2.5)),
                        "ci_high": float(np.nanpercentile(samples, 97.5)),
                        "bootstrap_samples": n_bootstrap,
                        "ranking_groups": int(len(common)),
                        "direction": "negative_better" if metric == "mean_regret" else "positive_better",
                    }
                )
    return pd.DataFrame(rows)


def metric_values(group_metrics: pd.DataFrame, metric: str) -> np.ndarray:
    if metric == "top1_gain_vs_random":
        return group_metrics["top1_gain_vs_random"].to_numpy(dtype=float)
    if metric == "mean_regret":
        return group_metrics["regret"].to_numpy(dtype=float)
    if metric == "ranking_accuracy":
        return group_metrics["ranking_accuracy"].to_numpy(dtype=float)
    if metric in group_metrics.columns:
        return group_metrics[metric].to_numpy(dtype=float)
    raise KeyError(metric)


def bandwidth_strata_metrics(
    predictions: pd.DataFrame,
    spec: TrackSpec,
    metadata_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    prediction_columns = tuple(str(row["run"]) for row in metadata_rows)
    bandwidth_counts = predictions.groupby(GROUP_COLUMN)["bandwidth_mhz"].nunique(dropna=True)
    strata = {
        "same_bandwidth": bandwidth_counts[bandwidth_counts == 1].index,
        "different_bandwidth": bandwidth_counts[bandwidth_counts > 1].index,
    }
    for stratum, group_ids in strata.items():
        frame = predictions[predictions[GROUP_COLUMN].isin(group_ids)].copy()
        group_metrics_by_run = precompute_group_metric_frames(frame, prediction_columns, QOS_TARGET_COLUMN, QOS_RANKING_COLUMN)
        for meta in metadata_rows:
            column = str(meta["run"])
            metrics = evaluate_score(frame, column, QOS_TARGET_COLUMN, QOS_RANKING_COLUMN, group_metrics_by_run[column])
            rows.append(
                {
                    "evaluation_track": spec.name,
                    "pool_mode": spec.pool_mode,
                    "stratum": stratum,
                    "label_type": "qos",
                    "ranking_value_unit": "Mbps",
                    "groups": int(frame[GROUP_COLUMN].nunique()),
                    **meta,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def selected_age_strata(
    predictions: pd.DataFrame,
    spec: TrackSpec,
    metadata_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    if spec.name != "window_current":
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for meta in metadata_rows:
        column = str(meta["run"])
        valid = predictions.dropna(subset=[column, QOS_RANKING_COLUMN]).copy()
        grouped = valid.groupby(GROUP_COLUMN, sort=False)
        sizes = grouped.size()
        eligible_groups = sizes[sizes >= 2].index
        valid = valid[valid[GROUP_COLUMN].isin(eligible_groups)].copy()
        if valid.empty:
            continue
        grouped = valid.groupby(GROUP_COLUMN, sort=False)
        selected_indices = grouped[column].idxmax()
        selected = valid.loc[selected_indices, [GROUP_COLUMN, "candidate_age_sec", QOS_RANKING_COLUMN]].copy()
        selected = selected.rename(columns={QOS_RANKING_COLUMN: "selected_value"}).set_index(GROUP_COLUMN)
        selected["random_value"] = grouped[QOS_RANKING_COLUMN].mean()
        selected["oracle_value"] = grouped[QOS_RANKING_COLUMN].max()
        selected["regret"] = selected["oracle_value"] - selected["selected_value"]
        selected = selected.reset_index()
        selected["selected_age_bin_sec"] = pd.cut(
            selected["candidate_age_sec"],
            bins=AGE_BINS,
            labels=AGE_LABELS,
            right=True,
            include_lowest=True,
        )
        for age_bin, group in selected.groupby("selected_age_bin_sec", observed=False):
            if group.empty:
                continue
            rows.append(
                {
                    "evaluation_track": spec.name,
                    "pool_mode": spec.pool_mode,
                    "selected_age_bin_sec": str(age_bin),
                    "selected_groups": int(len(group)),
                    **meta,
                    "top1_selected_value": float(group["selected_value"].mean()),
                    "top1_random_value": float(group["random_value"].mean()),
                    "top1_oracle_value": float(group["oracle_value"].mean()),
                    "top1_gain_vs_random": float(group["selected_value"].mean() - group["random_value"].mean()),
                    "top1_gap_to_oracle": float(group["oracle_value"].mean() - group["selected_value"].mean()),
                    "mean_regret": float(group["regret"].mean()),
                    "median_candidate_age_sec": float(group["candidate_age_sec"].median()),
                }
            )
    return pd.DataFrame(rows)


def bandwidth_same_value_feature_contrast(
    predictions: pd.DataFrame,
    spec: TrackSpec,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bandwidth_counts = predictions.groupby(GROUP_COLUMN)["bandwidth_mhz"].nunique(dropna=True)
    same_bandwidth_group_ids = bandwidth_counts[bandwidth_counts == 1].index
    frame = predictions[predictions[GROUP_COLUMN].isin(same_bandwidth_group_ids)].dropna(
        subset=[QOS_RANKING_COLUMN, "snr_db", "rss_dbm", "cci"]
    )
    if frame.empty:
        return pd.DataFrame()
    for feature in ("snr_db", "rss_dbm", "cci"):
        group_rows = []
        for _, group in frame.groupby(GROUP_COLUMN, sort=False):
            if len(group) < 2 or group[feature].nunique(dropna=True) < 2:
                continue
            top_feature = group.loc[group[feature].idxmax(), QOS_RANKING_COLUMN]
            random_value = group[QOS_RANKING_COLUMN].mean()
            oracle_value = group[QOS_RANKING_COLUMN].max()
            group_rows.append(
                {
                    "selected_value": float(top_feature),
                    "random_value": float(random_value),
                    "oracle_value": float(oracle_value),
                    "regret": float(oracle_value - top_feature),
                    "ranking_accuracy": float(top_feature >= oracle_value - 1e-12),
                }
            )
        if not group_rows:
            continue
        group_metrics = pd.DataFrame(group_rows)
        rows.append(
            {
                "evaluation_track": spec.name,
                "pool_mode": spec.pool_mode,
                "stratum": "same_bandwidth",
                "feature": feature,
                "groups": int(len(group_metrics)),
                "ranking_accuracy": float(group_metrics["ranking_accuracy"].mean()),
                "top1_gain_vs_random": float(group_metrics["selected_value"].mean() - group_metrics["random_value"].mean()),
                "mean_regret": float(group_metrics["regret"].mean()),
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
        paths.topk_table_path,
        paths.bootstrap_ci_table_path,
        paths.paired_delta_ci_table_path,
        paths.audit_table_path,
        paths.bandwidth_strata_table_path,
        paths.age_strata_table_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    df = load_candidate_pool(paths.input_path)
    audit = candidate_audit(df)
    all_predictions: list[pd.DataFrame] = []
    all_metrics: list[pd.DataFrame] = []
    all_spectral: list[pd.DataFrame] = []
    all_bootstrap: list[pd.DataFrame] = []
    all_delta: list[pd.DataFrame] = []
    all_bandwidth_strata: list[pd.DataFrame] = []
    all_age_strata: list[pd.DataFrame] = []
    all_same_bw_contrast: list[pd.DataFrame] = []
    track_details: dict[str, Any] = {}

    for spec in TRACKS:
        train, test = prepare_track_frames(df, spec)
        predictions, details, metadata_rows = add_all_predictions(
            train=train,
            test=test,
            seed=args.seed,
            max_mlp_iter=args.max_mlp_iter,
            max_mlp_train_rows=args.max_mlp_train_rows,
        )
        prediction_columns = tuple(str(row["run"]) for row in metadata_rows)
        qos_metrics, spectral_metrics = build_metrics(predictions, spec, metadata_rows)
        bootstrap_ci = bootstrap_confidence_intervals(
            predictions=predictions,
            spec=spec,
            prediction_columns=prediction_columns,
            metadata_rows=metadata_rows,
            n_bootstrap=args.bootstrap_samples,
            seed=args.seed,
        )
        paired_delta_ci = paired_delta_confidence_intervals(
            predictions=predictions,
            spec=spec,
            prediction_columns=prediction_columns,
            n_bootstrap=args.bootstrap_samples,
            seed=args.seed,
        )
        bandwidth_strata = bandwidth_strata_metrics(predictions, spec, metadata_rows)
        age_strata = selected_age_strata(predictions, spec, metadata_rows)
        same_bw_contrast = bandwidth_same_value_feature_contrast(predictions, spec)

        all_predictions.append(predictions)
        all_metrics.append(qos_metrics)
        all_spectral.append(spectral_metrics)
        all_bootstrap.append(bootstrap_ci)
        all_delta.append(paired_delta_ci)
        all_bandwidth_strata.append(bandwidth_strata)
        if not age_strata.empty:
            all_age_strata.append(age_strata)
        if not same_bw_contrast.empty:
            all_same_bw_contrast.append(same_bw_contrast)
        track_details[spec.name] = {
            "pool_mode": spec.pool_mode,
            "label_semantics": spec.label_semantics,
            "paper_role": spec.paper_role,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_groups": int(train[GROUP_COLUMN].nunique()),
            "test_groups": int(test[GROUP_COLUMN].nunique()),
            "test_ranking_groups_qos": int((test.groupby(GROUP_COLUMN).size() >= 2).sum()),
            **details,
        }

    predictions_table = pd.concat(all_predictions, ignore_index=True)
    metrics_table = pd.concat(all_metrics + all_spectral, ignore_index=True)
    topk_table = topk_metrics_table(metrics_table)
    bootstrap_ci = pd.concat(all_bootstrap, ignore_index=True)
    paired_delta_ci = pd.concat(all_delta, ignore_index=True)
    bandwidth_strata = pd.concat(all_bandwidth_strata, ignore_index=True)
    age_strata = pd.concat(all_age_strata, ignore_index=True) if all_age_strata else pd.DataFrame()
    same_bw_contrast = pd.concat(all_same_bw_contrast, ignore_index=True) if all_same_bw_contrast else pd.DataFrame()

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "features": list(FULL_FEATURES),
        "feature_subsets": {key: list(value) for key, value in FEATURE_SUBSETS.items()},
        "max_mlp_iter": args.max_mlp_iter,
        "max_mlp_train_rows": args.max_mlp_train_rows,
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resample_unit": "candidate_group_id",
            "confidence_interval": "percentile 95%",
            "metrics": list(BOOTSTRAP_METRICS),
        },
        "paired_delta_ci": {
            "left_runs": list(PAIRED_LEFT_RUNS),
            "right_runs": list(PAIRED_RIGHT_RUNS),
            "metrics": list(PAIRED_DELTA_METRICS),
            "delta": "left_run - right_run",
        },
        "current_anchor_baseline": {
            "purpose": "Tests whether candidate-pool gains merely reproduce keeping the current anchor channel.",
            "fallback": "If no exact anchor row exists in a group, score the minimum-age candidate.",
        },
        "same_bandwidth_contrast": {
            "purpose": "Checks whether non-bandwidth features retain top-1 signal inside equal-bandwidth candidate groups.",
            "features": ["snr_db", "rss_dbm", "cci"],
        },
        "tracks": {
            spec.name: {
                "pool_mode": spec.pool_mode,
                "target_source": spec.target_source,
                "ranking_source": spec.ranking_source,
                "label_semantics": spec.label_semantics,
                "paper_role": spec.paper_role,
                "require_future_label": spec.require_future_label,
            }
            for spec in TRACKS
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
        "track_details": track_details,
        "candidate_audit": audit.to_dict(orient="records"),
        "metrics": metrics_table.to_dict(orient="records"),
        "topk_metrics": topk_table.to_dict(orient="records"),
        "bootstrap_ci": bootstrap_ci.to_dict(orient="records"),
        "paired_delta_ci": paired_delta_ci.to_dict(orient="records"),
        "bandwidth_strata": bandwidth_strata.to_dict(orient="records"),
        "age_strata": age_strata.to_dict(orient="records"),
        "same_bandwidth_feature_contrast": same_bw_contrast.to_dict(orient="records"),
    }

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions_table.to_csv(paths.predictions_path, index=False)
    metrics_table.to_csv(paths.metrics_table_path, index=False)
    topk_table.to_csv(paths.topk_table_path, index=False)
    bootstrap_ci.to_csv(paths.bootstrap_ci_table_path, index=False)
    paired_delta_ci.to_csv(paths.paired_delta_ci_table_path, index=False)
    audit.to_csv(paths.audit_table_path, index=False)
    bandwidth_strata.to_csv(paths.bandwidth_strata_table_path, index=False)
    age_strata.to_csv(paths.age_strata_table_path, index=False)
    same_bw_path = Path("reports/tables") / f"{args.run_id}_same_bandwidth_feature_contrast.csv"
    same_bw_contrast.to_csv(same_bw_path, index=False)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote top-k table: {paths.topk_table_path}")
    print(f"Wrote bootstrap CI table: {paths.bootstrap_ci_table_path}")
    print(f"Wrote paired delta CI table: {paths.paired_delta_ci_table_path}")
    print(f"Wrote audit table: {paths.audit_table_path}")
    print(f"Wrote bandwidth strata table: {paths.bandwidth_strata_table_path}")
    print(f"Wrote age strata table: {paths.age_strata_table_path}")
    print(f"Wrote same-bandwidth feature contrast table: {same_bw_path}")
    return metrics_json


def main() -> int:
    args = parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

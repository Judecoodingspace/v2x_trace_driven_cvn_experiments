"""Run Berlin V2X cellular DQI v5 candidate-pool evidence experiments."""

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
    FIGURE_FORMATS,
    FULL_FEATURES,
    RANDOM_SEED,
    RANKING_TARGET_COLUMN,
    TARGET_COLUMN,
    fit_predict_model,
    safe_correlation,
    to_jsonable,
)
from src.experiments.berlin_cellular_dqi_downlink_v2_baseline_ci import (
    RULE_COLUMNS,
    add_rule_baselines,
)
from src.paper_figure_style import FIG_DOUBLE, FIG_SINGLE, PALETTE, apply_paper_style, save_paper_figure


RUN_ID = "berlin_cellular_dqi_candidate_pool_v5_evidence"
DEFAULT_INPUT = Path("data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4.parquet")
GROUP_COLUMN = "candidate_group_id"
FUTURE_TARGET_3S = "future_target_value_3s"
FUTURE_THROUGHPUT_3S = "future_throughput_mbps_3s"
SPECTRAL_TARGET_COLUMN = "spectral_efficiency_target"
SPECTRAL_RANKING_COLUMN = "spectral_efficiency_mbps_per_mhz"
QOS_TARGET_COLUMN = "qos_target_value"
QOS_RANKING_COLUMN = "qos_ranking_value"
AGE_BINS = (-0.001, 0.0, 60.0, 300.0, 600.0, 900.0)
AGE_LABELS = ("0", "0-60", "60-300", "300-600", "600-900")
MODEL_COLUMNS = ("weighted_full", "ridge_full", "mlp_full")
ABLATION_COLUMNS = (
    "ridge_remove_snr_db",
    "ridge_remove_rss_dbm",
    "ridge_remove_bandwidth_mhz",
    "ridge_remove_cci",
)
PENALTY_COLUMNS = ("snr_bandwidth_rule_cci_penalty",)
PREDICTION_COLUMNS = MODEL_COLUMNS + ABLATION_COLUMNS + RULE_COLUMNS + PENALTY_COLUMNS


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    audit_table_path: Path
    bandwidth_strata_table_path: Path
    spectral_table_path: Path
    age_strata_table_path: Path
    future_top1_fig_stem: Path
    window_age_fig_stem: Path
    bandwidth_strata_fig_stem: Path
    spectral_fig_stem: Path


@dataclass(frozen=True)
class TrackSpec:
    name: str
    pool_mode: str
    target_source: str
    ranking_source: str
    label_semantics: str
    paper_role: str
    require_future_label: bool


TRACKS = (
    TrackSpec(
        name="exact_future",
        pool_mode="exact_timestamp",
        target_source=FUTURE_TARGET_3S,
        ranking_source=FUTURE_THROUGHPUT_3S,
        label_semantics="same_timestamp_future_qos",
        paper_role="primary_future_qos_evidence",
        require_future_label=True,
    ),
    TrackSpec(
        name="window_current",
        pool_mode="same_device_window",
        target_source=TARGET_COLUMN,
        ranking_source=RANKING_TARGET_COLUMN,
        label_semantics="historical_candidate_current_qos",
        paper_role="trace_augmented_candidate_pool_evidence",
        require_future_label=False,
    ),
)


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
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    run_id = args.run_id
    figure_dir = Path("reports/figures/cellular/candidate_pool")
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{run_id}_predictions.csv",
        metrics_table_path=Path("reports/tables") / f"{run_id}_metrics.csv",
        audit_table_path=Path("reports/tables") / f"{run_id}_candidate_audit.csv",
        bandwidth_strata_table_path=Path("reports/tables") / f"{run_id}_bandwidth_strata.csv",
        spectral_table_path=Path("reports/tables") / f"{run_id}_spectral_efficiency.csv",
        age_strata_table_path=Path("reports/tables") / f"{run_id}_age_strata.csv",
        future_top1_fig_stem=figure_dir / f"{run_id}_future_top1_gain",
        window_age_fig_stem=figure_dir / f"{run_id}_window_age_gain",
        bandwidth_strata_fig_stem=figure_dir / f"{run_id}_bandwidth_strata",
        spectral_fig_stem=figure_dir / f"{run_id}_spectral_efficiency",
    )


def required_columns() -> list[str]:
    return [
        GROUP_COLUMN,
        "pool_mode",
        "split",
        "window_seconds",
        "candidate_k",
        "candidate_rank_recency",
        "anchor_timestamp",
        "anchor_device",
        "anchor_channel_id",
        "candidate_timestamp",
        "candidate_age_sec",
        "candidate_source_device",
        "channel_id",
        "dataset",
        "scenario",
        "device",
        "link_id",
        "label_source",
        "future_label_source",
        *FULL_FEATURES,
        "speed_kmh",
        "doppler_shift_hz",
        TARGET_COLUMN,
        RANKING_TARGET_COLUMN,
        FUTURE_TARGET_3S,
        FUTURE_THROUGHPUT_3S,
    ]


def load_candidate_pool(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing candidate pool: {path}")
    df = pd.read_parquet(path, columns=required_columns())
    for column in ("anchor_timestamp", "candidate_timestamp"):
        df[column] = pd.to_datetime(df[column])
    df = df.dropna(subset=[GROUP_COLUMN, "pool_mode", "split", *FULL_FEATURES, TARGET_COLUMN, RANKING_TARGET_COLUMN]).copy()
    df = df[df[TARGET_COLUMN].between(0.0, 1.0, inclusive="both")].copy()
    df = df[df[RANKING_TARGET_COLUMN] >= 0.0].copy()
    df = df[df["bandwidth_mhz"] > 0.0].copy()
    df = df[df["cci"].between(0.0, 1.0, inclusive="both")].copy()
    if df.empty:
        raise ValueError("No valid v4 candidate rows remain after filtering.")
    df[SPECTRAL_RANKING_COLUMN] = df[RANKING_TARGET_COLUMN] / df["bandwidth_mhz"]
    df["future_spectral_efficiency_3s"] = df[FUTURE_THROUGHPUT_3S] / df["bandwidth_mhz"]
    return df.sort_values(["pool_mode", "split", GROUP_COLUMN, "candidate_rank_recency"]).reset_index(drop=True)


def prepare_track_frames(df: pd.DataFrame, spec: TrackSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = df[df["pool_mode"] == spec.pool_mode].copy()
    if spec.require_future_label:
        frame = frame.dropna(subset=[spec.target_source, spec.ranking_source]).copy()
    frame[QOS_TARGET_COLUMN] = frame[spec.target_source].astype(float)
    frame[QOS_RANKING_COLUMN] = frame[spec.ranking_source].astype(float)
    frame["evaluation_track"] = spec.name
    frame["label_semantics"] = spec.label_semantics

    train = frame[frame["split"] == "train"].copy()
    test = frame[frame["split"] == "test"].copy()
    if train.empty or test.empty:
        raise ValueError(f"Track {spec.name} produced an empty train or test split.")

    spectral_source = "future_spectral_efficiency_3s" if spec.name == "exact_future" else SPECTRAL_RANKING_COLUMN
    train, test = add_spectral_target(train, test, spectral_source)
    return train, test


def add_spectral_target(train: pd.DataFrame, test: pd.DataFrame, spectral_column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.dropna(subset=[spectral_column]).copy()
    test = test.dropna(subset=[spectral_column]).copy()
    upper = float(train[spectral_column].max()) if not train.empty else float("nan")
    if not np.isfinite(upper) or upper <= 0.0:
        train[SPECTRAL_TARGET_COLUMN] = float("nan")
        test[SPECTRAL_TARGET_COLUMN] = float("nan")
    else:
        train[SPECTRAL_TARGET_COLUMN] = np.clip(train[spectral_column] / upper, 0.0, 1.0)
        test[SPECTRAL_TARGET_COLUMN] = np.clip(test[spectral_column] / upper, 0.0, 1.0)
    train[SPECTRAL_RANKING_COLUMN] = train[spectral_column].astype(float)
    test[SPECTRAL_RANKING_COLUMN] = test[spectral_column].astype(float)
    train["spectral_efficiency_train_max"] = upper
    test["spectral_efficiency_train_max"] = upper
    return train, test


def model_frame(frame: pd.DataFrame, target_column: str) -> pd.DataFrame:
    result = frame.copy()
    result[TARGET_COLUMN] = result[target_column].astype(float)
    return result


def add_all_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
    max_mlp_iter: int,
    max_mlp_train_rows: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    train_model = model_frame(train, QOS_TARGET_COLUMN)
    test_model = model_frame(test, QOS_TARGET_COLUMN)
    predictions = test.copy()
    details: dict[str, Any] = {"models": {}, "rules": {}, "penalties": {}}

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

    for removed_feature in FULL_FEATURES:
        features = tuple(feature for feature in FULL_FEATURES if feature != removed_feature)
        label = f"ridge_remove_{removed_feature}"
        y_pred, model_info = fit_predict_model(
            train_model,
            test_model,
            model_name="ridge",
            features=features,
            seed=seed,
            max_mlp_iter=max_mlp_iter,
        )
        predictions[label] = y_pred
        details["models"][label] = {"removed_feature": removed_feature, **model_info}

    details["rules"] = add_rule_baselines(train_model, predictions)
    predictions["snr_bandwidth_rule_cci_penalty"] = np.clip(
        predictions["snr_bandwidth_rule"].to_numpy(dtype=float) * predictions["cci"].to_numpy(dtype=float),
        0.0,
        1.0,
    )
    details["penalties"]["snr_bandwidth_rule_cci_penalty"] = {
        "base_score": "snr_bandwidth_rule",
        "formula": "score = snr_bandwidth_rule * cci",
        "interpretation": "CCI as a future/current quality confidence penalty on the SNR+bandwidth rule.",
    }
    return predictions, details


def training_frame_for_model(
    train_model: pd.DataFrame,
    model_name: str,
    max_mlp_train_rows: int,
    seed: int,
) -> pd.DataFrame:
    if model_name != "mlp" or len(train_model) <= max_mlp_train_rows:
        return train_model
    return train_model.sample(n=max_mlp_train_rows, random_state=seed).sort_index().copy()


def deterministic_group_metrics(
    frame: pd.DataFrame,
    prediction_column: str,
    target_column: str,
    ranking_column: str,
    group_column: str = GROUP_COLUMN,
) -> dict[str, Any]:
    valid = frame.dropna(subset=[prediction_column, target_column, ranking_column]).copy()
    if valid.empty:
        groups_considered = 0
        selected_mean = random_mean = oracle_mean = float("nan")
        regrets = pd.Series(dtype=float)
        hits = pd.Series(dtype=bool)
    else:
        grouped = valid.groupby(group_column, sort=False)
        size = grouped.size()
        eligible_groups = size[size >= 2].index
        valid = valid[valid[group_column].isin(eligible_groups)].copy()
        groups_considered = int(len(eligible_groups))
        if groups_considered:
            grouped = valid.groupby(group_column, sort=False)
            selected_indices = grouped[prediction_column].idxmax()
            selected = valid.loc[selected_indices, [group_column, ranking_column]].set_index(group_column)[ranking_column]
            random_expected = grouped[ranking_column].mean()
            oracle = grouped[ranking_column].max()
            common_groups = selected.index.intersection(oracle.index)
            selected = selected.loc[common_groups]
            random_expected = random_expected.loc[common_groups]
            oracle = oracle.loc[common_groups]
            hits = selected >= oracle - 1e-12
            regrets = oracle - selected
            selected_mean = float(selected.mean())
            random_mean = float(random_expected.mean())
            oracle_mean = float(oracle.mean())
        else:
            selected_mean = random_mean = oracle_mean = float("nan")
            regrets = pd.Series(dtype=float)
            hits = pd.Series(dtype=bool)
    return {
        "ranking_groups": groups_considered,
        "ranking_accuracy": float(hits.mean()) if groups_considered else float("nan"),
        "top1_selected_value": selected_mean,
        "top1_random_value": random_mean,
        "top1_oracle_value": oracle_mean,
        "top1_gain_vs_random": selected_mean - random_mean,
        "top1_gap_to_oracle": oracle_mean - selected_mean,
        "mean_regret": float(regrets.mean()) if len(regrets) else float("nan"),
        "median_regret": float(regrets.median()) if len(regrets) else float("nan"),
        "p90_regret": float(regrets.quantile(0.9)) if len(regrets) else float("nan"),
    }


def evaluate_score(
    frame: pd.DataFrame,
    prediction_column: str,
    target_column: str,
    ranking_column: str,
    group_column: str = GROUP_COLUMN,
) -> dict[str, Any]:
    valid = frame.dropna(subset=[target_column, ranking_column, prediction_column]).copy()
    if valid.empty:
        return {
            "rows": 0,
            "mse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            "ranking_groups": 0,
            "ranking_accuracy": float("nan"),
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
    metrics.update(deterministic_group_metrics(valid, prediction_column, target_column, ranking_column, group_column))
    return metrics


def run_kind(column: str) -> str:
    if column in MODEL_COLUMNS:
        return "model"
    if column in ABLATION_COLUMNS:
        return "ablation"
    if column in RULE_COLUMNS:
        return "rule"
    if column in PENALTY_COLUMNS:
        return "cci_penalty"
    return "score"


def score_display_name(column: str) -> str:
    names = {
        "weighted_full": "Weighted",
        "ridge_full": "Ridge",
        "mlp_full": "MLP",
        "ridge_remove_snr_db": "Ridge no SNR",
        "ridge_remove_rss_dbm": "Ridge no RSS",
        "ridge_remove_bandwidth_mhz": "Ridge no BW",
        "ridge_remove_cci": "Ridge no CCI",
        "bandwidth_only": "Bandwidth only",
        "max_snr": "Max SNR",
        "max_rsrp": "Max RSRP",
        "snr_bandwidth_rule": "SNR+BW",
        "snr_bandwidth_rule_cci_penalty": "SNR+BW x CCI",
    }
    return names.get(column, column)


def build_metrics(predictions: pd.DataFrame, spec: TrackSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    qos_rows: list[dict[str, Any]] = []
    spectral_rows: list[dict[str, Any]] = []
    for column in PREDICTION_COLUMNS:
        qos = evaluate_score(predictions, column, QOS_TARGET_COLUMN, QOS_RANKING_COLUMN)
        qos_rows.append(
            {
                "evaluation_track": spec.name,
                "pool_mode": spec.pool_mode,
                "label_type": "qos",
                "label_semantics": spec.label_semantics,
                "run": column,
                "kind": run_kind(column),
                "ranking_value_unit": "Mbps",
                **qos,
            }
        )
        spectral = evaluate_score(predictions, column, SPECTRAL_TARGET_COLUMN, SPECTRAL_RANKING_COLUMN)
        spectral_rows.append(
            {
                "evaluation_track": spec.name,
                "pool_mode": spec.pool_mode,
                "label_type": "spectral_efficiency",
                "label_semantics": spec.label_semantics,
                "run": column,
                "kind": run_kind(column),
                "ranking_value_unit": "Mbps/MHz",
                **spectral,
            }
        )
    return pd.DataFrame(qos_rows), pd.DataFrame(spectral_rows)


def bandwidth_strata_metrics(predictions: pd.DataFrame, spec: TrackSpec) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bandwidth_counts = predictions.groupby(GROUP_COLUMN)["bandwidth_mhz"].nunique(dropna=True)
    strata = {
        "same_bandwidth": bandwidth_counts[bandwidth_counts == 1].index,
        "different_bandwidth": bandwidth_counts[bandwidth_counts > 1].index,
    }
    for stratum, group_ids in strata.items():
        frame = predictions[predictions[GROUP_COLUMN].isin(group_ids)].copy()
        for label_type, target_column, ranking_column, unit in (
            ("qos", QOS_TARGET_COLUMN, QOS_RANKING_COLUMN, "Mbps"),
            ("spectral_efficiency", SPECTRAL_TARGET_COLUMN, SPECTRAL_RANKING_COLUMN, "Mbps/MHz"),
        ):
            for column in PREDICTION_COLUMNS:
                metrics = evaluate_score(frame, column, target_column, ranking_column)
                rows.append(
                    {
                        "evaluation_track": spec.name,
                        "pool_mode": spec.pool_mode,
                        "stratum": stratum,
                        "label_type": label_type,
                        "run": column,
                        "kind": run_kind(column),
                        "groups": int(frame[GROUP_COLUMN].nunique()),
                        "ranking_value_unit": unit,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def selected_age_strata(predictions: pd.DataFrame, spec: TrackSpec) -> pd.DataFrame:
    if spec.name != "window_current":
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for column in PREDICTION_COLUMNS:
        valid = predictions.dropna(subset=[column, QOS_RANKING_COLUMN]).copy()
        grouped = valid.groupby(GROUP_COLUMN, sort=False)
        size = grouped.size()
        eligible_groups = size[size >= 2].index
        valid = valid[valid[GROUP_COLUMN].isin(eligible_groups)].copy()
        if valid.empty:
            continue
        grouped = valid.groupby(GROUP_COLUMN, sort=False)
        selected_indices = grouped[column].idxmax()
        selected_frame = valid.loc[selected_indices, [GROUP_COLUMN, "candidate_age_sec", QOS_RANKING_COLUMN]].copy()
        selected_frame = selected_frame.rename(columns={QOS_RANKING_COLUMN: "selected_value"}).set_index(GROUP_COLUMN)
        selected_frame["random_value"] = grouped[QOS_RANKING_COLUMN].mean()
        selected_frame["oracle_value"] = grouped[QOS_RANKING_COLUMN].max()
        selected_frame["regret"] = selected_frame["oracle_value"] - selected_frame["selected_value"]
        selected_frame = selected_frame.reset_index()
        selected_frame["selected_age_bin_sec"] = pd.cut(
            selected_frame["candidate_age_sec"],
            bins=AGE_BINS,
            labels=AGE_LABELS,
            right=True,
            include_lowest=True,
        )
        for age_bin, group in selected_frame.groupby("selected_age_bin_sec", observed=False):
            if group.empty:
                continue
            selected_mean = float(group["selected_value"].mean())
            random_mean = float(group["random_value"].mean())
            oracle_mean = float(group["oracle_value"].mean())
            rows.append(
                {
                    "evaluation_track": spec.name,
                    "run": column,
                    "kind": run_kind(column),
                    "selected_age_bin_sec": str(age_bin),
                    "selected_groups": int(len(group)),
                    "top1_selected_value": selected_mean,
                    "top1_random_value": random_mean,
                    "top1_oracle_value": oracle_mean,
                    "top1_gain_vs_random": selected_mean - random_mean,
                    "top1_gap_to_oracle": oracle_mean - selected_mean,
                    "mean_regret": float(group["regret"].mean()),
                    "median_candidate_age_sec": float(group["candidate_age_sec"].median()),
                }
            )
    return pd.DataFrame(rows)


def candidate_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (pool_mode, split), frame in df.groupby(["pool_mode", "split"], sort=True):
        group_sizes = frame.groupby(GROUP_COLUMN).size()
        future = frame.dropna(subset=[FUTURE_TARGET_3S, FUTURE_THROUGHPUT_3S])
        future_sizes = future.groupby(GROUP_COLUMN).size()
        bandwidth_counts = frame.groupby(GROUP_COLUMN)["bandwidth_mhz"].nunique(dropna=True)
        rows.append(
            {
                "pool_mode": pool_mode,
                "split": split,
                "rows": int(len(frame)),
                "groups": int(len(group_sizes)),
                "group_size_min": int(group_sizes.min()) if len(group_sizes) else 0,
                "group_size_mean": float(group_sizes.mean()) if len(group_sizes) else float("nan"),
                "group_size_max": int(group_sizes.max()) if len(group_sizes) else 0,
                "future_label_rows": int(len(future)),
                "future_groups_any": int(len(future_sizes)),
                "future_groups_size_ge_2": int((future_sizes >= 2).sum()) if len(future_sizes) else 0,
                "same_bandwidth_groups": int((bandwidth_counts == 1).sum()),
                "different_bandwidth_groups": int((bandwidth_counts > 1).sum()),
                "candidate_age_sec_mean": float(frame["candidate_age_sec"].mean()),
                "candidate_age_sec_p90": float(frame["candidate_age_sec"].quantile(0.9)),
                "candidate_age_sec_max": float(frame["candidate_age_sec"].max()),
            }
        )
    rows.append(
        {
            "pool_mode": "same_device_window",
            "split": "test",
            "rows": None,
            "groups": None,
            "group_size_min": None,
            "group_size_mean": None,
            "group_size_max": None,
            "future_label_rows": None,
            "future_groups_any": None,
            "future_groups_size_ge_2": int(
                (
                    df[(df["pool_mode"] == "same_device_window") & (df["split"] == "test")]
                    .dropna(subset=[FUTURE_TARGET_3S, FUTURE_THROUGHPUT_3S])
                    .groupby(GROUP_COLUMN)
                    .size()
                    >= 2
                ).sum()
            ),
            "same_bandwidth_groups": None,
            "different_bandwidth_groups": None,
            "candidate_age_sec_mean": None,
            "candidate_age_sec_p90": None,
            "candidate_age_sec_max": None,
            "note": "Window-pool future ranking is disabled when this value is zero.",
        }
    )
    return pd.DataFrame(rows)


def write_future_top1_figure(metrics: pd.DataFrame, output_stem: Path) -> None:
    rows = metrics[(metrics["evaluation_track"] == "exact_future") & (metrics["label_type"] == "qos")].copy()
    rows = rows[rows["kind"].isin(["model", "rule", "cci_penalty"])]
    rows["label"] = rows["run"].map(score_display_name)
    rows = rows.sort_values("top1_gain_vs_random", ascending=False)
    colors = [PALETTE["blue"] if kind == "model" else PALETTE["gray"] for kind in rows["kind"]]
    fig, axis = plt.subplots(figsize=FIG_DOUBLE)
    axis.bar(rows["label"], rows["top1_gain_vs_random"], color=colors)
    axis.set_ylabel("Top-1 future gain vs random (Mbps)")
    axis.set_xlabel("Method")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_window_age_figure(age_table: pd.DataFrame, output_stem: Path) -> None:
    rows = age_table[age_table["run"].isin(["mlp_full", "snr_bandwidth_rule", "bandwidth_only"])].copy()
    if rows.empty:
        return
    pivot = rows.pivot(index="selected_age_bin_sec", columns="run", values="top1_gain_vs_random").reindex(AGE_LABELS)
    pivot = pivot.dropna(how="all")
    x = np.arange(len(pivot))
    width = 0.24
    fig, axis = plt.subplots(figsize=FIG_DOUBLE)
    for offset, column, color in (
        (-width, "mlp_full", PALETTE["blue"]),
        (0.0, "snr_bandwidth_rule", PALETTE["orange"]),
        (width, "bandwidth_only", PALETTE["gray"]),
    ):
        if column in pivot:
            axis.bar(x + offset, pivot[column], width=width, label=score_display_name(column), color=color)
    axis.set_xticks(x)
    axis.set_xticklabels(pivot.index)
    axis.set_xlabel("Selected candidate age (s)")
    axis.set_ylabel("Top-1 current gain vs random (Mbps)")
    axis.legend(loc="best")
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_bandwidth_strata_figure(strata: pd.DataFrame, output_stem: Path) -> None:
    rows = strata[
        (strata["evaluation_track"] == "window_current")
        & (strata["label_type"] == "qos")
        & (strata["run"].isin(["mlp_full", "snr_bandwidth_rule", "bandwidth_only"]))
    ].copy()
    if rows.empty:
        return
    pivot = rows.pivot(index="run", columns="stratum", values="top1_gain_vs_random").reindex(
        ["mlp_full", "snr_bandwidth_rule", "bandwidth_only"]
    )
    x = np.arange(len(pivot))
    width = 0.36
    fig, axis = plt.subplots(figsize=FIG_SINGLE)
    for offset, stratum, color in (
        (-width / 2, "same_bandwidth", PALETTE["blue"]),
        (width / 2, "different_bandwidth", PALETTE["orange"]),
    ):
        if stratum in pivot:
            axis.bar(x + offset, pivot[stratum], width=width, label=stratum.replace("_", " "), color=color)
    axis.set_xticks(x)
    axis.set_xticklabels([score_display_name(item) for item in pivot.index], rotation=25, ha="right")
    axis.set_ylabel("Top-1 current gain vs random (Mbps)")
    axis.set_xlabel("Method")
    axis.legend(loc="best")
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_spectral_figure(spectral: pd.DataFrame, output_stem: Path) -> None:
    rows = spectral[
        (spectral["evaluation_track"] == "window_current")
        & (spectral["run"].isin(["mlp_full", "snr_bandwidth_rule", "bandwidth_only"]))
    ].copy()
    if rows.empty:
        return
    rows["label"] = rows["run"].map(score_display_name)
    rows = rows.sort_values("top1_gain_vs_random", ascending=False)
    fig, axis = plt.subplots(figsize=FIG_SINGLE)
    axis.bar(rows["label"], rows["top1_gain_vs_random"], color=PALETTE["green"])
    axis.set_ylabel("Top-1 gain vs random (Mbps/MHz)")
    axis.set_xlabel("Method")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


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
        paths.audit_table_path,
        paths.bandwidth_strata_table_path,
        paths.spectral_table_path,
        paths.age_strata_table_path,
        paths.future_top1_fig_stem,
        paths.window_age_fig_stem,
        paths.bandwidth_strata_fig_stem,
        paths.spectral_fig_stem,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    df = load_candidate_pool(paths.input_path)
    audit = candidate_audit(df)
    all_predictions: list[pd.DataFrame] = []
    all_metrics: list[pd.DataFrame] = []
    all_spectral: list[pd.DataFrame] = []
    all_bandwidth_strata: list[pd.DataFrame] = []
    all_age_strata: list[pd.DataFrame] = []
    track_details: dict[str, Any] = {}

    for spec in TRACKS:
        train, test = prepare_track_frames(df, spec)
        predictions, details = add_all_predictions(
            train,
            test,
            args.seed,
            args.max_mlp_iter,
            args.max_mlp_train_rows,
        )
        qos_metrics, spectral_metrics = build_metrics(predictions, spec)
        all_predictions.append(predictions)
        all_metrics.append(qos_metrics)
        all_spectral.append(spectral_metrics)
        all_bandwidth_strata.append(bandwidth_strata_metrics(predictions, spec))
        age_strata = selected_age_strata(predictions, spec)
        if not age_strata.empty:
            all_age_strata.append(age_strata)
        track_details[spec.name] = {
            "pool_mode": spec.pool_mode,
            "label_semantics": spec.label_semantics,
            "paper_role": spec.paper_role,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_groups": int(train[GROUP_COLUMN].nunique()),
            "test_groups": int(test[GROUP_COLUMN].nunique()),
            "test_ranking_groups_qos": int((test.groupby(GROUP_COLUMN).size() >= 2).sum()),
            "spectral_efficiency_train_max": float(train["spectral_efficiency_train_max"].iloc[0]),
            **details,
        }

    predictions_table = pd.concat(all_predictions, ignore_index=True)
    metrics_table = pd.concat(all_metrics, ignore_index=True)
    spectral_table = pd.concat(all_spectral, ignore_index=True)
    bandwidth_strata = pd.concat(all_bandwidth_strata, ignore_index=True)
    age_strata = pd.concat(all_age_strata, ignore_index=True) if all_age_strata else pd.DataFrame()

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "features": list(FULL_FEATURES),
        "max_mlp_iter": args.max_mlp_iter,
        "max_mlp_train_rows": args.max_mlp_train_rows,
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
        "claim_boundary": {
            "exact_future": "Primary future-QoS evidence using same-timestamp observed PCell groups.",
            "window_current": "Trace-augmented route-window candidate benchmark; not simultaneous multi-channel sensing.",
            "disabled_claim": "Do not claim same_device_window future-QoS ranking unless future_groups_size_ge_2 is nonzero.",
        },
        "rule_baselines": list(RULE_COLUMNS),
        "spectral_efficiency": {
            "role": "auxiliary bandwidth-control evaluation, not the primary training target",
            "normalization": "divided by the corresponding train split maximum and clipped to [0, 1]",
        },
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
        "track_details": track_details,
        "candidate_audit": audit.to_dict(orient="records"),
        "metrics": metrics_table.to_dict(orient="records"),
        "spectral_efficiency": spectral_table.to_dict(orient="records"),
        "bandwidth_strata": bandwidth_strata.to_dict(orient="records"),
        "age_strata": age_strata.to_dict(orient="records"),
    }

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions_table.to_csv(paths.predictions_path, index=False)
    metrics_table.to_csv(paths.metrics_table_path, index=False)
    audit.to_csv(paths.audit_table_path, index=False)
    bandwidth_strata.to_csv(paths.bandwidth_strata_table_path, index=False)
    spectral_table.to_csv(paths.spectral_table_path, index=False)
    age_strata.to_csv(paths.age_strata_table_path, index=False)

    write_future_top1_figure(metrics_table, paths.future_top1_fig_stem)
    write_window_age_figure(age_strata, paths.window_age_fig_stem)
    write_bandwidth_strata_figure(bandwidth_strata, paths.bandwidth_strata_fig_stem)
    write_spectral_figure(spectral_table, paths.spectral_fig_stem)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote audit table: {paths.audit_table_path}")
    print(f"Wrote bandwidth strata table: {paths.bandwidth_strata_table_path}")
    print(f"Wrote spectral efficiency table: {paths.spectral_table_path}")
    print(f"Wrote age strata table: {paths.age_strata_table_path}")
    print(
        "Wrote figure stems: "
        f"{paths.future_top1_fig_stem}, {paths.window_age_fig_stem}, "
        f"{paths.bandwidth_strata_fig_stem}, {paths.spectral_fig_stem}"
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

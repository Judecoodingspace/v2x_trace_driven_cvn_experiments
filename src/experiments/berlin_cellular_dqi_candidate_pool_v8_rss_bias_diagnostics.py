"""Diagnose RSS bias on the v7 window-current K=10 candidate benchmark."""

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

from src.experiments.berlin_cellular_dqi_downlink import RANDOM_SEED, TARGET_COLUMN, fit_predict_model, safe_correlation, to_jsonable
from src.experiments.berlin_cellular_dqi_candidate_pool_v5_evidence import (
    DEFAULT_INPUT,
    GROUP_COLUMN,
    QOS_RANKING_COLUMN,
    QOS_TARGET_COLUMN,
    TRACKS,
    load_candidate_pool,
    model_frame,
    prepare_track_frames,
)
from src.experiments.berlin_cellular_dqi_candidate_pool_v7_baseline_ci import (
    aggregate_group_metrics,
    evaluate_score,
    metric_values,
    precompute_group_metric_frames,
)


RUN_ID = "berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics"
TABLE_DIR = Path("reports/tables/2026-06-10_v8_rss_diagnostics")
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "bw_only": ("bandwidth_mhz",),
    "snr_only": ("snr_db",),
    "rss_only": ("rss_dbm",),
    "bw_snr": ("bandwidth_mhz", "snr_db"),
    "bw_rss": ("bandwidth_mhz", "rss_dbm"),
    "snr_rss": ("snr_db", "rss_dbm"),
    "bw_snr_rss": ("bandwidth_mhz", "snr_db", "rss_dbm"),
    "bw_snr_cci": ("bandwidth_mhz", "snr_db", "cci"),
    "bw_snr_rss_cci": ("bandwidth_mhz", "snr_db", "rss_dbm", "cci"),
}
PREDICTION_COLUMNS = tuple(f"ridge_{name}" for name in FEATURE_SETS)
PAIRED_COMPARISONS = (
    ("ridge_bw_rss", "ridge_bw_only"),
    ("ridge_snr_rss", "ridge_snr_only"),
    ("ridge_bw_snr_rss", "ridge_bw_snr"),
    ("ridge_bw_snr_rss_cci", "ridge_bw_snr_cci"),
)
DELTA_METRICS = ("ranking_accuracy", "top1_gain_vs_random", "mean_regret", "ndcg5")
AGE_BINS = (-0.001, 0.0, 60.0, 300.0, 600.0, 900.0)
AGE_LABELS = ("0", "0-60", "60-300", "300-600", "600-900")


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    paired_delta_ci_table_path: Path
    strata_metrics_table_path: Path
    strata_delta_ci_table_path: Path
    selected_age_table_path: Path
    bias_summary_table_path: Path
    paper_table_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--top-cells", type=int, default=12)
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    run_id = args.run_id
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{run_id}_predictions.csv",
        metrics_table_path=TABLE_DIR / f"{run_id}_metrics.csv",
        paired_delta_ci_table_path=TABLE_DIR / f"{run_id}_paired_delta_ci.csv",
        strata_metrics_table_path=TABLE_DIR / f"{run_id}_strata_metrics.csv",
        strata_delta_ci_table_path=TABLE_DIR / f"{run_id}_strata_delta_ci.csv",
        selected_age_table_path=TABLE_DIR / f"{run_id}_selected_age_strata.csv",
        bias_summary_table_path=TABLE_DIR / f"{run_id}_rss_bias_summary.csv",
        paper_table_path=TABLE_DIR / f"{run_id}_paper_table.csv",
    )


def prediction_metadata(run: str, feature_subset: str, features: tuple[str, ...]) -> dict[str, Any]:
    return {
        "run": run,
        "kind": "feature_subset",
        "model_name": "ridge",
        "feature_subset": feature_subset,
        "features": ",".join(features),
        "score_semantics": "supervised_qos_score",
    }


def add_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    train_model = model_frame(train, QOS_TARGET_COLUMN)
    test_model = model_frame(test, QOS_TARGET_COLUMN)
    predictions = test.copy()
    details: dict[str, Any] = {}
    metadata_rows: list[dict[str, Any]] = []
    for subset_name, features in FEATURE_SETS.items():
        run = f"ridge_{subset_name}"
        y_pred, model_info = fit_predict_model(
            train_model,
            test_model,
            model_name="ridge",
            features=features,
            seed=seed,
            max_mlp_iter=1,
        )
        predictions[run] = y_pred
        details[run] = model_info
        metadata_rows.append(prediction_metadata(run, subset_name, features))
    return predictions, details, metadata_rows


def evaluate_predictions(
    predictions: pd.DataFrame,
    metadata_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    group_metrics_by_run = precompute_group_metric_frames(
        predictions,
        PREDICTION_COLUMNS,
        QOS_TARGET_COLUMN,
        QOS_RANKING_COLUMN,
    )
    rows: list[dict[str, Any]] = []
    for meta in metadata_rows:
        run = str(meta["run"])
        metrics = evaluate_score(predictions, run, QOS_TARGET_COLUMN, QOS_RANKING_COLUMN, group_metrics_by_run[run])
        rows.append(
            {
                "evaluation_track": "window_current",
                "pool_mode": "same_device_window",
                "label_type": "qos",
                "ranking_value_unit": "Mbps",
                **meta,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def paired_delta_confidence_intervals(
    predictions: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
    stratum_name: str = "all",
    stratum_value: str = "all",
) -> pd.DataFrame:
    seed_offset = sum(ord(char) for char in f"{stratum_name}|{stratum_value}") % 1000
    rng = np.random.default_rng(seed + 8041 + seed_offset)
    per_group = {
        column: group_metrics.set_index(GROUP_COLUMN)
        for column, group_metrics in precompute_group_metric_frames(
            predictions,
            PREDICTION_COLUMNS,
            QOS_TARGET_COLUMN,
            QOS_RANKING_COLUMN,
        ).items()
    }
    rows: list[dict[str, Any]] = []
    for left, right in PAIRED_COMPARISONS:
        if left not in per_group or right not in per_group or per_group[left].empty or per_group[right].empty:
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
                    "evaluation_track": "window_current",
                    "pool_mode": "same_device_window",
                    "stratifier": stratum_name,
                    "stratum": stratum_value,
                    "left_run": left,
                    "right_run": right,
                    "metric": metric,
                    "point_delta_left_minus_right": float(np.nanmean(delta)),
                    "ci_low": float(np.nanpercentile(samples, 2.5)),
                    "ci_high": float(np.nanpercentile(samples, 97.5)),
                    "bootstrap_samples": n_bootstrap,
                    "ranking_groups": int(len(delta)),
                    "direction": "negative_better" if metric == "mean_regret" else "positive_better",
                }
            )
    return pd.DataFrame(rows)


def group_context(predictions: pd.DataFrame, top_cells: int) -> pd.DataFrame:
    rows = (
        predictions.groupby(GROUP_COLUMN, sort=False)
        .agg(
            anchor_device=("anchor_device", "first"),
            anchor_channel_id=("anchor_channel_id", "first"),
            bandwidth_unique=("bandwidth_mhz", "nunique"),
        )
        .reset_index()
    )
    rows["bandwidth_stratum"] = np.where(rows["bandwidth_unique"] == 1, "same_bandwidth", "different_bandwidth")
    top = rows["anchor_channel_id"].astype(str).value_counts().head(top_cells).index
    rows["anchor_channel_group"] = np.where(rows["anchor_channel_id"].astype(str).isin(top), rows["anchor_channel_id"].astype(str), "other")
    return rows


def add_base_selected_age_context(context: pd.DataFrame, predictions: pd.DataFrame, base_run: str = "ridge_bw_snr") -> pd.DataFrame:
    valid = predictions.dropna(subset=[base_run, QOS_RANKING_COLUMN]).copy()
    sizes = valid.groupby(GROUP_COLUMN, sort=False).size()
    eligible = sizes[sizes >= 2].index
    valid = valid[valid[GROUP_COLUMN].isin(eligible)].copy()
    selected_idx = valid.groupby(GROUP_COLUMN, sort=False)[base_run].idxmax()
    selected = valid.loc[selected_idx, [GROUP_COLUMN, "candidate_age_sec"]].copy()
    selected["base_selected_age_bin"] = pd.cut(
        selected["candidate_age_sec"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=True,
        include_lowest=True,
    ).astype(str)
    return context.merge(selected[[GROUP_COLUMN, "base_selected_age_bin"]], on=GROUP_COLUMN, how="left")


def strata_definitions(context: pd.DataFrame) -> list[tuple[str, str, pd.Index]]:
    result: list[tuple[str, str, pd.Index]] = []
    for column in ("bandwidth_stratum", "anchor_device", "anchor_channel_group", "base_selected_age_bin"):
        values = sorted(context[column].dropna().astype(str).unique().tolist())
        for value in values:
            group_ids = pd.Index(context.loc[context[column].astype(str) == value, GROUP_COLUMN])
            if len(group_ids) >= 2:
                result.append((column, value, group_ids))
    return result


def strata_metrics_and_delta(
    predictions: pd.DataFrame,
    metadata_rows: list[dict[str, Any]],
    context: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[pd.DataFrame] = []
    delta_rows: list[pd.DataFrame] = []
    for stratifier, stratum, group_ids in strata_definitions(context):
        frame = predictions[predictions[GROUP_COLUMN].isin(group_ids)].copy()
        if frame.empty:
            continue
        metrics = evaluate_predictions(frame, metadata_rows)
        metrics.insert(0, "stratum", stratum)
        metrics.insert(0, "stratifier", stratifier)
        metrics.insert(2, "groups_in_stratum", int(frame[GROUP_COLUMN].nunique()))
        metric_rows.append(metrics)
        delta_rows.append(
            paired_delta_confidence_intervals(
                frame,
                n_bootstrap=n_bootstrap,
                seed=seed,
                stratum_name=stratifier,
                stratum_value=stratum,
            )
        )
    metrics_table = pd.concat(metric_rows, ignore_index=True) if metric_rows else pd.DataFrame()
    delta_table = pd.concat(delta_rows, ignore_index=True) if delta_rows else pd.DataFrame()
    return metrics_table, delta_table


def selected_age_strata(predictions: pd.DataFrame, metadata_rows: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for meta in metadata_rows:
        run = str(meta["run"])
        valid = predictions.dropna(subset=[run, QOS_RANKING_COLUMN]).copy()
        sizes = valid.groupby(GROUP_COLUMN, sort=False).size()
        eligible = sizes[sizes >= 2].index
        valid = valid[valid[GROUP_COLUMN].isin(eligible)].copy()
        selected_idx = valid.groupby(GROUP_COLUMN, sort=False)[run].idxmax()
        selected = valid.loc[selected_idx, [GROUP_COLUMN, "candidate_age_sec", QOS_RANKING_COLUMN]].copy()
        selected = selected.rename(columns={QOS_RANKING_COLUMN: "selected_value"}).set_index(GROUP_COLUMN)
        grouped = valid.groupby(GROUP_COLUMN, sort=False)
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
        for age_bin, frame in selected.groupby("selected_age_bin_sec", observed=False):
            if frame.empty:
                continue
            rows.append(
                {
                    "evaluation_track": "window_current",
                    "pool_mode": "same_device_window",
                    "selected_age_bin_sec": str(age_bin),
                    "selected_groups": int(len(frame)),
                    **meta,
                    "top1_selected_value": float(frame["selected_value"].mean()),
                    "top1_random_value": float(frame["random_value"].mean()),
                    "top1_oracle_value": float(frame["oracle_value"].mean()),
                    "top1_gain_vs_random": float(frame["selected_value"].mean() - frame["random_value"].mean()),
                    "mean_regret": float(frame["regret"].mean()),
                    "median_candidate_age_sec": float(frame["candidate_age_sec"].median()),
                }
            )
    return pd.DataFrame(rows)


def bias_summary(delta_table: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    top1 = delta_table[delta_table["metric"] == "top1_gain_vs_random"].copy()
    for _, row in top1.iterrows():
        ci_low = float(row["ci_low"])
        ci_high = float(row["ci_high"])
        if ci_low > 0.0:
            direction = "positive"
        elif ci_high < 0.0:
            direction = "negative"
        else:
            direction = "unstable"
        rows.append(
            {
                "stratifier": row["stratifier"],
                "stratum": row["stratum"],
                "left_run": row["left_run"],
                "right_run": row["right_run"],
                "top1_delta_mbps": float(row["point_delta_left_minus_right"]),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "rss_effect": direction,
                "ranking_groups": int(row["ranking_groups"]),
            }
        )
    return pd.DataFrame(rows)


def paper_table(metrics: pd.DataFrame, delta_ci: pd.DataFrame) -> pd.DataFrame:
    top1_delta = delta_ci[
        (delta_ci["stratifier"] == "all")
        & (delta_ci["stratum"] == "all")
        & (delta_ci["metric"] == "top1_gain_vs_random")
    ].copy()
    delta_by_left = {row["left_run"]: row for _, row in top1_delta.iterrows()}
    rows: list[dict[str, Any]] = []
    for run in PREDICTION_COLUMNS:
        row = metrics[metrics["run"] == run].iloc[0]
        delta_row = delta_by_left.get(run)
        rows.append(
            {
                "run": run,
                "features": row["features"],
                "mse": float(row["mse"]),
                "pearson": float(row["pearson"]),
                "spearman": float(row["spearman"]),
                "ranking_accuracy": float(row["ranking_accuracy"]),
                "top1_gain_vs_random_mbps": float(row["top1_gain_vs_random"]),
                "mean_regret_mbps": float(row["mean_regret"]),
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
        paths.paired_delta_ci_table_path,
        paths.strata_metrics_table_path,
        paths.strata_delta_ci_table_path,
        paths.selected_age_table_path,
        paths.bias_summary_table_path,
        paths.paper_table_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    df = load_candidate_pool(paths.input_path)
    spec = next(item for item in TRACKS if item.name == "window_current")
    train, test = prepare_track_frames(df, spec)
    predictions, model_details, metadata_rows = add_predictions(train, test, args.seed)
    metrics = evaluate_predictions(predictions, metadata_rows)
    delta_ci = paired_delta_confidence_intervals(
        predictions,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
        stratum_name="all",
        stratum_value="all",
    )
    context = add_base_selected_age_context(group_context(predictions, args.top_cells), predictions)
    strata_metrics, strata_delta = strata_metrics_and_delta(
        predictions,
        metadata_rows,
        context,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
    )
    selected_age = selected_age_strata(predictions, metadata_rows)
    all_delta = pd.concat([delta_ci, strata_delta], ignore_index=True)
    summary = bias_summary(all_delta)
    compact = paper_table(metrics, all_delta)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "evaluation_track": spec.name,
        "pool_mode": spec.pool_mode,
        "label_semantics": spec.label_semantics,
        "feature_sets": {key: list(value) for key, value in FEATURE_SETS.items()},
        "paired_comparisons": [{"left_run": left, "right_run": right} for left, right in PAIRED_COMPARISONS],
        "stratifiers": ["bandwidth_stratum", "anchor_device", "anchor_channel_group", "base_selected_age_bin"],
        "top_cells": args.top_cells,
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resample_unit": "candidate_group_id",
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
        "metrics": metrics.to_dict(orient="records"),
        "paired_delta_ci": all_delta.to_dict(orient="records"),
        "strata_metrics": strata_metrics.to_dict(orient="records"),
        "selected_age_strata": selected_age.to_dict(orient="records"),
        "rss_bias_summary": summary.to_dict(orient="records"),
        "paper_table": compact.to_dict(orient="records"),
    }

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions.to_csv(paths.predictions_path, index=False)
    metrics.to_csv(paths.metrics_table_path, index=False)
    all_delta.to_csv(paths.paired_delta_ci_table_path, index=False)
    strata_metrics.to_csv(paths.strata_metrics_table_path, index=False)
    strata_delta.to_csv(paths.strata_delta_ci_table_path, index=False)
    selected_age.to_csv(paths.selected_age_table_path, index=False)
    summary.to_csv(paths.bias_summary_table_path, index=False)
    compact.to_csv(paths.paper_table_path, index=False)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote paired delta CI table: {paths.paired_delta_ci_table_path}")
    print(f"Wrote strata metrics table: {paths.strata_metrics_table_path}")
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

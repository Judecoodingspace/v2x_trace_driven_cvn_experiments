"""Run Berlin V2X cellular DQI v2 with rule baselines and bootstrap CIs."""

from __future__ import annotations

import argparse
import json
import math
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
from scipy import stats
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
from src.paper_figure_style import FIG_DOUBLE, FIG_SINGLE, PALETTE, apply_paper_style, save_paper_figure


RUN_ID = "berlin_cellular_dqi_downlink_v2_baseline_ci"
RULE_COLUMNS = ("bandwidth_only", "max_snr", "max_rsrp", "snr_bandwidth_rule")
FULL_MODEL_COLUMNS = ("weighted_full", "ridge_full", "mlp_full")
ABLATION_COLUMNS = (
    "ridge_remove_snr_db",
    "ridge_remove_rss_dbm",
    "ridge_remove_bandwidth_mhz",
    "ridge_remove_cci",
)
BOOTSTRAP_METRICS = (
    "mae",
    "spearman",
    "ranking_accuracy",
    "top1_gain_vs_random_mbps",
    "mean_regret_mbps",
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
    top1_gain_fig_stem: Path
    regret_fig_stem: Path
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
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    run_id = args.run_id
    figure_dir = Path("reports/figures/cellular")
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{run_id}_predictions.csv",
        metrics_table_path=Path("reports/tables") / f"{run_id}_metrics.csv",
        bootstrap_ci_table_path=Path("reports/tables") / f"{run_id}_bootstrap_ci.csv",
        group_size_table_path=Path("reports/tables") / f"{run_id}_group_sizes.csv",
        top1_gain_fig_stem=figure_dir / f"{run_id}_top1_gain",
        regret_fig_stem=figure_dir / f"{run_id}_regret",
        bootstrap_ci_fig_stem=figure_dir / f"{run_id}_bootstrap_ci",
        group_size_fig_stem=figure_dir / f"{run_id}_group_sizes",
    )


def minmax_from_train(train_values: pd.Series, test_values: pd.Series) -> np.ndarray:
    train_array = train_values.to_numpy(dtype=float)
    test_array = test_values.to_numpy(dtype=float)
    lower = float(np.nanmin(train_array))
    upper = float(np.nanmax(train_array))
    if not np.isfinite(lower) or not np.isfinite(upper) or math.isclose(lower, upper):
        return np.full_like(test_array, 0.5, dtype=float)
    return np.clip((test_array - lower) / (upper - lower), 0.0, 1.0)


def capacity_proxy(frame: pd.DataFrame) -> pd.Series:
    snr_linear = np.power(10.0, frame["snr_db"].to_numpy(dtype=float) / 10.0)
    proxy = frame["bandwidth_mhz"].to_numpy(dtype=float) * np.log2(1.0 + snr_linear)
    return pd.Series(proxy, index=frame.index)


def add_rule_baselines(train: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, dict[str, Any]]:
    train_capacity = capacity_proxy(train)
    test_capacity = capacity_proxy(predictions)

    predictions["bandwidth_only"] = minmax_from_train(train["bandwidth_mhz"], predictions["bandwidth_mhz"])
    predictions["max_snr"] = minmax_from_train(train["snr_db"], predictions["snr_db"])
    predictions["max_rsrp"] = minmax_from_train(train["rss_dbm"], predictions["rss_dbm"])
    predictions["snr_bandwidth_rule"] = minmax_from_train(train_capacity, test_capacity)

    return {
        "bandwidth_only": {
            "type": "rule_baseline",
            "score": "Min-max normalized PCell_Downlink_bandwidth_MHz.",
            "source_features": ["bandwidth_mhz"],
        },
        "max_snr": {
            "type": "rule_baseline",
            "score": "Min-max normalized max(PCell_SNR_1, PCell_SNR_2).",
            "source_features": ["snr_db"],
        },
        "max_rsrp": {
            "type": "rule_baseline",
            "score": "Min-max normalized PCell_RSRP_max.",
            "source_features": ["rss_dbm"],
        },
        "snr_bandwidth_rule": {
            "type": "rule_baseline",
            "score": "Min-max normalized bandwidth_mhz * log2(1 + snr_linear).",
            "source_features": ["snr_db", "bandwidth_mhz"],
        },
    }


def deterministic_ranking_metrics(frame: pd.DataFrame, prediction_column: str) -> dict[str, Any]:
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
        true_values = group[RANKING_TARGET_COLUMN].to_numpy(dtype=float)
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
        "top1_predicted_throughput_mbps": selected_mean,
        "top1_random_throughput_mbps": random_mean,
        "top1_oracle_throughput_mbps": oracle_mean,
        "top1_gain_vs_random_mbps": selected_mean - random_mean,
        "top1_gap_to_oracle_mbps": oracle_mean - selected_mean,
        "mean_regret_mbps": float(np.mean(regrets)) if regrets else float("nan"),
        "median_regret_mbps": float(np.median(regrets)) if regrets else float("nan"),
        "p90_regret_mbps": float(np.quantile(regrets, 0.9)) if regrets else float("nan"),
    }


def evaluate_predictions_v2(test_frame: pd.DataFrame, prediction_column: str) -> dict[str, Any]:
    frame = test_frame.dropna(subset=[TARGET_COLUMN, RANKING_TARGET_COLUMN, prediction_column]).copy()
    if frame.empty:
        return {
            "mse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            "ranking_groups": 0,
            "ranking_accuracy": float("nan"),
        }
    y_true = frame[TARGET_COLUMN].to_numpy(dtype=float)
    y_pred = frame[prediction_column].to_numpy(dtype=float)
    metrics = {
        "mse": float(np.mean(np.square(y_true - y_pred))),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "pearson": safe_correlation(y_true, y_pred, "pearson"),
        "spearman": safe_correlation(y_true, y_pred, "spearman"),
    }
    metrics.update(deterministic_ranking_metrics(frame, prediction_column))
    return metrics


def group_size_distribution(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    sizes = frame.groupby("timestamp", sort=False).size()
    bins = [
        ("1", sizes == 1),
        ("2", sizes == 2),
        ("3", sizes == 3),
        ("4", sizes == 4),
        (">=5", sizes >= 5),
    ]
    rows = []
    total = int(len(sizes))
    for label, mask in bins:
        count = int(mask.sum())
        rows.append(
            {
                "split": split_name,
                "group_size": label,
                "timestamp_groups": count,
                "share": count / total if total else float("nan"),
                "total_timestamp_groups": total,
                "ranking_eligible": label != "1",
            }
        )
    rows.append(
        {
            "split": split_name,
            "group_size": "all",
            "timestamp_groups": total,
            "share": 1.0 if total else float("nan"),
            "total_timestamp_groups": total,
            "ranking_eligible": False,
        }
    )
    return pd.DataFrame(rows)


def precompute_group_arrays(predictions: pd.DataFrame, prediction_columns: list[str]) -> dict[str, dict[str, np.ndarray]]:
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
        true_values = group[RANKING_TARGET_COLUMN].to_numpy(dtype=float)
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
    prediction_columns: list[str],
    point_metrics: dict[str, dict[str, Any]],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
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
            y_true = frame[TARGET_COLUMN].to_numpy(dtype=float)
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


def display_name(column: str) -> str:
    names = {
        "weighted_full": "Weighted",
        "ridge_full": "Ridge",
        "mlp_full": "MLP",
        "ridge_remove_snr_db": "Ridge no SNR",
        "ridge_remove_rss_dbm": "Ridge no RSS",
        "ridge_remove_bandwidth_mhz": "Ridge no bandwidth",
        "ridge_remove_cci": "Ridge no CCI",
        "bandwidth_only": "Bandwidth only",
        "max_snr": "Max SNR",
        "max_rsrp": "Max RSRP",
        "snr_bandwidth_rule": "SNR+BW rule",
    }
    return names.get(column, column)


def write_top1_gain_figure(metrics_table: pd.DataFrame, output_stem: Path) -> None:
    rows = metrics_table[metrics_table["kind"].isin(["model", "rule"])].copy()
    rows["label"] = rows["run"].map(display_name)
    rows = rows.sort_values("top1_gain_vs_random_mbps", ascending=False)
    colors = [PALETTE["blue"] if kind == "model" else PALETTE["gray"] for kind in rows["kind"]]

    fig, axis = plt.subplots(figsize=FIG_DOUBLE)
    axis.bar(rows["label"], rows["top1_gain_vs_random_mbps"], color=colors)
    axis.set_ylabel("Top-1 gain vs random (Mbps)")
    axis.set_xlabel("Method")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_regret_figure(metrics_table: pd.DataFrame, output_stem: Path) -> None:
    rows = metrics_table[metrics_table["kind"].isin(["model", "rule"])].copy()
    rows["label"] = rows["run"].map(display_name)
    rows = rows.sort_values("mean_regret_mbps")
    colors = [PALETTE["blue"] if kind == "model" else PALETTE["gray"] for kind in rows["kind"]]

    fig, axis = plt.subplots(figsize=FIG_DOUBLE)
    axis.bar(rows["label"], rows["mean_regret_mbps"], color=colors)
    axis.set_ylabel("Mean regret (Mbps)")
    axis.set_xlabel("Method")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_bootstrap_ci_figure(bootstrap_ci: pd.DataFrame, output_stem: Path) -> None:
    rows = bootstrap_ci[bootstrap_ci["metric"] == "top1_gain_vs_random_mbps"].copy()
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
    axis.set_ylabel("Top-1 gain vs random (Mbps)")
    axis.set_xlabel("Method")
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_group_size_figure(group_sizes: pd.DataFrame, output_stem: Path) -> None:
    rows = group_sizes[(group_sizes["split"] == "test") & (group_sizes["group_size"] != "all")].copy()
    fig, axis = plt.subplots(figsize=FIG_SINGLE)
    axis.bar(rows["group_size"], rows["timestamp_groups"], color=PALETTE["blue"])
    axis.set_xlabel("Timestamp group size")
    axis.set_ylabel("Groups")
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
        paths.bootstrap_ci_table_path,
        paths.group_size_table_path,
        paths.top1_gain_fig_stem,
        paths.regret_fig_stem,
        paths.bootstrap_ci_fig_stem,
        paths.group_size_fig_stem,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    df = load_samples(paths.input_path)
    train, test, split_info = split_samples(
        df,
        holdout_device=args.holdout_device,
        min_holdout_rows=args.min_holdout_rows,
        min_ranking_groups=args.min_ranking_groups,
    )
    if train.empty or test.empty:
        raise ValueError("Train/test split produced an empty partition.")

    prediction_base_columns = list(dict.fromkeys(list(METADATA_COLUMNS) + [TARGET_COLUMN] + list(FULL_FEATURES) + list(ANALYSIS_COLUMNS)))
    predictions = test.loc[:, prediction_base_columns].copy()
    metrics_rows: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {
        "models": {},
        "ablations": {},
        "rules": {},
        "bootstrap_ci": {},
        "group_sizes": {},
    }

    for model_name in ("weighted", "ridge", "mlp"):
        label = f"{model_name}_full"
        y_pred, model_info = fit_predict_model(
            train,
            test,
            model_name=model_name,
            features=FULL_FEATURES,
            seed=args.seed,
            max_mlp_iter=args.max_mlp_iter,
        )
        predictions[label] = y_pred
        model_metrics = evaluate_predictions_v2(predictions, label)
        metrics["models"][label] = {**model_info, **model_metrics}
        metrics_rows.append({"run": label, "kind": "model", **model_metrics})

    for removed_feature in FULL_FEATURES:
        features = tuple(feature for feature in FULL_FEATURES if feature != removed_feature)
        label = f"ridge_remove_{removed_feature}"
        y_pred, model_info = fit_predict_model(
            train,
            test,
            model_name="ridge",
            features=features,
            seed=args.seed,
            max_mlp_iter=args.max_mlp_iter,
        )
        predictions[label] = y_pred
        ablation_metrics = evaluate_predictions_v2(predictions, label)
        metrics["ablations"][label] = {
            **model_info,
            "removed_feature": removed_feature,
            **ablation_metrics,
        }
        metrics_rows.append({"run": label, "kind": "ablation", "removed_feature": removed_feature, **ablation_metrics})

    rule_info = add_rule_baselines(train, predictions)
    for label in RULE_COLUMNS:
        rule_metrics = evaluate_predictions_v2(predictions, label)
        metrics["rules"][label] = {**rule_info[label], **rule_metrics}
        metrics_rows.append({"run": label, "kind": "rule", "rule_feature": ",".join(rule_info[label]["source_features"]), **rule_metrics})

    metrics_table = pd.DataFrame(metrics_rows)
    prediction_columns = list(FULL_MODEL_COLUMNS + ABLATION_COLUMNS + RULE_COLUMNS)
    point_metrics = {row["run"]: row for row in metrics_rows}
    bootstrap_ci = bootstrap_confidence_intervals(
        predictions=predictions,
        prediction_columns=prediction_columns,
        point_metrics=point_metrics,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
    )
    group_sizes = pd.concat(
        [
            group_size_distribution(train, "train"),
            group_size_distribution(test, "test"),
        ],
        ignore_index=True,
    )
    metrics["bootstrap_ci"] = bootstrap_ci.to_dict(orient="records")
    metrics["group_sizes"] = group_sizes.to_dict(orient="records")

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "target": TARGET_COLUMN,
        "target_kind": "throughput",
        "target_value_normalization": "datarate / target_datarate, clipped to [0, 1]",
        "full_features": list(FULL_FEATURES),
        "split": split_info,
        "ranking_policy": {
            "ranking_unit": "timestamp_group",
            "eligible_group_rule": "group size >= 2",
            "random_baseline": "expected random top-1 throughput, equal to mean throughput in each group",
        },
        "rule_baselines": rule_info,
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resample_unit": "timestamp_group",
            "confidence_interval": "percentile 95%",
            "metrics": list(BOOTSTRAP_METRICS),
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
    metrics["config"] = config

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics), indent=2), encoding="utf-8")
    predictions.to_csv(paths.predictions_path, index=False)
    metrics_table.to_csv(paths.metrics_table_path, index=False)
    bootstrap_ci.to_csv(paths.bootstrap_ci_table_path, index=False)
    group_sizes.to_csv(paths.group_size_table_path, index=False)

    write_top1_gain_figure(metrics_table, paths.top1_gain_fig_stem)
    write_regret_figure(metrics_table, paths.regret_fig_stem)
    write_bootstrap_ci_figure(bootstrap_ci, paths.bootstrap_ci_fig_stem)
    write_group_size_figure(group_sizes, paths.group_size_fig_stem)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote bootstrap CI table: {paths.bootstrap_ci_table_path}")
    print(f"Wrote group-size table: {paths.group_size_table_path}")
    print(
        "Wrote figure stems: "
        f"{paths.top1_gain_fig_stem}, {paths.regret_fig_stem}, "
        f"{paths.bootstrap_ci_fig_stem}, {paths.group_size_fig_stem}"
    )
    return metrics


def main() -> int:
    args = parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

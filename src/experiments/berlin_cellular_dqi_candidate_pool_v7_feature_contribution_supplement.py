"""Run v7 window-current feature-contribution supplement experiments."""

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
    training_frame_for_model,
)
from src.experiments.berlin_cellular_dqi_candidate_pool_v7_baseline_ci import (
    aggregate_group_metrics,
    precompute_group_metric_frames,
)


RUN_ID = "berlin_cellular_dqi_candidate_pool_v7_feature_contribution_supplement"
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "bw_only": ("bandwidth_mhz",),
    "snr_only": ("snr_db",),
    "rss_only": ("rss_dbm",),
    "cci_only": ("cci",),
    "bw_snr": ("bandwidth_mhz", "snr_db"),
    "bw_rss": ("bandwidth_mhz", "rss_dbm"),
    "snr_rss": ("snr_db", "rss_dbm"),
    "bw_cci": ("bandwidth_mhz", "cci"),
    "snr_cci": ("snr_db", "cci"),
    "rss_cci": ("rss_dbm", "cci"),
    "bw_snr_rss": ("bandwidth_mhz", "snr_db", "rss_dbm"),
    "bw_snr_cci": ("bandwidth_mhz", "snr_db", "cci"),
    "bw_rss_cci": ("bandwidth_mhz", "rss_dbm", "cci"),
    "snr_rss_cci": ("snr_db", "rss_dbm", "cci"),
    "bw_snr_rss_cci": ("bandwidth_mhz", "snr_db", "rss_dbm", "cci"),
}
MODEL_NAMES = ("ridge", "mlp")
PAPER_ROWS = (
    ("BW only", "ridge_bw_only"),
    ("SNR only", "ridge_snr_only"),
    ("RSS only", "ridge_rss_only"),
    ("CCI only", "ridge_cci_only"),
    ("BW + SNR", "ridge_bw_snr"),
    ("BW + RSS", "ridge_bw_rss"),
    ("SNR + RSS", "ridge_snr_rss"),
    ("BW + SNR + RSS (additive)", "ridge_bw_snr_rss"),
    ("BW + SNR + RSS + CCI (additive)", "ridge_bw_snr_rss_cci"),
    ("BW + SNR + RSS (MLP)", "mlp_bw_snr_rss"),
    ("BW + SNR + RSS + CCI (MLP additive)", "mlp_bw_snr_rss_cci"),
    ("BW + SNR + RSS (MLP) x CCI (gated)", "mlp_bw_snr_rss_x_cci"),
)


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    paper_table_path: Path
    paper_tex_path: Path
    figure_stem: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--max-mlp-iter", type=int, default=25)
    parser.add_argument("--max-mlp-train-rows", type=int, default=50000)
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    table_dir = Path("reports/tables/2026-05-31_v7_candidate_pool_baseline_ci")
    figure_dir = Path("reports/figures/cellular/2026-05-31_v7_candidate_pool_baseline_ci")
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{args.run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{args.run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{args.run_id}_predictions.csv",
        metrics_table_path=table_dir / f"{args.run_id}_metrics.csv",
        paper_table_path=table_dir / f"{args.run_id}_paper_table.csv",
        paper_tex_path=table_dir / f"{args.run_id}_paper_table.tex",
        figure_stem=figure_dir / f"{args.run_id}_top1_gain",
    )


def evaluate_predictions(
    predictions: pd.DataFrame,
    prediction_columns: tuple[str, ...],
) -> pd.DataFrame:
    group_metrics_by_run = precompute_group_metric_frames(
        predictions,
        prediction_columns,
        QOS_TARGET_COLUMN,
        QOS_RANKING_COLUMN,
    )
    rows: list[dict[str, Any]] = []
    for column in prediction_columns:
        valid = predictions.dropna(subset=[QOS_TARGET_COLUMN, QOS_RANKING_COLUMN, column])
        y_true = valid[QOS_TARGET_COLUMN].to_numpy(dtype=float)
        y_pred = valid[column].to_numpy(dtype=float)
        point = {
            "rows": int(len(valid)),
            "mse": float(np.mean(np.square(y_true - y_pred))) if len(valid) else float("nan"),
            "mae": float(np.mean(np.abs(y_true - y_pred))) if len(valid) else float("nan"),
            "pearson": safe_correlation(y_true, y_pred, "pearson") if len(valid) else float("nan"),
            "spearman": safe_correlation(y_true, y_pred, "spearman") if len(valid) else float("nan"),
        }
        point.update(aggregate_group_metrics(group_metrics_by_run[column]))
        rows.append({"run": column, **point})
    return pd.DataFrame(rows)


def feature_label(feature_set: str) -> str:
    labels = {
        "bw": "BW",
        "snr": "SNR",
        "rss": "RSS",
        "cci": "CCI",
    }
    parts = [item for item in feature_set.split("_") if item != "only"]
    return " + ".join(labels[item] for item in parts)


def build_paper_table(metrics: pd.DataFrame) -> pd.DataFrame:
    full_row = metrics[metrics["run"] == "ridge_bw_snr_rss_cci"].iloc[0]
    rows: list[dict[str, Any]] = []
    for label, run in PAPER_ROWS:
        if run not in set(metrics["run"]):
            continue
        row = metrics[metrics["run"] == run].iloc[0]
        rows.append(
            {
                "Feature combination": label,
                "Run": run,
                "MSE": float(row["mse"]),
                "Pearson r": float(row["pearson"]),
                "Ranking accuracy": float(row["ranking_accuracy"]),
                "Top-1 gain vs random (Mbps)": float(row["top1_gain_vs_random"]),
                "Mean regret (Mbps)": float(row["mean_regret"]),
                "Delta MSE vs full": float(row["mse"] - full_row["mse"]),
                "Delta top1 gain vs BW only (Mbps)": float(
                    row["top1_gain_vs_random"] - metrics[metrics["run"] == "ridge_bw_only"].iloc[0]["top1_gain_vs_random"]
                ),
            }
        )
    return pd.DataFrame(rows)


def write_latex_table(table: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Feature contribution for window-current candidate ranking.}",
        r"\label{tab:dqi_feature_contribution_window_current}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Feature combination & MSE & Pearson $r$ & Top-1 gain & $\Delta$ gain \\",
        r" & & & (Mbps) & vs. BW (Mbps) \\",
        r"\midrule",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"{row['Feature combination']} & {row['MSE']:.4f} & {row['Pearson r']:.4f} & "
            f"{row['Top-1 gain vs random (Mbps)']:.2f} & {row['Delta top1 gain vs BW only (Mbps)']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_gain_figure(table: pd.DataFrame, figure_stem: Path) -> None:
    rows = table.copy()
    rows = rows[
        rows["Run"].isin(
            [
                "ridge_bw_only",
                "ridge_snr_only",
                "ridge_rss_only",
                "ridge_bw_snr",
                "ridge_bw_snr_rss",
                "ridge_bw_snr_rss_cci",
                "mlp_bw_snr_rss",
                "mlp_bw_snr_rss_x_cci",
            ]
        )
    ]
    fig, axis = plt.subplots(figsize=(8.4, 4.2))
    y = np.arange(len(rows))
    axis.barh(y, rows["Top-1 gain vs random (Mbps)"], color="#4477AA", height=0.62)
    axis.set_yticks(y, rows["Feature combination"])
    axis.invert_yaxis()
    axis.set_xlabel("Top-1 gain vs random (Mbps)")
    axis.grid(axis="x", alpha=0.25, linewidth=0.6)
    for index, value in enumerate(rows["Top-1 gain vs random (Mbps)"]):
        axis.text(value + 0.4, index, f"{value:.1f}", va="center", fontsize=8)
    fig.tight_layout()
    figure_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{figure_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{figure_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    paths = make_paths(args)
    for path in (
        paths.config_path,
        paths.metrics_json_path,
        paths.predictions_path,
        paths.metrics_table_path,
        paths.paper_table_path,
        paths.paper_tex_path,
        paths.figure_stem,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    df = load_candidate_pool(paths.input_path)
    spec = next(item for item in TRACKS if item.name == "window_current")
    train, test = prepare_track_frames(df, spec)
    train_model = model_frame(train, QOS_TARGET_COLUMN)
    test_model = model_frame(test, QOS_TARGET_COLUMN)
    predictions = test.copy()
    model_details: dict[str, Any] = {}

    for model_name in MODEL_NAMES:
        for feature_set, features in FEATURE_SETS.items():
            label = f"{model_name}_{feature_set}"
            fit_train = training_frame_for_model(train_model, model_name, args.max_mlp_train_rows, args.seed)
            y_pred, model_info = fit_predict_model(
                fit_train,
                test_model,
                model_name=model_name,
                features=features,
                seed=args.seed,
                max_mlp_iter=args.max_mlp_iter,
            )
            predictions[label] = y_pred
            model_details[label] = {
                "model_name": model_name,
                "feature_set": feature_set,
                "features": list(features),
                "train_rows_used": int(len(fit_train)),
                "train_rows_available": int(len(train_model)),
                **model_info,
            }

    for model_name in MODEL_NAMES:
        base = f"{model_name}_bw_snr_rss"
        label = f"{base}_x_cci"
        predictions[label] = np.clip(predictions[base].to_numpy(dtype=float) * predictions["cci"].to_numpy(dtype=float), 0.0, 1.0)
        model_details[label] = {
            "model_name": model_name,
            "feature_set": "bw_snr_rss_x_cci",
            "features": ["bandwidth_mhz", "snr_db", "rss_dbm", "cci"],
            "formula": f"{base} * cci",
        }

    prediction_columns = tuple(model_details.keys())
    metrics = evaluate_predictions(predictions, prediction_columns)
    metrics["model_name"] = metrics["run"].map(lambda run: model_details[run]["model_name"])
    metrics["feature_set"] = metrics["run"].map(lambda run: model_details[run]["feature_set"])
    metrics["features"] = metrics["run"].map(lambda run: ",".join(model_details[run]["features"]))
    metrics["feature_label"] = metrics["feature_set"].map(lambda value: "gated" if value.endswith("_x_cci") else feature_label(value))
    paper_table = build_paper_table(metrics)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "evaluation_track": "window_current",
        "pool_mode": spec.pool_mode,
        "target": QOS_TARGET_COLUMN,
        "ranking_column": QOS_RANKING_COLUMN,
        "feature_sets": {key: list(value) for key, value in FEATURE_SETS.items()},
        "gated_score": "f_theta(BW,SNR,RSS) * CCI",
        "max_mlp_iter": args.max_mlp_iter,
        "max_mlp_train_rows": args.max_mlp_train_rows,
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
        "models": model_details,
        "metrics": metrics.to_dict(orient="records"),
        "paper_table": paper_table.to_dict(orient="records"),
    }
    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions.to_csv(paths.predictions_path, index=False)
    metrics.to_csv(paths.metrics_table_path, index=False)
    paper_table.to_csv(paths.paper_table_path, index=False)
    write_latex_table(paper_table, paths.paper_tex_path)
    write_gain_figure(paper_table, paths.figure_stem)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote paper table: {paths.paper_table_path}")
    print(f"Wrote paper LaTeX table: {paths.paper_tex_path}")
    print(f"Wrote figures: {paths.figure_stem}.png, {paths.figure_stem}.pdf")
    return metrics_json


def main() -> int:
    args = parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Analyze Doppler/CCI as a future-DQI stability variable on v3 labels."""

from __future__ import annotations

import argparse
import json
import os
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

from src.experiments.berlin_cellular_dqi_downlink import (
    RANDOM_SEED,
    RANKING_TARGET_COLUMN,
    TARGET_COLUMN,
    load_samples,
    safe_correlation,
    split_samples,
    to_jsonable,
)
from src.experiments.berlin_cellular_dqi_downlink_v3_future_stability import (
    DEFAULT_HORIZONS,
    FUTURE_TARGET_COLUMN,
    FUTURE_THROUGHPUT_COLUMN,
    PRIMARY_HORIZON,
    add_future_labels,
    rows_for_horizon,
)


RUN_ID = "berlin_cellular_dqi_downlink_v3_doppler_stability_analysis"
CCI_BINS = (-0.001, 0.75, 0.90, 1.001)
CCI_LABELS = ("low_coherence_high_doppler", "mid_coherence", "high_coherence_low_doppler")
SPEED_BINS = (-0.001, 5.0, 30.0, 60.0, float("inf"))
SPEED_LABELS = ("0-5", "5-30", "30-60", ">60")
DROP_THRESHOLDS_MBPS = (10.0, 20.0, 50.0)


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    stability_by_cci_path: Path
    stability_by_speed_path: Path
    quality_cci_interaction_path: Path
    correlations_path: Path
    cci_drop_fig_stem: Path
    quality_interaction_fig_stem: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet"))
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--holdout-device", default="pc4")
    parser.add_argument("--min-holdout-rows", type=int, default=1000)
    parser.add_argument("--min-ranking-groups", type=int, default=100)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    table_dir = Path("reports/tables/2026-05-31_v3_future_stability_cci")
    figure_dir = Path("reports/figures/cellular/2026-05-31_v3_future_stability_cci")
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{args.run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{args.run_id}_metrics.json",
        stability_by_cci_path=table_dir / f"{args.run_id}_stability_by_cci.csv",
        stability_by_speed_path=table_dir / f"{args.run_id}_stability_by_speed.csv",
        quality_cci_interaction_path=table_dir / f"{args.run_id}_quality_cci_interaction.csv",
        correlations_path=table_dir / f"{args.run_id}_correlations.csv",
        cci_drop_fig_stem=figure_dir / f"{args.run_id}_drop_by_cci",
        quality_interaction_fig_stem=figure_dir / f"{args.run_id}_quality_cci_interaction",
    )


def add_stability_columns(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    result = frame.copy()
    result["horizon_seconds"] = horizon
    result["target_delta_future_minus_current"] = result[FUTURE_TARGET_COLUMN] - result[TARGET_COLUMN]
    result["abs_target_delta"] = result["target_delta_future_minus_current"].abs()
    result["throughput_delta_future_minus_current_mbps"] = result[FUTURE_THROUGHPUT_COLUMN] - result[RANKING_TARGET_COLUMN]
    result["abs_throughput_delta_mbps"] = result["throughput_delta_future_minus_current_mbps"].abs()
    for threshold in DROP_THRESHOLDS_MBPS:
        result[f"drop_gt_{int(threshold)}mbps"] = result["throughput_delta_future_minus_current_mbps"] < -threshold
    result["stable_abs_change_le_10mbps"] = result["abs_throughput_delta_mbps"] <= 10.0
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
    result["current_quality_bin"] = pd.qcut(
        result[TARGET_COLUMN].rank(method="first"),
        q=3,
        labels=("low_current_dqi", "mid_current_dqi", "high_current_dqi"),
    )
    return result


def stability_summary(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (horizon, stratum), group in frame.groupby(["horizon_seconds", by], observed=False, sort=True):
        if group.empty:
            continue
        rows.append(
            {
                "horizon_seconds": int(horizon),
                "stratifier": by,
                "stratum": str(stratum),
                "rows": int(len(group)),
                "mean_speed_kmh": float(group["speed_kmh"].mean()),
                "mean_doppler_shift_hz": float(group["doppler_shift_hz"].mean()),
                "mean_cci": float(group["cci"].mean()),
                "mean_current_throughput_mbps": float(group[RANKING_TARGET_COLUMN].mean()),
                "mean_future_throughput_mbps": float(group[FUTURE_THROUGHPUT_COLUMN].mean()),
                "mean_future_minus_current_mbps": float(group["throughput_delta_future_minus_current_mbps"].mean()),
                "mean_abs_change_mbps": float(group["abs_throughput_delta_mbps"].mean()),
                "median_abs_change_mbps": float(group["abs_throughput_delta_mbps"].median()),
                "stable_abs_change_le_10mbps_rate": float(group["stable_abs_change_le_10mbps"].mean()),
                "drop_gt_10mbps_rate": float(group["drop_gt_10mbps"].mean()),
                "drop_gt_20mbps_rate": float(group["drop_gt_20mbps"].mean()),
                "drop_gt_50mbps_rate": float(group["drop_gt_50mbps"].mean()),
                "median_retention_ratio": float(group["future_current_retention_ratio"].median()),
                "current_future_pearson": safe_correlation(
                    group[RANKING_TARGET_COLUMN].to_numpy(dtype=float),
                    group[FUTURE_THROUGHPUT_COLUMN].to_numpy(dtype=float),
                    "pearson",
                ),
                "current_future_spearman": safe_correlation(
                    group[RANKING_TARGET_COLUMN].to_numpy(dtype=float),
                    group[FUTURE_THROUGHPUT_COLUMN].to_numpy(dtype=float),
                    "spearman",
                ),
            }
        )
    return pd.DataFrame(rows)


def quality_cci_interaction(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (horizon, quality_bin, cci_bin), group in frame.groupby(
        ["horizon_seconds", "current_quality_bin", "cci_bin"],
        observed=False,
        sort=True,
    ):
        if group.empty:
            continue
        rows.append(
            {
                "horizon_seconds": int(horizon),
                "current_quality_bin": str(quality_bin),
                "cci_bin": str(cci_bin),
                "rows": int(len(group)),
                "mean_current_throughput_mbps": float(group[RANKING_TARGET_COLUMN].mean()),
                "mean_future_throughput_mbps": float(group[FUTURE_THROUGHPUT_COLUMN].mean()),
                "mean_future_minus_current_mbps": float(group["throughput_delta_future_minus_current_mbps"].mean()),
                "mean_abs_change_mbps": float(group["abs_throughput_delta_mbps"].mean()),
                "drop_gt_20mbps_rate": float(group["drop_gt_20mbps"].mean()),
                "drop_gt_50mbps_rate": float(group["drop_gt_50mbps"].mean()),
                "stable_abs_change_le_10mbps_rate": float(group["stable_abs_change_le_10mbps"].mean()),
                "median_retention_ratio": float(group["future_current_retention_ratio"].median()),
            }
        )
    return pd.DataFrame(rows)


def correlation_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    x_columns = ("cci", "doppler_shift_hz", "speed_kmh")
    y_columns = (
        "abs_throughput_delta_mbps",
        "throughput_delta_future_minus_current_mbps",
        "drop_gt_20mbps",
        "drop_gt_50mbps",
        "stable_abs_change_le_10mbps",
        "future_current_retention_ratio",
    )
    for horizon, group in frame.groupby("horizon_seconds", sort=True):
        for x_col in x_columns:
            for y_col in y_columns:
                valid = group[[x_col, y_col]].dropna()
                rows.append(
                    {
                        "horizon_seconds": int(horizon),
                        "x": x_col,
                        "y": y_col,
                        "rows": int(len(valid)),
                        "pearson": safe_correlation(
                            valid[x_col].to_numpy(dtype=float),
                            valid[y_col].astype(float).to_numpy(dtype=float),
                            "pearson",
                        ),
                        "spearman": safe_correlation(
                            valid[x_col].to_numpy(dtype=float),
                            valid[y_col].astype(float).to_numpy(dtype=float),
                            "spearman",
                        ),
                    }
                )
    return pd.DataFrame(rows)


def write_cci_drop_figure(table: pd.DataFrame, output_stem: Path) -> None:
    rows = table[(table["horizon_seconds"] == PRIMARY_HORIZON) & (table["stratifier"] == "cci_bin")].copy()
    if rows.empty:
        return
    order = list(CCI_LABELS)
    rows["stratum"] = pd.Categorical(rows["stratum"], categories=order, ordered=True)
    rows = rows.sort_values("stratum")
    fig, axis = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(rows))
    axis.bar(x, rows["drop_gt_20mbps_rate"], color="#CC6677", width=0.64)
    axis.set_xticks(x, [str(item).replace("_", "\n") for item in rows["stratum"]])
    axis.set_ylabel("Drop >20 Mbps rate")
    axis.set_xlabel("CCI/Doppler stratum")
    axis.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_quality_interaction_figure(table: pd.DataFrame, output_stem: Path) -> None:
    rows = table[table["horizon_seconds"] == PRIMARY_HORIZON].copy()
    if rows.empty:
        return
    pivot = rows.pivot(index="current_quality_bin", columns="cci_bin", values="drop_gt_20mbps_rate")
    pivot = pivot.reindex(index=("low_current_dqi", "mid_current_dqi", "high_current_dqi"), columns=CCI_LABELS)
    fig, axis = plt.subplots(figsize=(6.8, 3.8))
    image = axis.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="Reds", vmin=0.0)
    axis.set_xticks(np.arange(len(pivot.columns)), [str(item).replace("_", "\n") for item in pivot.columns])
    axis.set_yticks(np.arange(len(pivot.index)), [str(item).replace("_", "\n") for item in pivot.index])
    axis.set_xlabel("CCI/Doppler stratum")
    axis.set_ylabel("Current DQI bin")
    for row_index in range(pivot.shape[0]):
        for col_index in range(pivot.shape[1]):
            value = pivot.iloc[row_index, col_index]
            if np.isfinite(value):
                axis.text(col_index, row_index, f"{value:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, label="Drop >20 Mbps rate")
    fig.tight_layout()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    paths = make_paths(args)
    for path in (
        paths.config_path,
        paths.metrics_json_path,
        paths.stability_by_cci_path,
        paths.stability_by_speed_path,
        paths.quality_cci_interaction_path,
        paths.correlations_path,
        paths.cci_drop_fig_stem,
        paths.quality_interaction_fig_stem,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    horizons = tuple(sorted({int(value) for value in args.horizons}))
    df = load_samples(paths.input_path)
    train_raw, test_raw, split_info = split_samples(
        df,
        holdout_device=args.holdout_device,
        min_holdout_rows=args.min_holdout_rows,
        min_ranking_groups=args.min_ranking_groups,
    )
    test = add_future_labels(test_raw, horizons)
    frames = [add_stability_columns(rows_for_horizon(test, horizon), horizon) for horizon in horizons]
    stability = pd.concat(frames, ignore_index=True)

    by_cci = stability_summary(stability, "cci_bin")
    by_speed = stability_summary(stability, "speed_bin_kmh")
    interaction = quality_cci_interaction(stability)
    correlations = correlation_table(stability)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "split": split_info,
        "horizons_seconds": list(horizons),
        "primary_horizon_seconds": PRIMARY_HORIZON,
        "analysis_role": "Doppler/CCI is analyzed as a stability moderator, not as a pointwise DQI fitting feature.",
        "stability_metrics": {
            "abs_change": "|future_throughput - current_throughput|",
            "drop_rate": "future_throughput < current_throughput - threshold",
            "retention_ratio": "future_throughput / current_throughput",
        },
        "cci_bins": list(CCI_LABELS),
        "speed_bins_kmh": list(SPEED_LABELS),
        "versions": {
            "python_packages": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__,
            }
        },
    }
    metrics_json = {
        "config": config,
        "stability_by_cci": by_cci.to_dict(orient="records"),
        "stability_by_speed": by_speed.to_dict(orient="records"),
        "quality_cci_interaction": interaction.to_dict(orient="records"),
        "correlations": correlations.to_dict(orient="records"),
    }
    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    by_cci.to_csv(paths.stability_by_cci_path, index=False)
    by_speed.to_csv(paths.stability_by_speed_path, index=False)
    interaction.to_csv(paths.quality_cci_interaction_path, index=False)
    correlations.to_csv(paths.correlations_path, index=False)
    write_cci_drop_figure(by_cci, paths.cci_drop_fig_stem)
    write_quality_interaction_figure(interaction, paths.quality_interaction_fig_stem)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote stability by CCI: {paths.stability_by_cci_path}")
    print(f"Wrote stability by speed: {paths.stability_by_speed_path}")
    print(f"Wrote quality/CCI interaction: {paths.quality_cci_interaction_path}")
    print(f"Wrote correlations: {paths.correlations_path}")
    print(f"Wrote figures: {paths.cci_drop_fig_stem}.png, {paths.quality_interaction_fig_stem}.png")
    return metrics_json


def main() -> int:
    args = parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

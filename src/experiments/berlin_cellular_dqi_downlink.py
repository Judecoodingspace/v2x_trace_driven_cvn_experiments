"""Run Berlin V2X cellular downlink DQI baseline experiments."""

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
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.paper_figure_style import FIG_DOUBLE, FIG_SINGLE, PALETTE, apply_paper_style, save_paper_figure


RUN_ID = "berlin_cellular_dqi_downlink_v1"
RANDOM_SEED = 42
FULL_FEATURES = ("snr_db", "rss_dbm", "bandwidth_mhz", "cci")
TARGET_COLUMN = "target_value"
RANKING_TARGET_COLUMN = "throughput_mbps"
METADATA_COLUMNS = ("timestamp", "scenario", "device", "link_id", "channel_id")
ANALYSIS_COLUMNS = ("speed_kmh", "cci", "doppler_shift_hz", "bandwidth_mhz", "throughput_mbps")
SPEED_BINS = (0.0, 5.0, 30.0, 60.0, float("inf"))
SPEED_LABELS = ("0-5", "5-30", "30-60", ">60")
FIGURE_FORMATS = ("eps", "pdf", "png")

FEATURE_METADATA: dict[str, dict[str, str]] = {
    "snr_db": {
        "paper_symbol": "gamma",
        "source_column": "max(PCell_SNR_1, PCell_SNR_2)",
        "proxy_note": "Measured PCell SNR proxy for the paper SNR feature.",
    },
    "rss_dbm": {
        "paper_symbol": "xi",
        "source_column": "PCell_RSRP_max",
        "proxy_note": "PCell maximum RSRP in dBm, used as the paper RSS proxy.",
    },
    "bandwidth_mhz": {
        "paper_symbol": "B",
        "source_column": "PCell_Downlink_bandwidth_MHz",
        "proxy_note": "Direct downlink PCell bandwidth in MHz; Sub_channels is not used.",
    },
    "cci": {
        "paper_symbol": "rho",
        "source_column": "speed_kmh",
        "proxy_note": "Absolute-speed Doppler proxy: clip(1 - |speed_kmh/3.6 * 5.9e9 / 3e8| / fd_ref, 0, 1).",
    },
}


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    bandwidth_metrics_table_path: Path
    speed_metrics_table_path: Path
    scatter_fig_stem: Path
    ablation_fig_stem: Path
    bandwidth_fig_stem: Path
    cci_fig_stem: Path


class WeightedDQIRegressor:
    """Fixed positive-weight DQI baseline over standardized features."""

    def __init__(self, weights: np.ndarray | None = None) -> None:
        self.weights = weights
        self.scaler = StandardScaler()
        self.effective_weights: np.ndarray | None = None

    def fit(self, x_train: pd.DataFrame, y_train: pd.Series | None = None) -> "WeightedDQIRegressor":
        self.scaler.fit(x_train)
        if self.weights is None:
            weights = np.ones(x_train.shape[1], dtype=float)
        else:
            weights = np.asarray(self.weights, dtype=float)
            if weights.shape[0] != x_train.shape[1]:
                raise ValueError("WeightedDQIRegressor weights must match the number of features.")
        self.effective_weights = weights / weights.sum()
        return self

    def predict(self, x_test: pd.DataFrame) -> np.ndarray:
        if self.effective_weights is None:
            raise RuntimeError("WeightedDQIRegressor must be fitted before prediction.")
        z = self.scaler.transform(x_test)
        raw_score = z @ self.effective_weights
        return sigmoid(raw_score)


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if math.isnan(float(value)):
            return None
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return to_jsonable(value.tolist())
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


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
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    run_id = args.run_id
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{run_id}_predictions.csv",
        metrics_table_path=Path("reports/tables") / f"{run_id}_metrics.csv",
        bandwidth_metrics_table_path=Path("reports/tables") / f"{run_id}_bandwidth_bins.csv",
        speed_metrics_table_path=Path("reports/tables") / f"{run_id}_speed_bins.csv",
        scatter_fig_stem=Path("reports/figures") / f"{run_id}_scatter",
        ablation_fig_stem=Path("reports/figures") / f"{run_id}_ablation",
        bandwidth_fig_stem=Path("reports/figures") / f"{run_id}_bandwidth_bins",
        cci_fig_stem=Path("reports/figures") / f"{run_id}_cci_by_speed",
    )


def load_samples(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Missing processed DQI sample file: {input_path}")

    columns = list(
        dict.fromkeys(
            list(METADATA_COLUMNS)
            + list(FULL_FEATURES)
            + [TARGET_COLUMN, RANKING_TARGET_COLUMN]
            + ["speed_kmh", "doppler_shift_hz"]
        )
    )
    df = pd.read_parquet(input_path, columns=columns)
    df = df.dropna(subset=list(FULL_FEATURES) + [TARGET_COLUMN, RANKING_TARGET_COLUMN]).copy()
    df = df[df[TARGET_COLUMN].between(0.0, 1.0, inclusive="both")].copy()
    df = df[df[RANKING_TARGET_COLUMN] >= 0.0].copy()
    df = df[df["bandwidth_mhz"] > 0.0].copy()
    df = df[df["speed_kmh"] >= 0.0].copy()
    df = df[df["cci"].between(0.0, 1.0, inclusive="both")].copy()
    if df.empty:
        raise ValueError("No valid cellular DQI samples remain after feature and target filtering.")
    return df.sort_values(["timestamp", "device", "channel_id"]).reset_index(drop=True)


def split_samples(
    df: pd.DataFrame,
    holdout_device: str,
    min_holdout_rows: int,
    min_ranking_groups: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    fallback_reason = f"Holdout device {holdout_device} had fewer than {min_holdout_rows} rows."
    if holdout_device in set(df["device"].dropna().astype(str).unique()):
        train = df[df["device"].astype(str) != holdout_device].copy()
        test = df[df["device"].astype(str) == holdout_device].copy()
        ranking_group_count = count_ranking_groups(test)
        if len(train) >= min_holdout_rows and len(test) >= min_holdout_rows and ranking_group_count >= min_ranking_groups:
            return train, test, {
                "method": "device_holdout",
                "holdout_device": holdout_device,
                "train_devices": sorted(train["device"].dropna().astype(str).unique().tolist()),
                "test_devices": sorted(test["device"].dropna().astype(str).unique().tolist()),
                "train_rows": len(train),
                "test_rows": len(test),
                "test_ranking_groups": ranking_group_count,
            }
        if len(train) >= min_holdout_rows and len(test) >= min_holdout_rows:
            fallback_reason = (
                f"Holdout device {holdout_device} had {ranking_group_count} multi-candidate timestamp groups, "
                f"below the minimum {min_ranking_groups} required for ranking metrics."
            )

    train, test = chronological_timestamp_split(df, train_fraction=0.7)
    return train, test, {
        "method": "chronological_70_30",
        "fallback_reason": fallback_reason,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_ranking_groups": count_ranking_groups(test),
    }


def count_ranking_groups(frame: pd.DataFrame) -> int:
    return int((frame.groupby("timestamp", sort=False).size() >= 2).sum())


def chronological_timestamp_split(df: pd.DataFrame, train_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    split_index = int(len(ordered) * train_fraction)
    split_index = min(max(split_index, 1), len(ordered) - 1)
    boundary_timestamp = ordered.loc[split_index, "timestamp"]
    train = ordered[ordered["timestamp"] < boundary_timestamp].copy()
    test = ordered[ordered["timestamp"] >= boundary_timestamp].copy()
    if train.empty or test.empty:
        train = ordered.iloc[:split_index].copy()
        test = ordered.iloc[split_index:].copy()
    return train, test


def feature_metadata_with_normalization(train: pd.DataFrame) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for feature in FULL_FEATURES:
        values = train[feature].to_numpy(dtype=float)
        metadata[feature] = {
            **FEATURE_METADATA[feature],
            "normalization": {
                "method": "StandardScaler fitted on train split",
                "mean": float(np.mean(values)),
                "scale": float(np.std(values, ddof=0)),
            },
        }
    return metadata


def make_model(name: str, seed: int, max_mlp_iter: int):
    if name == "weighted":
        return WeightedDQIRegressor()
    if name == "ridge":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        )
    if name == "mlp":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        activation="relu",
                        solver="adam",
                        alpha=1e-4,
                        batch_size=2048,
                        learning_rate_init=1e-3,
                        max_iter=max_mlp_iter,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=10,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model name: {name}")


def safe_correlation(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> float:
    if len(y_true) < 2 or np.nanstd(y_true) == 0.0 or np.nanstd(y_pred) == 0.0:
        return float("nan")
    if kind == "pearson":
        value = stats.pearsonr(y_true, y_pred).statistic
    elif kind == "spearman":
        value = stats.spearmanr(y_true, y_pred).statistic
    else:
        raise ValueError(f"Unknown correlation kind: {kind}")
    return float(value)


def ranking_metrics(frame: pd.DataFrame, prediction_column: str, seed: int, top_ks: tuple[int, ...] = (1, 3)) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    groups_considered = 0
    best_hits = 0
    topk_values: dict[int, list[float]] = {k: [] for k in top_ks}
    random_values: dict[int, list[float]] = {k: [] for k in top_ks}
    oracle_values: dict[int, list[float]] = {k: [] for k in top_ks}

    for _, group in frame.groupby("timestamp", sort=False):
        if len(group) < 2:
            continue
        groups_considered += 1
        true_values = group[RANKING_TARGET_COLUMN].to_numpy(dtype=float)
        pred_values = group[prediction_column].to_numpy(dtype=float)

        pred_best_index = int(np.argmax(pred_values))
        true_best = float(np.max(true_values))
        if true_values[pred_best_index] >= true_best - 1e-12:
            best_hits += 1

        order_pred = np.argsort(-pred_values)
        order_true = np.argsort(-true_values)
        for k in top_ks:
            actual_k = min(k, len(group))
            random_indices = rng.choice(len(group), size=actual_k, replace=False)
            topk_values[k].append(float(np.mean(true_values[order_pred[:actual_k]])))
            random_values[k].append(float(np.mean(true_values[random_indices])))
            oracle_values[k].append(float(np.mean(true_values[order_true[:actual_k]])))

    metrics: dict[str, Any] = {
        "ranking_groups": groups_considered,
        "ranking_accuracy": best_hits / groups_considered if groups_considered else float("nan"),
    }
    for k in top_ks:
        predicted_mean = float(np.mean(topk_values[k])) if topk_values[k] else float("nan")
        random_mean = float(np.mean(random_values[k])) if random_values[k] else float("nan")
        oracle_mean = float(np.mean(oracle_values[k])) if oracle_values[k] else float("nan")
        metrics[f"top{k}_predicted_throughput_mbps"] = predicted_mean
        metrics[f"top{k}_random_throughput_mbps"] = random_mean
        metrics[f"top{k}_oracle_throughput_mbps"] = oracle_mean
        metrics[f"top{k}_gain_vs_random_mbps"] = predicted_mean - random_mean
        metrics[f"top{k}_gap_to_oracle_mbps"] = oracle_mean - predicted_mean
    return metrics


def evaluate_predictions(test_frame: pd.DataFrame, prediction_column: str, seed: int) -> dict[str, Any]:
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
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "pearson": safe_correlation(y_true, y_pred, "pearson"),
        "spearman": safe_correlation(y_true, y_pred, "spearman"),
    }
    metrics.update(ranking_metrics(frame, prediction_column, seed=seed))
    return metrics


def fit_predict_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    model_name: str,
    features: tuple[str, ...],
    seed: int,
    max_mlp_iter: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    model = make_model(model_name, seed=seed, max_mlp_iter=max_mlp_iter)
    x_train = train.loc[:, features]
    y_train = train[TARGET_COLUMN]
    x_test = test.loc[:, features]

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train, y_train)
    y_pred = np.asarray(model.predict(x_test), dtype=float)
    y_pred = np.clip(y_pred, 0.0, 1.0)

    model_info: dict[str, Any] = {"model_name": model_name, "features": list(features)}
    convergence_warnings = [str(item.message) for item in caught_warnings if issubclass(item.category, ConvergenceWarning)]
    model_info["convergence_warning"] = bool(convergence_warnings)
    if convergence_warnings:
        model_info["warnings"] = convergence_warnings
    if model_name == "weighted":
        model_info["weights"] = dict(zip(features, model.effective_weights.tolist(), strict=True))
    if model_name == "ridge":
        ridge = model.named_steps["model"]
        model_info["coefficients"] = dict(zip(features, ridge.coef_.tolist(), strict=True))
        model_info["intercept"] = float(ridge.intercept_)
    if model_name == "mlp":
        mlp = model.named_steps["model"]
        model_info["mlp_iterations"] = int(mlp.n_iter_)
        model_info["mlp_loss"] = float(mlp.loss_)
    return y_pred, model_info


def add_speed_bins(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["speed_bin"] = pd.cut(
        result["speed_kmh"],
        bins=SPEED_BINS,
        labels=SPEED_LABELS,
        right=False,
        include_lowest=True,
    )
    return result


def speed_stratified_metrics(predictions: pd.DataFrame, prediction_columns: tuple[str, ...], seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    frame = add_speed_bins(predictions)
    for speed_bin in SPEED_LABELS:
        bin_frame = frame[frame["speed_bin"].astype(str) == speed_bin].copy()
        if bin_frame.empty:
            continue
        for column in prediction_columns:
            metrics = evaluate_predictions(bin_frame, column, seed=seed)
            rows.append(
                {
                    "speed_bin": speed_bin,
                    "prediction_column": column,
                    "rows": int(bin_frame[column].notna().sum()),
                    "mean_throughput_mbps": float(bin_frame[RANKING_TARGET_COLUMN].mean()),
                    "mean_predicted_dqi": float(bin_frame[column].mean()),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def bandwidth_stratified_metrics(predictions: pd.DataFrame, prediction_columns: tuple[str, ...], seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bandwidth in sorted(predictions["bandwidth_mhz"].dropna().unique()):
        frame = predictions[predictions["bandwidth_mhz"] == bandwidth].copy()
        if frame.empty:
            continue
        for column in prediction_columns:
            metrics = evaluate_predictions(frame, column, seed=seed)
            rows.append(
                {
                    "bandwidth_mhz": float(bandwidth),
                    "prediction_column": column,
                    "rows": int(frame[column].notna().sum()),
                    "mean_throughput_mbps": float(frame[RANKING_TARGET_COLUMN].mean()),
                    "mean_predicted_dqi": float(frame[column].mean()),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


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
        paths.bandwidth_metrics_table_path,
        paths.speed_metrics_table_path,
        paths.scatter_fig_stem,
        paths.ablation_fig_stem,
        paths.bandwidth_fig_stem,
        paths.cci_fig_stem,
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

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "target": TARGET_COLUMN,
        "target_kind": "throughput",
        "target_value_normalization": {
            "method": "datarate / target_datarate, clipped to [0, 1]",
            "source_columns": ["datarate", "target_datarate"],
            "ranking_and_gain_column": RANKING_TARGET_COLUMN,
            "ranking_and_gain_unit": "Mbps",
        },
        "full_features": list(FULL_FEATURES),
        "feature_metadata": feature_metadata_with_normalization(train),
        "speed_bins_kmh": list(SPEED_LABELS),
        "figure_formats": list(FIGURE_FORMATS),
        "split": split_info,
        "models": {
            "weighted": {"type": "fixed equal positive weights over standardized features"},
            "ridge": {"alpha": 1.0},
            "mlp": {
                "hidden_layer_sizes": [32, 16],
                "batch_size": 2048,
                "max_iter": args.max_mlp_iter,
                "early_stopping": True,
                "validation_fraction": 0.15,
            },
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

    predictions = test.loc[:, list(METADATA_COLUMNS) + [TARGET_COLUMN] + list(ANALYSIS_COLUMNS)].copy()
    metrics_rows: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"config": config, "models": {}, "ablations": {}, "bandwidth_stratified": {}, "speed_stratified": {}}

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
        model_metrics = evaluate_predictions(predictions, label, seed=args.seed)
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
        ablation_metrics = evaluate_predictions(predictions, label, seed=args.seed)
        metrics["ablations"][label] = {
            **model_info,
            "removed_feature": removed_feature,
            **ablation_metrics,
        }
        metrics_rows.append({"run": label, "kind": "ablation", "removed_feature": removed_feature, **ablation_metrics})

    bandwidth_prediction_columns = ("weighted_full", "ridge_full", "mlp_full", "ridge_remove_bandwidth_mhz")
    speed_prediction_columns = ("weighted_full", "ridge_full", "mlp_full", "ridge_remove_cci")
    bandwidth_metrics = bandwidth_stratified_metrics(predictions, bandwidth_prediction_columns, seed=args.seed)
    speed_metrics = speed_stratified_metrics(predictions, speed_prediction_columns, seed=args.seed)
    metrics["bandwidth_stratified"] = bandwidth_metrics.to_dict(orient="records")
    metrics["speed_stratified"] = speed_metrics.to_dict(orient="records")

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics), indent=2), encoding="utf-8")
    predictions.to_csv(paths.predictions_path, index=False)
    pd.DataFrame(metrics_rows).to_csv(paths.metrics_table_path, index=False)
    bandwidth_metrics.to_csv(paths.bandwidth_metrics_table_path, index=False)
    speed_metrics.to_csv(paths.speed_metrics_table_path, index=False)
    write_scatter_figure(predictions, paths.scatter_fig_stem)
    write_ablation_figure(pd.DataFrame(metrics_rows), paths.ablation_fig_stem)
    write_bandwidth_figure(bandwidth_metrics, paths.bandwidth_fig_stem)
    write_cci_distribution_figure(predictions, paths.cci_fig_stem)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote bandwidth metrics table: {paths.bandwidth_metrics_table_path}")
    print(f"Wrote speed metrics table: {paths.speed_metrics_table_path}")
    print(
        "Wrote figure stems: "
        f"{paths.scatter_fig_stem}, {paths.ablation_fig_stem}, {paths.bandwidth_fig_stem}, {paths.cci_fig_stem}"
    )
    return metrics


def write_scatter_figure(predictions: pd.DataFrame, output_stem: Path, max_points: int = 5000) -> None:
    model_columns = ["weighted_full", "ridge_full", "mlp_full"]
    sample = predictions.sample(n=min(max_points, len(predictions)), random_state=RANDOM_SEED)

    fig, axes = plt.subplots(1, len(model_columns), figsize=FIG_DOUBLE, sharex=True, sharey=True)
    display_names = {
        "weighted_full": "Weighted-DQI",
        "ridge_full": "Ridge-DQI",
        "mlp_full": "MLP-DQI",
    }
    for axis, column in zip(axes, model_columns, strict=True):
        axis.scatter(sample[TARGET_COLUMN], sample[column], s=4, color=PALETTE["blue"], linewidths=0)
        axis.plot([0, 1], [0, 1], color=PALETTE["black"], linewidth=1, linestyle="--")
        axis.set_title(display_names[column])
        axis.set_xlabel("Measured throughput target")
        axis.set_ylabel("Predicted DQI")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(True, linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_ablation_figure(metrics_table: pd.DataFrame, output_stem: Path) -> None:
    rows = metrics_table[metrics_table["kind"].isin(["model", "ablation"])].copy()
    rows = rows[rows["run"].isin(["ridge_full"]) | rows["run"].str.startswith("ridge_remove_")]
    label_map = {
        "ridge_full": "Full",
        "ridge_remove_snr_db": "No SNR",
        "ridge_remove_rss_dbm": "No RSS",
        "ridge_remove_bandwidth_mhz": "No bandwidth",
        "ridge_remove_cci": "No CCI",
    }
    rows["label"] = rows["run"].map(label_map).fillna(rows["run"])

    fig, axis = plt.subplots(figsize=FIG_SINGLE)
    axis.bar(rows["label"], rows["mae"], color=PALETTE["blue"])
    axis.set_ylabel("MAE")
    axis.set_title("Ridge-DQI feature ablation")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_bandwidth_figure(bandwidth_metrics: pd.DataFrame, output_stem: Path) -> None:
    if bandwidth_metrics.empty:
        return
    rows = bandwidth_metrics[bandwidth_metrics["prediction_column"] == "ridge_full"].copy()
    rows = rows.sort_values("bandwidth_mhz")
    labels = [f"{value:g}" for value in rows["bandwidth_mhz"].to_numpy(dtype=float)]

    fig, axis = plt.subplots(figsize=FIG_SINGLE)
    x = np.arange(len(rows))
    axis.bar(x - 0.18, rows["mean_throughput_mbps"], width=0.36, color=PALETTE["blue"], label="Throughput")
    axis.set_ylabel("Throughput (Mbps)")
    axis.set_xlabel("PCell downlink bandwidth (MHz)")
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)

    twin = axis.twinx()
    twin.plot(x + 0.18, rows["mean_predicted_dqi"], color=PALETTE["orange"], marker="o", linewidth=1.2, label="DQI")
    twin.set_ylabel("Predicted DQI")
    twin.set_ylim(0, 1)
    axis.set_title("Bandwidth-stratified throughput and DQI")

    handles, labels_left = axis.get_legend_handles_labels()
    twin_handles, labels_right = twin.get_legend_handles_labels()
    axis.legend(handles + twin_handles, labels_left + labels_right, loc="best")
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def write_cci_distribution_figure(predictions: pd.DataFrame, output_stem: Path) -> None:
    frame = add_speed_bins(predictions)
    groups = [frame.loc[frame["speed_bin"].astype(str) == label, "cci"].dropna().to_numpy(dtype=float) for label in SPEED_LABELS]
    if not any(len(group) for group in groups):
        return

    fig, axis = plt.subplots(figsize=FIG_SINGLE)
    axis.boxplot(groups, tick_labels=SPEED_LABELS, patch_artist=True)
    for patch in axis.patches:
        patch.set_facecolor(PALETTE["blue"])
    axis.set_xlabel("Speed bin (km/h)")
    axis.set_ylabel("Doppler CCI")
    axis.set_title("CCI by absolute speed")
    axis.set_ylim(0, 1.05)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save_paper_figure(fig, str(output_stem), formats=FIGURE_FORMATS)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

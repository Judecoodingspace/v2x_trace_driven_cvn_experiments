"""Run Berlin V2X sidelink DQI baseline experiments."""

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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.paper_figure_style import FIG_DOUBLE, FIG_SINGLE, PALETTE, apply_paper_style, save_paper_figure


RUN_ID = "berlin_sidelink_dqi_paper_aligned_v1"
RANDOM_SEED = 42
FULL_FEATURES = ("snr_db", "rss_dbm", "resource_proxy", "cci")
TARGET_COLUMN = "target_value"
METADATA_COLUMNS = ("timestamp", "scenario", "link_id", "channel_id")
ANALYSIS_COLUMNS = ("relative_speed_kmh", "cci", "snr_stability_cci", "doppler_shift_hz")
SUPPLEMENTARY_FEATURES = ("snr_db", "rss_dbm", "resource_proxy", "snr_stability_cci")
SPEED_BINS = (0.0, 5.0, 30.0, 60.0, float("inf"))
SPEED_LABELS = ("0-5", "5-30", "30-60", ">60")
FIGURE_FORMATS = ("eps", "pdf", "png")

FEATURE_METADATA: dict[str, dict[str, str]] = {
    "snr_db": {
        "paper_symbol": "gamma_hat",
        "source_column": "SNR",
        "definition": "Measured Berlin V2X SNR proxy for the paper gamma feature.",
    },
    "rss_dbm": {
        "paper_symbol": "xi",
        "source_column": "RSRP",
        "definition": "RSRP in dBm, used as the primary trace proxy for paper RSS.",
    },
    "resource_proxy": {
        "paper_symbol": "B_proxy",
        "source_column": "Sub_channels",
        "definition": "Subchannel count used as a resource proxy rather than Hz bandwidth.",
    },
    "cci": {
        "paper_symbol": "rho",
        "source_column": "speed_kmh_source, speed_kmh_destination",
        "definition": "Doppler CCI from relative Tx/Rx speed: clip(1 - |fd| / fd_ref, 0, 1).",
    },
    "snr_stability_cci": {
        "paper_symbol": "rho_hat_snr",
        "source_column": "SNR",
        "definition": "Diagnostic SNR rolling-std stability proxy; not the paper primary CCI.",
    },
}


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    speed_metrics_table_path: Path
    scatter_fig_stem: Path
    ablation_fig_stem: Path
    speed_fig_stem: Path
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
        default=Path("data/processed/berlin_v2x/dqi_sidelink_samples.parquet"),
        help="Processed Berlin V2X sidelink DQI sample parquet.",
    )
    parser.add_argument("--run-id", default=RUN_ID, help="Run identifier used in output filenames.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed for reproducibility.")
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
        speed_metrics_table_path=Path("reports/tables") / f"{run_id}_speed_bins.csv",
        scatter_fig_stem=Path("reports/figures") / f"{run_id}_scatter",
        ablation_fig_stem=Path("reports/figures") / f"{run_id}_ablation",
        speed_fig_stem=Path("reports/figures") / f"{run_id}_speed_bins",
        cci_fig_stem=Path("reports/figures") / f"{run_id}_cci_by_speed",
    )


def load_samples(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Missing processed DQI sample file: {input_path}")

    columns = list(dict.fromkeys(list(METADATA_COLUMNS) + list(FULL_FEATURES) + [TARGET_COLUMN, "packet_success"] + list(ANALYSIS_COLUMNS)))
    df = pd.read_parquet(input_path, columns=columns)
    df = df.dropna(subset=list(FULL_FEATURES) + [TARGET_COLUMN]).copy()
    df = df[df[TARGET_COLUMN].between(0.0, 1.0, inclusive="both")].copy()
    df = df[df["relative_speed_kmh"] >= 0.0].copy()
    df = df[df["cci"].between(0.0, 1.0, inclusive="both")].copy()
    if df.empty:
        raise ValueError("No valid DQI samples remain after feature and target filtering.")
    return df.sort_values(["timestamp", "link_id", "channel_id"]).reset_index(drop=True)


def split_samples(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    scenarios = set(df["scenario"].dropna().astype(str).unique())
    if {"S1", "S2"}.issubset(scenarios):
        train = df[df["scenario"].astype(str) == "S1"].copy()
        test = df[df["scenario"].astype(str) == "S2"].copy()
        if len(train) >= 1000 and len(test) >= 1000:
            return train, test, {
                "method": "scenario_holdout",
                "train_scenarios": ["S1"],
                "test_scenarios": ["S2"],
                "train_rows": len(train),
                "test_rows": len(test),
            }

    ordered = df.sort_values("timestamp").reset_index(drop=True)
    split_index = int(len(ordered) * 0.7)
    train = ordered.iloc[:split_index].copy()
    test = ordered.iloc[split_index:].copy()
    return train, test, {
        "method": "chronological_70_30",
        "train_rows": len(train),
        "test_rows": len(test),
    }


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
        true_values = group[TARGET_COLUMN].to_numpy(dtype=float)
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
        metrics[f"top{k}_predicted_packet_success"] = predicted_mean
        metrics[f"top{k}_random_packet_success"] = random_mean
        metrics[f"top{k}_oracle_packet_success"] = oracle_mean
        metrics[f"top{k}_gain_vs_random"] = predicted_mean - random_mean
        metrics[f"top{k}_gap_to_oracle"] = oracle_mean - predicted_mean
    return metrics


def evaluate_predictions(test_frame: pd.DataFrame, prediction_column: str, seed: int) -> dict[str, Any]:
    frame = test_frame.dropna(subset=[TARGET_COLUMN, prediction_column]).copy()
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
    if convergence_warnings:
        model_info["convergence_warning"] = True
        model_info["warnings"] = convergence_warnings
    else:
        model_info["convergence_warning"] = False
    if model_name == "mlp":
        mlp = model.named_steps["model"]
        model_info["mlp_iterations"] = int(mlp.n_iter_)
        model_info["mlp_loss"] = float(mlp.loss_)
    return y_pred, model_info


def fit_predict_complete_cases(
    train: pd.DataFrame,
    test: pd.DataFrame,
    model_name: str,
    features: tuple[str, ...],
    seed: int,
    max_mlp_iter: int,
) -> tuple[pd.Series, dict[str, Any]]:
    train_complete = train.dropna(subset=list(features) + [TARGET_COLUMN]).copy()
    test_complete = test.dropna(subset=list(features) + [TARGET_COLUMN]).copy()
    predictions = pd.Series(np.nan, index=test.index, dtype=float)
    if train_complete.empty or test_complete.empty:
        return predictions, {
            "model_name": model_name,
            "features": list(features),
            "convergence_warning": False,
            "skipped": True,
            "reason": "No complete rows for supplementary feature set.",
        }
    y_pred, model_info = fit_predict_model(
        train_complete,
        test_complete,
        model_name=model_name,
        features=features,
        seed=seed,
        max_mlp_iter=max_mlp_iter,
    )
    predictions.loc[test_complete.index] = y_pred
    return predictions, {**model_info, "complete_train_rows": len(train_complete), "complete_test_rows": len(test_complete)}


def add_speed_bins(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["speed_bin"] = pd.cut(
        result["relative_speed_kmh"],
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
        paths.speed_metrics_table_path,
        paths.scatter_fig_stem,
        paths.ablation_fig_stem,
        paths.speed_fig_stem,
        paths.cci_fig_stem,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    df = load_samples(paths.input_path)
    train, test, split_info = split_samples(df)
    if train.empty or test.empty:
        raise ValueError("Train/test split produced an empty partition.")

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "target": TARGET_COLUMN,
        "target_kind": "packet_success",
        "full_features": list(FULL_FEATURES),
        "feature_metadata": FEATURE_METADATA,
        "supplementary_features": {
            "ridge_snr_stability_cci": list(SUPPLEMENTARY_FEATURES),
        },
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

    predictions = test.loc[:, list(METADATA_COLUMNS) + [TARGET_COLUMN, "packet_success"] + list(ANALYSIS_COLUMNS)].copy()
    metrics_rows: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"config": config, "models": {}, "ablations": {}, "diagnostics": {}}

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

    diagnostic_label = "ridge_snr_stability_cci"
    diagnostic_pred, diagnostic_info = fit_predict_complete_cases(
        train,
        test,
        model_name="ridge",
        features=SUPPLEMENTARY_FEATURES,
        seed=args.seed,
        max_mlp_iter=args.max_mlp_iter,
    )
    predictions[diagnostic_label] = diagnostic_pred
    diagnostic_metrics = evaluate_predictions(predictions, diagnostic_label, seed=args.seed)
    metrics["diagnostics"][diagnostic_label] = {
        **diagnostic_info,
        "diagnostic_note": "Uses the old SNR rolling-std CCI proxy instead of Doppler CCI.",
        **diagnostic_metrics,
    }
    metrics_rows.append({"run": diagnostic_label, "kind": "diagnostic", **diagnostic_metrics})

    speed_prediction_columns = ("weighted_full", "ridge_full", "mlp_full", "ridge_remove_cci", diagnostic_label)
    speed_metrics = speed_stratified_metrics(predictions, speed_prediction_columns, seed=args.seed)
    metrics["speed_stratified"] = speed_metrics.to_dict(orient="records")

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics), indent=2), encoding="utf-8")
    predictions.to_csv(paths.predictions_path, index=False)
    pd.DataFrame(metrics_rows).to_csv(paths.metrics_table_path, index=False)
    speed_metrics.to_csv(paths.speed_metrics_table_path, index=False)
    write_scatter_figure(predictions, paths.scatter_fig_stem)
    write_ablation_figure(pd.DataFrame(metrics_rows), paths.ablation_fig_stem)
    write_speed_figure(speed_metrics, paths.speed_fig_stem)
    write_cci_distribution_figure(predictions, paths.cci_fig_stem)

    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote speed metrics table: {paths.speed_metrics_table_path}")
    print(
        "Wrote figure stems: "
        f"{paths.scatter_fig_stem}, {paths.ablation_fig_stem}, {paths.speed_fig_stem}, {paths.cci_fig_stem}"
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
    for axis, column in zip(axes, model_columns):
        axis.scatter(sample[TARGET_COLUMN], sample[column], s=4, color=PALETTE["blue"], linewidths=0)
        axis.plot([0, 1], [0, 1], color=PALETTE["black"], linewidth=1, linestyle="--")
        axis.set_title(display_names[column])
        axis.set_xlabel("Measured packet success")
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
        "ridge_remove_resource_proxy": "No resource",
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


def write_speed_figure(speed_metrics: pd.DataFrame, output_stem: Path) -> None:
    if speed_metrics.empty:
        return
    model_columns = ["weighted_full", "ridge_full", "mlp_full", "ridge_remove_cci"]
    display_names = {
        "weighted_full": "Weighted",
        "ridge_full": "Ridge",
        "mlp_full": "MLP",
        "ridge_remove_cci": "Ridge no CCI",
    }
    rows = speed_metrics[speed_metrics["prediction_column"].isin(model_columns)].copy()
    pivot = rows.pivot(index="speed_bin", columns="prediction_column", values="mae").reindex(SPEED_LABELS)

    fig, axis = plt.subplots(figsize=FIG_DOUBLE)
    x = np.arange(len(pivot.index))
    width = 0.18
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"]]
    for offset, column in enumerate(model_columns):
        values = pivot[column].to_numpy(dtype=float)
        axis.bar(x + (offset - 1.5) * width, values, width=width, label=display_names[column], color=colors[offset])
    axis.set_xticks(x)
    axis.set_xticklabels(pivot.index)
    axis.set_xlabel("Relative speed bin (km/h)")
    axis.set_ylabel("MAE")
    axis.set_title("Speed-stratified DQI error")
    axis.legend(ncols=2)
    axis.grid(axis="y", linewidth=0.3, alpha=0.4)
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
    axis.set_xlabel("Relative speed bin (km/h)")
    axis.set_ylabel("Doppler CCI")
    axis.set_title("CCI by relative speed")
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

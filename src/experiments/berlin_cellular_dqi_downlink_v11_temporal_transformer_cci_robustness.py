"""Evaluate a temporal Transformer for CCI-aware future-DQI robustness."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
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
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.experiments.berlin_cellular_dqi_downlink import (
    ANALYSIS_COLUMNS,
    FULL_FEATURES,
    METADATA_COLUMNS,
    RANDOM_SEED,
    RANKING_TARGET_COLUMN,
    TARGET_COLUMN,
    load_samples,
    split_samples,
    to_jsonable,
)
from src.experiments.berlin_cellular_dqi_downlink_v3_future_stability import (
    FUTURE_TARGET_COLUMN,
    FUTURE_THROUGHPUT_COLUMN,
    PRIMARY_HORIZON,
    add_future_labels,
    evaluate_future_predictions,
    rows_for_horizon,
)
from src.experiments.berlin_cellular_dqi_downlink_v6_feature_subset_future_stability import (
    fast_bootstrap_confidence_intervals,
    future_group_metric_frame,
)
from src.experiments.berlin_cellular_dqi_downlink_v10_temporal_cci_robustness import (
    CCI_BINS,
    CCI_LABELS,
    HISTORY_WINDOWS_SECONDS,
    RULE_RUNS,
    SPEED_BINS,
    SPEED_LABELS,
    TEMPORAL_ALL_FEATURES,
    add_interaction_features,
    add_rule_scores,
    add_temporal_history_features,
    fit_temporal_models,
    history_coverage,
    stratified_metrics,
)


RUN_ID = "berlin_cellular_dqi_downlink_v11_temporal_transformer_cci_robustness"
TABLE_DIR = Path("reports/tables/2026-06-10_v11_temporal_transformer_cci_robustness")
DEFAULT_HORIZONS = (3, 5, 10)
SEQUENCE_FEATURES = (
    "snr_db",
    "bandwidth_mhz",
    "cci",
    RANKING_TARGET_COLUMN,
    TARGET_COLUMN,
    "speed_kmh",
    "delta_t_seconds_from_current",
)
BASELINE_RUNS = (
    "snr_bandwidth_rule",
    "snr_bandwidth_rule_soft_cci_penalty",
    "hist_target_mean_30s_fallback",
    "hist_target_mean_60s_fallback",
    "ridge_snr_bw",
    "ridge_snr_bw_cci_interactions",
    "ridge_temporal_30s",
    "ridge_temporal_all",
)
TRANSFORMER_RUN = "transformer_temporal_60s"
PREDICTION_RUNS = BASELINE_RUNS + (TRANSFORMER_RUN,)
PAIRED_COMPARISONS = (
    (TRANSFORMER_RUN, "ridge_temporal_all"),
    (TRANSFORMER_RUN, "ridge_temporal_30s"),
    (TRANSFORMER_RUN, "hist_target_mean_30s_fallback"),
    ("ridge_temporal_all", "ridge_snr_bw_cci_interactions"),
)
DELTA_METRICS = ("mae", "ranking_accuracy", "top1_gain_vs_random_mbps", "mean_regret_mbps")


@dataclass(frozen=True)
class ExperimentPaths:
    input_path: Path
    config_path: Path
    metrics_json_path: Path
    predictions_path: Path
    metrics_table_path: Path
    bootstrap_ci_table_path: Path
    paired_delta_ci_table_path: Path
    stratified_metrics_table_path: Path
    sequence_coverage_table_path: Path
    channel_holdout_table_path: Path
    training_log_table_path: Path
    paper_table_path: Path


@dataclass
class SequenceStore:
    sequences: np.ndarray
    padding_mask: np.ndarray
    lengths: np.ndarray
    feature_names: tuple[str, ...]
    max_len: int
    max_history_seconds: int


class TemporalTransformerRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        max_len: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(x) + self.position_embedding[:, : x.shape[1], :]
        encoded = self.encoder(hidden, src_key_padding_mask=padding_mask)
        pooled = encoded[:, -1, :]
        return torch.sigmoid(self.head(pooled).squeeze(-1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet"))
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--holdout-device", default="pc4")
    parser.add_argument("--min-holdout-rows", type=int, default=1000)
    parser.add_argument("--min-ranking-groups", type=int, default=100)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--max-sequence-length", type=int, default=60)
    parser.add_argument("--max-history-seconds", type=int, default=60)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--channel-holdout-top-n", type=int, default=8)
    parser.add_argument("--min-channel-holdout-rows", type=int, default=300)
    parser.add_argument("--channel-holdout-max-epochs", type=int, default=15)
    return parser.parse_args()


def make_paths(args: argparse.Namespace) -> ExperimentPaths:
    run_id = args.run_id
    return ExperimentPaths(
        input_path=args.input,
        config_path=Path("results/logs") / f"{run_id}_config.json",
        metrics_json_path=Path("results/metrics") / f"{run_id}_metrics.json",
        predictions_path=Path("results/metrics") / f"{run_id}_predictions.csv",
        metrics_table_path=TABLE_DIR / f"{run_id}_metrics.csv",
        bootstrap_ci_table_path=TABLE_DIR / f"{run_id}_bootstrap_ci.csv",
        paired_delta_ci_table_path=TABLE_DIR / f"{run_id}_paired_delta_ci.csv",
        stratified_metrics_table_path=TABLE_DIR / f"{run_id}_stratified_metrics.csv",
        sequence_coverage_table_path=TABLE_DIR / f"{run_id}_sequence_coverage.csv",
        channel_holdout_table_path=TABLE_DIR / f"{run_id}_channel_holdout.csv",
        training_log_table_path=TABLE_DIR / f"{run_id}_training_log.csv",
        paper_table_path=TABLE_DIR / f"{run_id}_paper_table.csv",
    )


def metric_values(group_metrics: pd.DataFrame, metric: str) -> np.ndarray:
    if metric == "mae":
        return (
            group_metrics["abs_error_sum"].to_numpy(dtype=float)
            / group_metrics["row_count"].replace(0, np.nan).to_numpy(dtype=float)
        )
    if metric == "ranking_accuracy":
        return group_metrics["ranking_accuracy"].to_numpy(dtype=float)
    if metric == "top1_gain_vs_random_mbps":
        return group_metrics["top1_gain_vs_random_mbps"].to_numpy(dtype=float)
    if metric == "mean_regret_mbps":
        return group_metrics["regret_mbps"].to_numpy(dtype=float)
    raise KeyError(metric)


def paired_delta_confidence_intervals(
    predictions: pd.DataFrame,
    prediction_columns: tuple[str, ...],
    point_metrics: dict[str, dict[str, Any]],
    n_bootstrap: int,
    seed: int,
    horizon: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + horizon + 11003)
    per_group = {
        column: future_group_metric_frame(predictions, column).set_index("timestamp")
        for column in prediction_columns
        if column in predictions
    }
    rows: list[dict[str, Any]] = []
    for left, right in PAIRED_COMPARISONS:
        if left not in per_group or right not in per_group:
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
                    "horizon_seconds": horizon,
                    "left_run": left,
                    "right_run": right,
                    "metric": metric,
                    "point_delta_left_minus_right": point_metrics[left][metric] - point_metrics[right][metric],
                    "ci_low": float(np.nanpercentile(samples, 2.5)),
                    "ci_high": float(np.nanpercentile(samples, 97.5)),
                    "bootstrap_samples": n_bootstrap,
                    "paired_groups": int(len(delta)),
                    "direction": "negative_better" if metric in {"mae", "mean_regret_mbps"} else "positive_better",
                }
            )
    return pd.DataFrame(rows)


def chronological_train_val_split(frame: pd.DataFrame, validation_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values("timestamp").copy()
    timestamps = pd.Series(pd.to_datetime(ordered["timestamp"]).drop_duplicates().sort_values().to_numpy())
    if len(timestamps) < 3:
        split_index = int(len(ordered) * (1.0 - validation_fraction))
        return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()
    boundary_index = int(math.floor(len(timestamps) * (1.0 - validation_fraction)))
    boundary_index = min(max(boundary_index, 1), len(timestamps) - 1)
    boundary = timestamps.iloc[boundary_index]
    train = ordered[pd.to_datetime(ordered["timestamp"]) < boundary].copy()
    val = ordered[pd.to_datetime(ordered["timestamp"]) >= boundary].copy()
    if train.empty or val.empty:
        split_index = int(len(ordered) * (1.0 - validation_fraction))
        train = ordered.iloc[:split_index].copy()
        val = ordered.iloc[split_index:].copy()
    return train, val


def build_sequence_store(
    df: pd.DataFrame,
    feature_columns: tuple[str, ...],
    max_history_seconds: int,
    max_len: int,
) -> SequenceStore:
    n_rows = int(df["sample_id"].max()) + 1
    input_dim = len(feature_columns) + 1
    sequences = np.zeros((n_rows, max_len, input_dim), dtype=np.float32)
    padding_mask = np.ones((n_rows, max_len), dtype=bool)
    lengths = np.zeros(n_rows, dtype=np.int16)
    max_history_ns = int(max_history_seconds * 1_000_000_000)
    ordered = df.sort_values(["device", "channel_id", "timestamp"]).copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"])
    for _, group in ordered.groupby(["device", "channel_id"], sort=False):
        group = group.sort_values("timestamp")
        times = group["timestamp"].astype("int64").to_numpy(dtype=np.int64)
        sample_ids = group["sample_id"].to_numpy(dtype=int)
        values = group.loc[:, feature_columns].to_numpy(dtype=np.float32)
        for position, sample_id in enumerate(sample_ids):
            start = int(np.searchsorted(times, times[position] - max_history_ns, side="left"))
            start = max(start, position - max_len + 1)
            window_values = values[start : position + 1]
            window_times = times[start : position + 1]
            offsets = ((window_times - times[position]) / 1_000_000_000.0).astype(np.float32).reshape(-1, 1)
            seq = np.concatenate([window_values, offsets], axis=1)
            length = int(len(seq))
            sequences[sample_id, -length:, :] = seq
            padding_mask[sample_id, -length:] = False
            lengths[sample_id] = length
    return SequenceStore(
        sequences=sequences,
        padding_mask=padding_mask,
        lengths=lengths,
        feature_names=tuple(feature_columns) + ("delta_t_seconds_from_current",),
        max_len=max_len,
        max_history_seconds=max_history_seconds,
    )


def fit_sequence_normalizer(store: SequenceStore, sample_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = store.sequences[sample_ids]
    mask = store.padding_mask[sample_ids]
    valid = raw[~mask]
    mean = np.nanmean(valid, axis=0)
    scale = np.nanstd(valid, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0).astype(np.float32)
    return mean, scale


def sequence_arrays(store: SequenceStore, sample_ids: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = store.sequences[sample_ids]
    mask = store.padding_mask[sample_ids]
    normalized = np.zeros_like(raw, dtype=np.float32)
    normalized[~mask] = (raw[~mask] - mean) / scale
    return normalized, mask.copy()


def make_loader(
    store: SequenceStore,
    frame: pd.DataFrame,
    mean: np.ndarray,
    scale: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    sample_ids = frame["sample_id"].to_numpy(dtype=int)
    x, mask = sequence_arrays(store, sample_ids, mean, scale)
    y = frame[FUTURE_TARGET_COLUMN].to_numpy(dtype=np.float32)
    dataset = TensorDataset(
        torch.from_numpy(x),
        torch.from_numpy(mask),
        torch.from_numpy(y),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def predict_transformer(
    model: nn.Module,
    store: SequenceStore,
    frame: pd.DataFrame,
    mean: np.ndarray,
    scale: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    loader = make_loader(store, frame, mean, scale, batch_size=batch_size, shuffle=False, seed=0)
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, mask, _ in loader:
            x = x.to(device)
            mask = mask.to(device)
            y_pred = model(x, mask).detach().cpu().numpy()
            predictions.append(y_pred)
    return np.clip(np.concatenate(predictions), 0.0, 1.0)


def train_transformer(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    store: SequenceStore,
    args: argparse.Namespace,
    horizon: int,
    seed: int,
    max_epochs: int | None = None,
) -> tuple[np.ndarray, dict[str, Any], pd.DataFrame]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_part, val_part = chronological_train_val_split(train_frame, args.validation_fraction)
    train_ids = train_part["sample_id"].to_numpy(dtype=int)
    mean, scale = fit_sequence_normalizer(store, train_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalTransformerRegressor(
        input_dim=len(store.feature_names),
        max_len=store.max_len,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    effective_epochs = int(max_epochs if max_epochs is not None else args.max_epochs)
    train_loader = make_loader(store, train_part, mean, scale, args.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(store, val_part, mean, scale, args.batch_size, shuffle=False, seed=seed)
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    patience_count = 0
    log_rows: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, effective_epochs + 1):
        model.train()
        train_losses: list[float] = []
        for x, mask, y in train_loader:
            x = x.to(device)
            mask = mask.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            y_pred = model(x, mask)
            loss = loss_fn(y_pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for x, mask, y in val_loader:
                x = x.to(device)
                mask = mask.to(device)
                y = y.to(device)
                y_pred = model(x, mask)
                val_losses.append(float(loss_fn(y_pred, y).detach().cpu()))
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss = float(np.mean(val_losses)) if val_losses else train_loss
        improved = val_loss < best_val - 1e-6
        if improved:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_count = 0
        else:
            patience_count += 1
        log_rows.append(
            {
                "horizon_seconds": horizon,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
                "early_stopped": False,
            }
        )
        if patience_count >= args.early_stopping_patience:
            log_rows[-1]["early_stopped"] = True
            break
    model.load_state_dict(best_state)
    y_test = predict_transformer(model, store, test_frame, mean, scale, args.batch_size, device)
    info = {
        "model_name": "temporal_transformer",
        "target": "future_target",
        "sequence_features": list(store.feature_names),
        "max_sequence_length": store.max_len,
        "max_history_seconds": store.max_history_seconds,
        "train_rows": int(len(train_part)),
        "validation_rows": int(len(val_part)),
        "test_rows": int(len(test_frame)),
        "device": str(device),
        "epochs_run": int(len(log_rows)),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "elapsed_seconds": float(time.time() - started),
        "normalization_mean": dict(zip(store.feature_names, mean.astype(float).tolist(), strict=True)),
        "normalization_scale": dict(zip(store.feature_names, scale.astype(float).tolist(), strict=True)),
    }
    return y_test, info, pd.DataFrame(log_rows)


def add_strata(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["cci_bin"] = pd.cut(result["cci"], bins=CCI_BINS, labels=CCI_LABELS, include_lowest=True, right=True)
    result["speed_bin_kmh"] = pd.cut(result["speed_kmh"], bins=SPEED_BINS, labels=SPEED_LABELS, include_lowest=True, right=True)
    timestamps = pd.Series(pd.to_datetime(result["timestamp"]).rank(method="dense"), index=result.index)
    try:
        result["test_time_block"] = pd.qcut(
            timestamps.rank(method="first"),
            q=3,
            labels=("early_test", "mid_test", "late_test"),
        )
    except ValueError:
        result["test_time_block"] = "all_test"
    return result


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


def sequence_coverage(store: SequenceStore, frame: pd.DataFrame, split: str, horizon: int | None) -> pd.DataFrame:
    lengths = store.lengths[frame["sample_id"].to_numpy(dtype=int)]
    rows = int(len(lengths))
    return pd.DataFrame(
        [
            {
                "split": split,
                "horizon_seconds": horizon,
                "rows": rows,
                "rows_with_past": int((lengths > 1).sum()),
                "past_share": float((lengths > 1).mean()) if rows else float("nan"),
                "mean_sequence_length": float(np.mean(lengths)) if rows else float("nan"),
                "median_sequence_length": float(np.median(lengths)) if rows else float("nan"),
                "p10_sequence_length": float(np.quantile(lengths, 0.1)) if rows else float("nan"),
                "max_sequence_length": int(np.max(lengths)) if rows else 0,
            }
        ]
    )


def base_prediction_frame(test_h: pd.DataFrame) -> pd.DataFrame:
    columns = list(
        dict.fromkeys(
            list(METADATA_COLUMNS)
            + ["sample_id"]
            + [TARGET_COLUMN, RANKING_TARGET_COLUMN, FUTURE_TARGET_COLUMN, FUTURE_THROUGHPUT_COLUMN]
            + list(FULL_FEATURES)
            + list(ANALYSIS_COLUMNS)
            + list(TEMPORAL_ALL_FEATURES)
            + ["hist_target_mean_30s", "hist_target_mean_60s"]
        )
    )
    return test_h.loc[:, [column for column in columns if column in test_h.columns]].copy()


def evaluate_horizon(
    train: pd.DataFrame,
    test: pd.DataFrame,
    store: SequenceStore,
    horizon: int,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train_h = rows_for_horizon(train, horizon)
    test_h = rows_for_horizon(test, horizon)
    if train_h.empty or test_h.empty:
        raise ValueError(f"Horizon {horizon}s produced an empty train or test partition.")
    predictions = base_prediction_frame(test_h)
    add_rule_scores(train_h, predictions)
    model_metadata, model_details = fit_temporal_models(train_h, test_h, predictions, args.seed)
    y_transformer, transformer_info, train_log = train_transformer(
        train_frame=train_h,
        test_frame=test_h,
        store=store,
        args=args,
        horizon=horizon,
        seed=args.seed + horizon,
    )
    predictions[TRANSFORMER_RUN] = y_transformer
    rule_metadata = [
        {
            "run": run,
            "model_name": "rule",
            "features": "",
            "temporal_mode": "history_rule" if run.startswith("hist_") else "none",
        }
        for run in RULE_RUNS
    ]
    transformer_metadata = [
        {
            "run": TRANSFORMER_RUN,
            "model_name": "transformer",
            "features": ",".join(SEQUENCE_FEATURES),
            "temporal_mode": "sequence_transformer",
        }
    ]
    metadata_rows = rule_metadata + model_metadata + transformer_metadata
    predictions = add_strata(predictions)
    predictions["horizon_seconds"] = horizon
    metrics, point_metrics = evaluate_prediction_columns(predictions, horizon, metadata_rows)
    prediction_columns = tuple(str(row["run"]) for row in metadata_rows)
    bootstrap_ci = fast_bootstrap_confidence_intervals(
        predictions=predictions,
        horizon=horizon,
        prediction_columns=prediction_columns,
        point_metrics=point_metrics,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
    )
    paired_delta = paired_delta_confidence_intervals(
        predictions=predictions,
        prediction_columns=prediction_columns,
        point_metrics=point_metrics,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
        horizon=horizon,
    )
    strata = stratified_metrics(predictions, horizon, metadata_rows) if horizon == PRIMARY_HORIZON else pd.DataFrame()
    coverage = pd.concat(
        [
            sequence_coverage(store, train_h, "train", horizon),
            sequence_coverage(store, test_h, "test", horizon),
        ],
        ignore_index=True,
    )
    details = {
        "horizon_seconds": horizon,
        "train_rows_with_future_label": int(len(train_h)),
        "test_rows_with_future_label": int(len(test_h)),
        "models": {**model_details, TRANSFORMER_RUN: transformer_info},
    }
    return predictions, metrics, bootstrap_ci, paired_delta, strata, coverage, train_log, details


def channel_holdout_analysis(
    df: pd.DataFrame,
    store: SequenceStore,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    logs: list[pd.DataFrame] = []
    top_channels = tuple(df["channel_id"].astype(str).value_counts().head(args.channel_holdout_top_n).index.tolist())
    frame_with_future = add_future_labels(df, (PRIMARY_HORIZON,))
    frame_h = rows_for_horizon(frame_with_future, PRIMARY_HORIZON)
    for channel_id in top_channels:
        test_h = frame_h[frame_h["channel_id"].astype(str) == channel_id].copy()
        train_h = frame_h[frame_h["channel_id"].astype(str) != channel_id].copy()
        if len(test_h) < args.min_channel_holdout_rows or len(train_h) < args.min_channel_holdout_rows:
            continue
        predictions = base_prediction_frame(test_h)
        add_rule_scores(train_h, predictions)
        fit_temporal_models(train_h, test_h, predictions, args.seed)
        y_transformer, info, train_log = train_transformer(
            train_frame=train_h,
            test_frame=test_h,
            store=store,
            args=args,
            horizon=PRIMARY_HORIZON,
            seed=args.seed + abs(hash(channel_id)) % 10000,
            max_epochs=args.channel_holdout_max_epochs,
        )
        train_log.insert(0, "holdout_channel_id", channel_id)
        logs.append(train_log)
        predictions[TRANSFORMER_RUN] = y_transformer
        runs = (
            "hist_target_mean_30s_fallback",
            "ridge_temporal_30s",
            "ridge_temporal_all",
            TRANSFORMER_RUN,
        )
        metrics_by_run: dict[str, dict[str, Any]] = {}
        for run in runs:
            metrics = evaluate_future_predictions(predictions, run)
            metrics_by_run[run] = metrics
            rows.append(
                {
                    "horizon_seconds": PRIMARY_HORIZON,
                    "holdout_channel_id": channel_id,
                    "test_rows": int(len(test_h)),
                    "train_rows": int(len(train_h)),
                    "run": run,
                    "is_delta": False,
                    **metrics,
                    "transformer_epochs_run": info["epochs_run"] if run == TRANSFORMER_RUN else np.nan,
                    "transformer_best_val_loss": info["best_val_loss"] if run == TRANSFORMER_RUN else np.nan,
                }
            )
        for left, right in (
            (TRANSFORMER_RUN, "ridge_temporal_all"),
            (TRANSFORMER_RUN, "ridge_temporal_30s"),
            (TRANSFORMER_RUN, "hist_target_mean_30s_fallback"),
        ):
            rows.append(
                {
                    "horizon_seconds": PRIMARY_HORIZON,
                    "holdout_channel_id": channel_id,
                    "test_rows": int(len(test_h)),
                    "train_rows": int(len(train_h)),
                    "run": f"{left} - {right}",
                    "is_delta": True,
                    "mae": metrics_by_run[left]["mae"] - metrics_by_run[right]["mae"],
                    "spearman": metrics_by_run[left]["spearman"] - metrics_by_run[right]["spearman"],
                    "ranking_accuracy": metrics_by_run[left]["ranking_accuracy"] - metrics_by_run[right]["ranking_accuracy"],
                    "top1_gain_vs_random_mbps": metrics_by_run[left]["top1_gain_vs_random_mbps"] - metrics_by_run[right]["top1_gain_vs_random_mbps"],
                    "mean_regret_mbps": metrics_by_run[left]["mean_regret_mbps"] - metrics_by_run[right]["mean_regret_mbps"],
                }
            )
    log_table = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame()
    return pd.DataFrame(rows), log_table


def build_paper_table(metrics: pd.DataFrame, delta_ci: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    primary = metrics[metrics["horizon_seconds"] == PRIMARY_HORIZON].copy()
    top1_delta = delta_ci[(delta_ci["horizon_seconds"] == PRIMARY_HORIZON) & (delta_ci["metric"] == "top1_gain_vs_random_mbps")]
    delta_by_left_right = {(row["left_run"], row["right_run"]): row for _, row in top1_delta.iterrows()}
    for run in PREDICTION_RUNS:
        if run not in set(primary["run"]):
            continue
        row = primary[primary["run"] == run].iloc[0]
        reference = ""
        if run == TRANSFORMER_RUN:
            reference = "ridge_temporal_all"
        elif run == "ridge_temporal_all":
            reference = "ridge_snr_bw_cci_interactions"
        delta_row = delta_by_left_right.get((run, reference)) if reference else None
        rows.append(
            {
                "horizon_seconds": PRIMARY_HORIZON,
                "run": run,
                "reference": reference,
                "temporal_mode": row["temporal_mode"],
                "mae": float(row["mae"]),
                "spearman": float(row["spearman"]),
                "ranking_accuracy": float(row["ranking_accuracy"]),
                "top1_gain_vs_random_mbps": float(row["top1_gain_vs_random_mbps"]),
                "mean_regret_mbps": float(row["mean_regret_mbps"]),
                "top1_delta_vs_reference_mbps": float(delta_row["point_delta_left_minus_right"]) if delta_row is not None else float("nan"),
                "top1_delta_ci_low": float(delta_row["ci_low"]) if delta_row is not None else float("nan"),
                "top1_delta_ci_high": float(delta_row["ci_high"]) if delta_row is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, int(args.torch_threads)))
    paths = make_paths(args)
    for path in (
        paths.config_path,
        paths.metrics_json_path,
        paths.predictions_path,
        paths.metrics_table_path,
        paths.bootstrap_ci_table_path,
        paths.paired_delta_ci_table_path,
        paths.stratified_metrics_table_path,
        paths.sequence_coverage_table_path,
        paths.channel_holdout_table_path,
        paths.training_log_table_path,
        paths.paper_table_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    horizons = tuple(sorted({int(value) for value in args.horizons}))
    if PRIMARY_HORIZON not in horizons:
        raise ValueError(f"The primary horizon {PRIMARY_HORIZON}s must be included in --horizons.")

    df = load_samples(paths.input_path)
    df = df.copy()
    df["sample_id"] = np.arange(len(df), dtype=int)
    df = add_temporal_history_features(df)
    store = build_sequence_store(
        df=df,
        feature_columns=("snr_db", "bandwidth_mhz", "cci", RANKING_TARGET_COLUMN, TARGET_COLUMN, "speed_kmh"),
        max_history_seconds=args.max_history_seconds,
        max_len=args.max_sequence_length,
    )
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
    all_delta: list[pd.DataFrame] = []
    all_strata: list[pd.DataFrame] = []
    all_coverage: list[pd.DataFrame] = [sequence_coverage(store, df, "all", None)]
    all_logs: list[pd.DataFrame] = []
    horizon_details: list[dict[str, Any]] = []
    for horizon in horizons:
        predictions, metrics, bootstrap_ci, paired_delta, strata, coverage, train_log, details = evaluate_horizon(
            train=train,
            test=test,
            store=store,
            horizon=horizon,
            args=args,
        )
        all_predictions.append(predictions)
        all_metrics.append(metrics)
        all_bootstrap.append(bootstrap_ci)
        all_delta.append(paired_delta)
        all_strata.append(strata)
        all_coverage.append(coverage)
        all_logs.append(train_log)
        horizon_details.append(details)

    predictions_table = pd.concat(all_predictions, ignore_index=True)
    metrics_table = pd.concat(all_metrics, ignore_index=True)
    bootstrap_ci = pd.concat(all_bootstrap, ignore_index=True)
    paired_delta_ci = pd.concat(all_delta, ignore_index=True)
    stratified_metrics_table = pd.concat(all_strata, ignore_index=True) if any(not item.empty for item in all_strata) else pd.DataFrame()
    coverage_table = pd.concat(all_coverage, ignore_index=True)
    training_log = pd.concat(all_logs, ignore_index=True) if all_logs else pd.DataFrame()
    channel_holdout, channel_logs = channel_holdout_analysis(df, store, args)
    if not channel_logs.empty:
        if "horizon_seconds" not in channel_logs.columns:
            channel_logs.insert(0, "horizon_seconds", PRIMARY_HORIZON)
        channel_logs.insert(1, "run_scope", "channel_holdout")
        training_log = pd.concat([training_log.assign(run_scope="main_split"), channel_logs], ignore_index=True, sort=False)
    else:
        training_log = training_log.assign(run_scope="main_split")
    paper_table = build_paper_table(metrics_table, paired_delta_ci)

    config = {
        "run_id": args.run_id,
        "seed": args.seed,
        "input_path": str(paths.input_path),
        "target_kind": "future_dqi_temporal_transformer_robustness",
        "future_label_policy": {
            "constructed_after_split": True,
            "horizons_seconds": list(horizons),
            "primary_horizon_seconds": PRIMARY_HORIZON,
            "match_keys": ["device", "channel_id", "timestamp + horizon_seconds"],
            "interpolation": "none",
        },
        "sequence_policy": {
            "features": list(store.feature_names),
            "group_keys": ["device", "channel_id"],
            "max_history_seconds": args.max_history_seconds,
            "max_sequence_length": args.max_sequence_length,
            "includes_current_timestep": True,
            "excludes_future_timestep": True,
            "padding": "left",
        },
        "transformer": {
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "early_stopping_patience": args.early_stopping_patience,
            "validation_fraction": args.validation_fraction,
            "torch_threads": args.torch_threads,
            "torch_version": torch.__version__,
        },
        "split": split_info,
        "baseline_runs": list(BASELINE_RUNS),
        "transformer_run": TRANSFORMER_RUN,
        "paired_comparisons": [{"left_run": left, "right_run": right} for left, right in PAIRED_COMPARISONS],
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resample_unit": "timestamp_group",
            "confidence_interval": "percentile 95%",
        },
        "channel_holdout": {
            "top_n": args.channel_holdout_top_n,
            "min_test_rows": args.min_channel_holdout_rows,
            "max_epochs": args.channel_holdout_max_epochs,
        },
        "horizon_details": horizon_details,
        "versions": {
            "python_packages": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
                "torch": torch.__version__,
            }
        },
    }
    metrics_json = {
        "config": config,
        "metrics": metrics_table.to_dict(orient="records"),
        "bootstrap_ci": bootstrap_ci.to_dict(orient="records"),
        "paired_delta_ci": paired_delta_ci.to_dict(orient="records"),
        "stratified_metrics": stratified_metrics_table.to_dict(orient="records"),
        "sequence_coverage": coverage_table.to_dict(orient="records"),
        "channel_holdout": channel_holdout.to_dict(orient="records"),
        "training_log": training_log.to_dict(orient="records"),
        "paper_table": paper_table.to_dict(orient="records"),
    }

    paths.config_path.write_text(json.dumps(to_jsonable(config), indent=2), encoding="utf-8")
    paths.metrics_json_path.write_text(json.dumps(to_jsonable(metrics_json), indent=2), encoding="utf-8")
    predictions_table.to_csv(paths.predictions_path, index=False)
    metrics_table.to_csv(paths.metrics_table_path, index=False)
    bootstrap_ci.to_csv(paths.bootstrap_ci_table_path, index=False)
    paired_delta_ci.to_csv(paths.paired_delta_ci_table_path, index=False)
    stratified_metrics_table.to_csv(paths.stratified_metrics_table_path, index=False)
    coverage_table.to_csv(paths.sequence_coverage_table_path, index=False)
    channel_holdout.to_csv(paths.channel_holdout_table_path, index=False)
    training_log.to_csv(paths.training_log_table_path, index=False)
    paper_table.to_csv(paths.paper_table_path, index=False)
    print(f"Wrote config: {paths.config_path}")
    print(f"Wrote metrics: {paths.metrics_json_path}")
    print(f"Wrote predictions: {paths.predictions_path}")
    print(f"Wrote metrics table: {paths.metrics_table_path}")
    print(f"Wrote paired delta CI table: {paths.paired_delta_ci_table_path}")
    print(f"Wrote stratified metrics table: {paths.stratified_metrics_table_path}")
    print(f"Wrote sequence coverage table: {paths.sequence_coverage_table_path}")
    print(f"Wrote channel holdout table: {paths.channel_holdout_table_path}")
    print(f"Wrote training log table: {paths.training_log_table_path}")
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

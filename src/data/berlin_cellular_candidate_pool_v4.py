"""Build trace-augmented multi-candidate pools for Berlin cellular DQI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.experiments.berlin_cellular_dqi_downlink import (
    FULL_FEATURES,
    RANDOM_SEED,
    RANKING_TARGET_COLUMN,
    TARGET_COLUMN,
    split_samples,
    to_jsonable,
)


RUN_ID = "berlin_cellular_candidate_pool_v4"
DEFAULT_INPUT = Path("data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet")
DEFAULT_OUTPUT = Path("data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4.parquet")
DEFAULT_SUMMARY = Path("data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4_summary.json")
DEFAULT_AUDIT = Path("reports/tables/berlin_cellular_candidate_pool_v4_audit.csv")
DEFAULT_GROUP_SIZES = Path("reports/tables/berlin_cellular_candidate_pool_v4_group_sizes.csv")
DEFAULT_AGE_TABLE = Path("reports/tables/berlin_cellular_candidate_pool_v4_candidate_age.csv")
DEFAULT_FUTURE_HORIZON_SECONDS = 3
DEFAULT_PRIMARY_WINDOW_SECONDS = 900
DEFAULT_PRIMARY_K = 10
WINDOW_AUDIT_SECONDS = (600, 900, 1800)
K_AUDIT_VALUES = (5, 10, 15)

BASE_COLUMNS = [
    "timestamp",
    "dataset",
    "scenario",
    "device",
    "link_id",
    "channel_id",
    "snr_db",
    "rss_dbm",
    "bandwidth_mhz",
    "cci",
    "throughput_mbps",
    "target_value",
    "speed_kmh",
    "doppler_shift_hz",
    "PCell_Cell_ID",
    "PCell_Downlink_frequency",
    "PCell_Downlink_Num_RBs",
    "PCell_Downlink_TB_Size",
    "PCell_Downlink_Average_MCS",
]

OUTPUT_COLUMNS = [
    "candidate_group_id",
    "pool_mode",
    "split",
    "window_seconds",
    "candidate_k",
    "group_observed_unique_channels",
    "candidate_rank_recency",
    "anchor_sample_id",
    "anchor_timestamp",
    "anchor_device",
    "anchor_channel_id",
    "candidate_sample_id",
    "candidate_timestamp",
    "candidate_age_sec",
    "candidate_source_device",
    "candidate_source_mode",
    "dataset",
    "scenario",
    "device",
    "link_id",
    "channel_id",
    "PCell_Cell_ID",
    "PCell_Downlink_frequency",
    "PCell_Downlink_Num_RBs",
    "PCell_Downlink_TB_Size",
    "PCell_Downlink_Average_MCS",
    "snr_db",
    "rss_dbm",
    "bandwidth_mhz",
    "cci",
    "speed_kmh",
    "doppler_shift_hz",
    "target_value",
    "throughput_mbps",
    "future_target_value_3s",
    "future_throughput_mbps_3s",
    "label_source",
    "future_label_source",
    "candidate_pool_note",
]


@dataclass(frozen=True)
class BuildConfig:
    input_path: Path
    output_path: Path
    summary_path: Path
    audit_path: Path
    group_size_path: Path
    age_table_path: Path
    seed: int
    holdout_device: str
    min_holdout_rows: int
    min_ranking_groups: int
    primary_window_seconds: int
    primary_k: int
    future_horizon_seconds: int
    include_fleet_window: bool
    audit_fleet_window: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--group-sizes", type=Path, default=DEFAULT_GROUP_SIZES)
    parser.add_argument("--candidate-age", type=Path, default=DEFAULT_AGE_TABLE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--holdout-device", default="pc4")
    parser.add_argument("--min-holdout-rows", type=int, default=1000)
    parser.add_argument("--min-ranking-groups", type=int, default=100)
    parser.add_argument("--primary-window-seconds", type=int, default=DEFAULT_PRIMARY_WINDOW_SECONDS)
    parser.add_argument("--primary-k", type=int, default=DEFAULT_PRIMARY_K)
    parser.add_argument("--future-horizon-seconds", type=int, default=DEFAULT_FUTURE_HORIZON_SECONDS)
    parser.add_argument(
        "--include-fleet-window",
        action="store_true",
        help="Also materialize fleet-window candidate rows. Disabled by default because it is slower.",
    )
    parser.add_argument(
        "--audit-fleet-window",
        action="store_true",
        help="Also audit fleet-window availability. Disabled by default because it is slower.",
    )
    return parser.parse_args()


def load_base_samples(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input sample table: {path}")
    df = pd.read_parquet(path, columns=BASE_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.dropna(subset=["timestamp", "device", "channel_id", *FULL_FEATURES, TARGET_COLUMN, RANKING_TARGET_COLUMN]).copy()
    df = df[df[TARGET_COLUMN].between(0.0, 1.0, inclusive="both")].copy()
    df = df[df[RANKING_TARGET_COLUMN] >= 0.0].copy()
    df = df.sort_values(["timestamp", "device", "channel_id"]).reset_index(drop=True)
    df["sample_id"] = np.arange(len(df), dtype=np.int64)
    return df


def add_future_labels(frame: pd.DataFrame, horizon_seconds: int) -> pd.DataFrame:
    future = frame[["device", "channel_id", "timestamp", TARGET_COLUMN, RANKING_TARGET_COLUMN]].copy()
    future["timestamp"] = future["timestamp"] - pd.Timedelta(seconds=horizon_seconds)
    future = future.rename(
        columns={
            TARGET_COLUMN: f"future_target_value_{horizon_seconds}s",
            RANKING_TARGET_COLUMN: f"future_throughput_mbps_{horizon_seconds}s",
        }
    )
    return frame.merge(future, on=["device", "channel_id", "timestamp"], how="left")


def split_and_label(df: pd.DataFrame, config: BuildConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train, test, split_info = split_samples(
        df,
        holdout_device=config.holdout_device,
        min_holdout_rows=config.min_holdout_rows,
        min_ranking_groups=config.min_ranking_groups,
    )
    train = add_future_labels(train, config.future_horizon_seconds)
    test = add_future_labels(test, config.future_horizon_seconds)
    train["split"] = "train"
    test["split"] = "test"
    return train, test, split_info


def selected_recent_unique_channels(history: pd.DataFrame, k: int) -> pd.DataFrame:
    if history.empty:
        return history
    ordered = history.sort_values(["timestamp", "sample_id"], ascending=[False, False])
    return ordered.drop_duplicates("channel_id", keep="first").head(k).copy()


def timestamp_ns_array(frame: pd.DataFrame) -> np.ndarray:
    return frame["timestamp"].map(lambda value: int(value.value)).to_numpy(dtype=np.int64)


def row_to_candidate(
    *,
    candidate_group_id: str,
    pool_mode: str,
    split_name: str,
    window_seconds: int,
    candidate_k: int,
    group_observed_unique_channels: int,
    candidate_rank: int,
    anchor: pd.Series,
    candidate: pd.Series,
    note: str,
    horizon_seconds: int,
) -> dict[str, Any]:
    future_target_col = f"future_target_value_{horizon_seconds}s"
    future_throughput_col = f"future_throughput_mbps_{horizon_seconds}s"
    candidate_age = (anchor["timestamp"] - candidate["timestamp"]).total_seconds()
    return {
        "candidate_group_id": candidate_group_id,
        "pool_mode": pool_mode,
        "split": split_name,
        "window_seconds": window_seconds,
        "candidate_k": candidate_k,
        "group_observed_unique_channels": group_observed_unique_channels,
        "candidate_rank_recency": candidate_rank,
        "anchor_sample_id": int(anchor["sample_id"]) if pd.notna(anchor["sample_id"]) else -1,
        "anchor_timestamp": anchor["timestamp"],
        "anchor_device": str(anchor["device"]),
        "anchor_channel_id": str(anchor["channel_id"]),
        "candidate_sample_id": int(candidate["sample_id"]),
        "candidate_timestamp": candidate["timestamp"],
        "candidate_age_sec": float(candidate_age),
        "candidate_source_device": str(candidate["device"]),
        "candidate_source_mode": pool_mode,
        "dataset": candidate.get("dataset", "berlin_v2x"),
        "scenario": candidate["scenario"],
        "device": str(candidate["device"]),
        "link_id": candidate["link_id"],
        "channel_id": candidate["channel_id"],
        "PCell_Cell_ID": candidate["PCell_Cell_ID"],
        "PCell_Downlink_frequency": candidate["PCell_Downlink_frequency"],
        "PCell_Downlink_Num_RBs": candidate["PCell_Downlink_Num_RBs"],
        "PCell_Downlink_TB_Size": candidate["PCell_Downlink_TB_Size"],
        "PCell_Downlink_Average_MCS": candidate["PCell_Downlink_Average_MCS"],
        "snr_db": candidate["snr_db"],
        "rss_dbm": candidate["rss_dbm"],
        "bandwidth_mhz": candidate["bandwidth_mhz"],
        "cci": candidate["cci"],
        "speed_kmh": candidate["speed_kmh"],
        "doppler_shift_hz": candidate["doppler_shift_hz"],
        "target_value": candidate[TARGET_COLUMN],
        "throughput_mbps": candidate[RANKING_TARGET_COLUMN],
        "future_target_value_3s": candidate[future_target_col],
        "future_throughput_mbps_3s": candidate[future_throughput_col],
        "label_source": "observed",
        "future_label_source": "observed_exact_same_device_channel_plus_3s" if pd.notna(candidate[future_target_col]) else "missing",
        "candidate_pool_note": note,
    }


def build_exact_timestamp_pool(frame: pd.DataFrame, split_name: str, horizon_seconds: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group_index, (_, group) in enumerate(frame.groupby("timestamp", sort=True)):
        group = group.sort_values(["device", "channel_id", "sample_id"]).copy()
        observed_unique = int(group["channel_id"].nunique(dropna=True))
        anchor = group.iloc[0]
        group_id = f"exact_timestamp|{split_name}|{group_index}"
        for rank, (_, candidate) in enumerate(group.iterrows(), start=1):
            rows.append(
                row_to_candidate(
                    candidate_group_id=group_id,
                    pool_mode="exact_timestamp",
                    split_name=split_name,
                    window_seconds=0,
                    candidate_k=len(group),
                    group_observed_unique_channels=observed_unique,
                    candidate_rank=rank,
                    anchor=anchor,
                    candidate=candidate,
                    note="Strict same-timestamp observed PCell group. This is not same-device multi-cell sensing.",
                    horizon_seconds=horizon_seconds,
                )
            )
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def build_window_pool(
    frame: pd.DataFrame,
    split_name: str,
    mode: str,
    window_seconds: int,
    k: int,
    horizon_seconds: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if mode == "same_device_window":
        iterable = [(device, group.sort_values("timestamp").reset_index(drop=True)) for device, group in frame.groupby("device", sort=True)]
        for _, group in iterable:
            timestamps = timestamp_ns_array(group)
            for anchor_position, anchor in group.iterrows():
                start_time = anchor["timestamp"] - pd.Timedelta(seconds=window_seconds)
                start = int(np.searchsorted(timestamps, int(start_time.value), side="left"))
                history = group.iloc[start : anchor_position + 1]
                candidates = selected_recent_unique_channels(history, k)
                if candidates["channel_id"].nunique(dropna=True) < k:
                    continue
                group_id = f"{mode}|{split_name}|W{window_seconds}|K{k}|anchor{int(anchor['sample_id'])}"
                for rank, (_, candidate) in enumerate(candidates.iterrows(), start=1):
                    rows.append(
                        row_to_candidate(
                            candidate_group_id=group_id,
                            pool_mode=mode,
                            split_name=split_name,
                            window_seconds=window_seconds,
                            candidate_k=k,
                            group_observed_unique_channels=int(history["channel_id"].nunique(dropna=True)),
                            candidate_rank=rank,
                            anchor=anchor,
                            candidate=candidate,
                            note="Route-window same-device candidate pool from recent observed PCell reports.",
                            horizon_seconds=horizon_seconds,
                        )
                    )
    elif mode == "fleet_window":
        group = frame.sort_values("timestamp").reset_index(drop=True)
        timestamps = timestamp_ns_array(group)
        for anchor_position, anchor in group.iterrows():
            start_time = anchor["timestamp"] - pd.Timedelta(seconds=window_seconds)
            start = int(np.searchsorted(timestamps, int(start_time.value), side="left"))
            end = int(np.searchsorted(timestamps, int(anchor["timestamp"].value), side="right"))
            history = group.iloc[start:end]
            candidates = selected_recent_unique_channels(history, k)
            if candidates["channel_id"].nunique(dropna=True) < k:
                continue
            group_id = f"{mode}|{split_name}|W{window_seconds}|K{k}|anchor{int(anchor['sample_id'])}"
            for rank, (_, candidate) in enumerate(candidates.iterrows(), start=1):
                rows.append(
                    row_to_candidate(
                        candidate_group_id=group_id,
                        pool_mode=mode,
                        split_name=split_name,
                        window_seconds=window_seconds,
                        candidate_k=k,
                        group_observed_unique_channels=int(history["channel_id"].nunique(dropna=True)),
                        candidate_rank=rank,
                        anchor=anchor,
                        candidate=candidate,
                        note="Network-side fleet-reported candidate pool from recent observed PCell reports.",
                        horizon_seconds=horizon_seconds,
                    )
                )
    else:
        raise ValueError(f"Unknown pool mode: {mode}")
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def audit_window_availability(frame: pd.DataFrame, split_name: str, mode: str, window_seconds: int) -> pd.DataFrame:
    counts: list[int] = []
    if mode == "same_device_window":
        groups = [group.sort_values("timestamp").reset_index(drop=True) for _, group in frame.groupby("device", sort=True)]
        for group in groups:
            timestamps = timestamp_ns_array(group)
            for anchor_position, anchor in group.iterrows():
                start_time = anchor["timestamp"] - pd.Timedelta(seconds=window_seconds)
                start = int(np.searchsorted(timestamps, int(start_time.value), side="left"))
                history = group.iloc[start : anchor_position + 1]
                counts.append(int(history["channel_id"].nunique(dropna=True)))
    elif mode == "fleet_window":
        group = frame.sort_values("timestamp").reset_index(drop=True)
        timestamps = timestamp_ns_array(group)
        for _, anchor in group.iterrows():
            start_time = anchor["timestamp"] - pd.Timedelta(seconds=window_seconds)
            start = int(np.searchsorted(timestamps, int(start_time.value), side="left"))
            end = int(np.searchsorted(timestamps, int(anchor["timestamp"].value), side="right"))
            history = group.iloc[start:end]
            counts.append(int(history["channel_id"].nunique(dropna=True)))
    else:
        raise ValueError(f"Unknown pool mode: {mode}")

    series = pd.Series(counts, dtype=float)
    rows = []
    for k in K_AUDIT_VALUES:
        rows.append(
            {
                "pool_mode": mode,
                "split": split_name,
                "window_seconds": window_seconds,
                "candidate_k": k,
                "anchor_rows": int(len(series)),
                "eligible_anchor_rows": int((series >= k).sum()),
                "eligible_share": float((series >= k).mean()) if len(series) else float("nan"),
                "unique_channels_min": float(series.min()) if len(series) else float("nan"),
                "unique_channels_mean": float(series.mean()) if len(series) else float("nan"),
                "unique_channels_median": float(series.median()) if len(series) else float("nan"),
                "unique_channels_p90": float(series.quantile(0.9)) if len(series) else float("nan"),
                "unique_channels_max": float(series.max()) if len(series) else float("nan"),
                "generated_in_v4": bool(window_seconds == DEFAULT_PRIMARY_WINDOW_SECONDS and k == DEFAULT_PRIMARY_K),
            }
        )
    return pd.DataFrame(rows)


def generated_pool_audit(pool: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (pool_mode, split_name, window_seconds, candidate_k), frame in pool.groupby(
        ["pool_mode", "split", "window_seconds", "candidate_k"], dropna=False
    ):
        group_sizes = frame.groupby("candidate_group_id").size()
        age = frame["candidate_age_sec"].astype(float)
        future_available = frame["future_target_value_3s"].notna()
        rows.append(
            {
                "pool_mode": pool_mode,
                "split": split_name,
                "window_seconds": int(window_seconds),
                "candidate_k": int(candidate_k),
                "generated_rows": int(len(frame)),
                "generated_groups": int(len(group_sizes)),
                "group_size_min": int(group_sizes.min()),
                "group_size_mean": float(group_sizes.mean()),
                "group_size_median": float(group_sizes.median()),
                "group_size_max": int(group_sizes.max()),
                "candidate_age_sec_mean": float(age.mean()),
                "candidate_age_sec_median": float(age.median()),
                "candidate_age_sec_p90": float(age.quantile(0.9)),
                "candidate_age_sec_max": float(age.max()),
                "future_label_rows": int(future_available.sum()),
                "future_label_share": float(future_available.mean()),
            }
        )
    return pd.DataFrame(rows)


def group_size_table(pool: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = pool.groupby(["pool_mode", "split", "window_seconds", "candidate_k", "candidate_group_id"], dropna=False).size()
    for (pool_mode, split_name, window_seconds, candidate_k), sizes in grouped.groupby(level=[0, 1, 2, 3]):
        size_values = sizes.to_numpy(dtype=int)
        for size in sorted(np.unique(size_values)):
            count = int((size_values == size).sum())
            rows.append(
                {
                    "pool_mode": pool_mode,
                    "split": split_name,
                    "window_seconds": int(window_seconds),
                    "candidate_k": int(candidate_k),
                    "group_size": int(size),
                    "groups": count,
                    "share": float(count / len(size_values)) if len(size_values) else float("nan"),
                    "total_groups": int(len(size_values)),
                }
            )
    return pd.DataFrame(rows)


def candidate_age_table(pool: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bins = [-0.001, 0, 60, 300, 600, 900, 1800, float("inf")]
    labels = ["0", "0-60", "60-300", "300-600", "600-900", "900-1800", ">1800"]
    frame = pool.copy()
    frame["candidate_age_bin_sec"] = pd.cut(frame["candidate_age_sec"], bins=bins, labels=labels, right=True)
    for (pool_mode, split_name, window_seconds, candidate_k, age_bin), group in frame.groupby(
        ["pool_mode", "split", "window_seconds", "candidate_k", "candidate_age_bin_sec"], observed=False
    ):
        total = len(frame[
            (frame["pool_mode"] == pool_mode)
            & (frame["split"] == split_name)
            & (frame["window_seconds"] == window_seconds)
            & (frame["candidate_k"] == candidate_k)
        ])
        rows.append(
            {
                "pool_mode": pool_mode,
                "split": split_name,
                "window_seconds": int(window_seconds),
                "candidate_k": int(candidate_k),
                "candidate_age_bin_sec": str(age_bin),
                "rows": int(len(group)),
                "share": float(len(group) / total) if total else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def build_candidate_pool(config: BuildConfig) -> dict[str, Any]:
    np.random.seed(config.seed)
    df = load_base_samples(config.input_path)
    train, test, split_info = split_and_label(df, config)

    parts = [
        build_exact_timestamp_pool(train, "train", config.future_horizon_seconds),
        build_exact_timestamp_pool(test, "test", config.future_horizon_seconds),
        build_window_pool(
            train,
            "train",
            "same_device_window",
            config.primary_window_seconds,
            config.primary_k,
            config.future_horizon_seconds,
        ),
        build_window_pool(
            test,
            "test",
            "same_device_window",
            config.primary_window_seconds,
            config.primary_k,
            config.future_horizon_seconds,
        ),
    ]
    if config.include_fleet_window:
        parts.extend(
            [
                build_window_pool(
                    train,
                    "train",
                    "fleet_window",
                    config.primary_window_seconds,
                    config.primary_k,
                    config.future_horizon_seconds,
                ),
                build_window_pool(
                    test,
                    "test",
                    "fleet_window",
                    config.primary_window_seconds,
                    config.primary_k,
                    config.future_horizon_seconds,
                ),
            ]
        )
    pool = pd.concat([part for part in parts if not part.empty], ignore_index=True)
    pool = pool.sort_values(["pool_mode", "split", "candidate_group_id", "candidate_rank_recency"]).reset_index(drop=True)

    availability = []
    availability_modes = ["same_device_window"]
    if config.audit_fleet_window:
        availability_modes.append("fleet_window")
    for mode in availability_modes:
        for window_seconds in WINDOW_AUDIT_SECONDS:
            availability.append(audit_window_availability(train, "train", mode, window_seconds))
            availability.append(audit_window_availability(test, "test", mode, window_seconds))
    availability_table = pd.concat(availability, ignore_index=True)
    generated_audit = generated_pool_audit(pool)
    generated_audit["audit_type"] = "generated_pool"
    availability_table["audit_type"] = "availability_matrix"
    audit = pd.concat([generated_audit, availability_table], ignore_index=True, sort=False)
    group_sizes = group_size_table(pool)
    age_table = candidate_age_table(pool)

    for path in (config.output_path, config.summary_path, config.audit_path, config.group_size_path, config.age_table_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(config.output_path, index=False)
    audit.to_csv(config.audit_path, index=False)
    group_sizes.to_csv(config.group_size_path, index=False)
    age_table.to_csv(config.age_table_path, index=False)

    summary = {
        "run_id": RUN_ID,
        "input_path": str(config.input_path),
        "output_path": str(config.output_path),
        "seed": config.seed,
        "split": split_info,
        "construction_policy": {
            "label_source": "observed trace rows only",
            "future_label_horizon_seconds": config.future_horizon_seconds,
            "future_label_rule": "same device + channel_id at candidate_timestamp + horizon; no interpolation",
            "primary_window_seconds": config.primary_window_seconds,
            "primary_k": config.primary_k,
            "generated_pool_modes": ["exact_timestamp", "same_device_window"]
            + (["fleet_window"] if config.include_fleet_window else []),
            "availability_audit_modes": availability_modes,
            "leakage_guard": "candidate pools are built independently inside train and test splits",
            "main_limit": "window pools are trace-augmented candidate benchmarks, not true same-device simultaneous multi-cell observations",
        },
        "base_rows": len(df),
        "candidate_pool_rows": len(pool),
        "candidate_pool_groups": int(pool["candidate_group_id"].nunique()),
        "pool_modes": generated_audit.to_dict(orient="records"),
        "availability_matrix": availability_table.to_dict(orient="records"),
    }
    config.summary_path.write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    return {
        "summary": summary,
        "pool": pool,
        "audit": audit,
        "group_sizes": group_sizes,
        "candidate_age": age_table,
    }


def main() -> int:
    args = parse_args()
    config = BuildConfig(
        input_path=args.input,
        output_path=args.output,
        summary_path=args.summary,
        audit_path=args.audit,
        group_size_path=args.group_sizes,
        age_table_path=args.candidate_age,
        seed=args.seed,
        holdout_device=args.holdout_device,
        min_holdout_rows=args.min_holdout_rows,
        min_ranking_groups=args.min_ranking_groups,
        primary_window_seconds=args.primary_window_seconds,
        primary_k=args.primary_k,
        future_horizon_seconds=args.future_horizon_seconds,
        include_fleet_window=args.include_fleet_window,
        audit_fleet_window=args.audit_fleet_window,
    )
    result = build_candidate_pool(config)
    summary = result["summary"]
    print(f"Wrote candidate pool: {config.output_path} ({summary['candidate_pool_rows']} rows)")
    print(f"Wrote summary: {config.summary_path}")
    print(f"Wrote audit table: {config.audit_path}")
    print(f"Wrote group-size table: {config.group_size_path}")
    print(f"Wrote candidate-age table: {config.age_table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create trace-derived high-speed counterfactual samples for Berlin V2X.

The output is a stress-test dataset, not a measured high-speed trace. It keeps
measured radio features from Berlin V2X and changes only the mobility-derived
Doppler CCI plus a transparent counterfactual target penalty.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.berlin_v2x import CARRIER_FREQ_HZ, DOPPLER_REF_HZ, LIGHT_SPEED_MS


DEFAULT_SPEED_BINS: tuple[tuple[str, float, float], ...] = (
    ("30-60", 30.0, 60.0),
    ("60-90", 60.0, 90.0),
    ("90-120", 90.0, 120.0),
)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def speed_bin_counts(frame: pd.DataFrame) -> dict[str, int]:
    bins = [0.0, 5.0, 30.0, 60.0, 90.0, 120.0, float("inf")]
    labels = ["0-5", "5-30", "30-60", "60-90", "90-120", ">120"]
    counts = pd.cut(
        frame["relative_speed_kmh"],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True,
    ).value_counts(sort=False)
    return {str(index): int(value) for index, value in counts.items()}


def add_measured_provenance(frame: pd.DataFrame) -> pd.DataFrame:
    measured = frame.copy()
    measured["is_augmented"] = False
    measured["target_is_measured"] = True
    measured["augmentation_kind"] = "measured"
    measured["augmentation_speed_bin"] = "measured"
    measured["base_row_id"] = measured.index.astype(int)
    measured["base_timestamp"] = measured["timestamp"]
    measured["base_relative_speed_kmh"] = measured["relative_speed_kmh"]
    measured["base_cci"] = measured["cci"]
    measured["base_target_value"] = measured["target_value"]
    measured["target_adjustment_factor"] = 1.0
    return measured


def build_augmented_samples(
    measured: pd.DataFrame,
    per_bin: int,
    seed: int,
    penalty_alpha: float,
    speed_bins: tuple[tuple[str, float, float], ...] = DEFAULT_SPEED_BINS,
) -> pd.DataFrame:
    """Generate high-speed counterfactual rows from measured Berlin V2X rows."""

    if per_bin <= 0:
        raise ValueError("per_bin must be positive.")
    if penalty_alpha <= 0:
        raise ValueError("penalty_alpha must be positive.")

    required = [
        "timestamp",
        "target_value",
        "packet_success",
        "relative_speed_kmh",
        "cci",
        "snr_db",
        "rss_dbm",
        "resource_proxy",
    ]
    missing = sorted(set(required) - set(measured.columns))
    if missing:
        raise ValueError(f"Missing required processed columns: {missing}")

    candidates = measured.dropna(subset=required).copy()
    if candidates.empty:
        raise ValueError("No complete measured rows are available for augmentation.")

    rng = np.random.default_rng(seed)
    augmented_frames: list[pd.DataFrame] = []
    max_timestamp = candidates["timestamp"].max()
    timestamp_cursor = max_timestamp + pd.Timedelta(seconds=1)

    for bin_label, low_kmh, high_kmh in speed_bins:
        sampled_positions = rng.integers(0, len(candidates), size=per_bin)
        sampled = candidates.iloc[sampled_positions].copy().reset_index(drop=False).rename(columns={"index": "base_row_id"})
        generated_speed_kmh = rng.uniform(low_kmh, high_kmh, size=per_bin)
        generated_speed_ms = generated_speed_kmh / 3.6
        generated_doppler_hz = generated_speed_ms * CARRIER_FREQ_HZ / LIGHT_SPEED_MS
        generated_cci = np.clip(1.0 - np.abs(generated_doppler_hz) / DOPPLER_REF_HZ, 0.0, 1.0)
        base_cci = sampled["cci"].clip(lower=1e-6).to_numpy(dtype=float)
        target_adjustment = np.clip((generated_cci / base_cci) ** penalty_alpha, 0.0, 1.0)
        adjusted_target = np.clip(sampled["target_value"].to_numpy(dtype=float) * target_adjustment, 0.0, 1.0)

        augmented = sampled.copy()
        augmented["dataset"] = "berlin_v2x_high_speed_augmented"
        augmented["scenario"] = f"HS_AUG_{bin_label.replace('-', '_')}"
        augmented["channel_id"] = augmented["channel_id"].astype(str) + f":hsaug{bin_label.replace('-', '_')}"
        augmented["timestamp"] = pd.date_range(start=timestamp_cursor, periods=per_bin, freq="s")
        timestamp_cursor = augmented["timestamp"].max() + pd.Timedelta(seconds=1)
        augmented["is_augmented"] = True
        augmented["target_is_measured"] = False
        augmented["augmentation_kind"] = "speed_doppler_counterfactual"
        augmented["augmentation_speed_bin"] = bin_label
        augmented["base_timestamp"] = sampled["timestamp"]
        augmented["base_relative_speed_kmh"] = sampled["relative_speed_kmh"]
        augmented["base_cci"] = sampled["cci"]
        augmented["base_target_value"] = sampled["target_value"]
        augmented["target_adjustment_factor"] = target_adjustment
        augmented["relative_speed_kmh"] = generated_speed_kmh
        augmented["relative_speed_ms"] = generated_speed_ms
        augmented["doppler_shift_hz"] = generated_doppler_hz
        augmented["cci"] = generated_cci
        augmented["snr_stability_cci"] = np.nan
        augmented["target_kind"] = "counterfactual_packet_success"
        augmented["target_value"] = adjusted_target
        augmented["packet_success"] = adjusted_target
        augmented["packet_error_ratio_raw"] = 1.0 - adjusted_target
        augmented_frames.append(augmented)

    return pd.concat(augmented_frames, ignore_index=True)


def write_augmented_files(
    input_path: Path,
    augmented_output: Path,
    combined_output: Path,
    summary_path: Path,
    per_bin: int,
    seed: int,
    penalty_alpha: float,
) -> None:
    measured = pd.read_parquet(input_path)
    measured_with_provenance = add_measured_provenance(measured)
    augmented = build_augmented_samples(
        measured,
        per_bin=per_bin,
        seed=seed,
        penalty_alpha=penalty_alpha,
    )
    combined = pd.concat([measured_with_provenance, augmented], ignore_index=True)

    augmented_output.parent.mkdir(parents=True, exist_ok=True)
    combined_output.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    augmented.to_parquet(augmented_output, index=False)
    combined.to_parquet(combined_output, index=False)

    summary = {
        "input_path": str(input_path),
        "augmented_output": str(augmented_output),
        "combined_output": str(combined_output),
        "augmentation_kind": "speed_doppler_counterfactual",
        "method_note": (
            "Measured radio features are retained; relative speed, Doppler CCI, "
            "and a CCI-ratio packet-success counterfactual target are generated. "
            "Use this only for high-speed sensitivity/stress testing, not as "
            "measured validation evidence."
        ),
        "target_formula": "target_aug = target_measured * clip((cci_aug / cci_base) ** penalty_alpha, 0, 1)",
        "cci_formula": "cci_aug = clip(1 - abs((speed_kmh/3.6) * 5.9e9 / 3.0e8) / fd_ref, 0, 1)",
        "penalty_alpha": penalty_alpha,
        "seed": seed,
        "per_bin": per_bin,
        "speed_bins_kmh": [{"label": label, "low": low, "high": high} for label, low, high in DEFAULT_SPEED_BINS],
        "measured_rows": len(measured),
        "augmented_rows": len(augmented),
        "combined_rows": len(combined),
        "measured_speed_bin_counts": speed_bin_counts(measured),
        "augmented_speed_bin_counts": speed_bin_counts(augmented),
        "combined_speed_bin_counts": speed_bin_counts(combined),
        "augmented_target_summary": augmented["target_value"].describe().to_dict(),
        "augmented_cci_summary": augmented["cci"].describe().to_dict(),
    }
    summary_path.write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    print(f"Wrote augmented samples: {augmented_output}")
    print(f"Wrote combined samples: {combined_output}")
    print(f"Wrote summary: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_sidelink_samples.parquet"),
        help="Paper-aligned measured Berlin V2X DQI samples.",
    )
    parser.add_argument(
        "--augmented-output",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_sidelink_high_speed_augmented.parquet"),
        help="Output parquet containing only generated high-speed samples.",
    )
    parser.add_argument(
        "--combined-output",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_sidelink_with_high_speed_augmented.parquet"),
        help="Output parquet containing measured plus generated samples.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_sidelink_high_speed_augmented_summary.json"),
        help="Output JSON summary for the augmentation run.",
    )
    parser.add_argument("--per-bin", type=int, default=10000, help="Generated rows per high-speed bin.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    parser.add_argument(
        "--penalty-alpha",
        type=float,
        default=1.0,
        help="Exponent for the CCI-ratio target penalty.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    write_augmented_files(
        input_path=args.input,
        augmented_output=args.augmented_output,
        combined_output=args.combined_output,
        summary_path=args.summary,
        per_bin=args.per_bin,
        seed=args.seed,
        penalty_alpha=args.penalty_alpha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

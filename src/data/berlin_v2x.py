"""Berlin V2X field audit and DQI sample construction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


CARRIER_FREQ_HZ = 5.9e9
LIGHT_SPEED_MS = 3.0e8
REFERENCE_SPEED_KMH = 120.0
DOPPLER_REF_HZ = (REFERENCE_SPEED_KMH / 3.6) * CARRIER_FREQ_HZ / LIGHT_SPEED_MS

SIDELINK_COLUMNS = [
    "timestamp",
    "Source",
    "Destination",
    "Scenario",
    "SNR",
    "RSRP",
    "RSSI",
    "NOISE POWER",
    "Rx_power",
    "MCS",
    "Received Packets",
    "Packet_error_ratio",
    "Packet_transmission_rate_hz",
    "Sub_channels",
    "distance",
    "speed_kmh_source",
    "speed_kmh_destination",
    "device_source",
    "device_destination",
]

CELLULAR_COLUMNS = [
    "device",
    "datarate",
    "speed_kmh",
    "PCell_SNR_1",
    "PCell_SNR_2",
    "PCell_RSRP_max",
    "PCell_Downlink_bandwidth_MHz",
    "PCell_Cell_ID",
    "PCell_Downlink_frequency",
    "PCell_Downlink_Num_RBs",
    "PCell_Downlink_TB_Size",
    "PCell_Downlink_Average_MCS",
    "target_datarate",
    "scenario",
    "direction",
    "measured_qos",
    "operator",
]


def _ensure_timestamp_column(df: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" in df.columns:
        return df
    if df.index.name == "timestamp":
        return df.reset_index()
    raise ValueError("Expected a timestamp column or timestamp index in Berlin V2X parquet.")


def _safe_count(value: Any) -> int:
    return int(value) if pd.notna(value) else 0


def _format_numeric_identifier(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")

    def format_one(value: float) -> str:
        if pd.isna(value):
            return "missing"
        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):g}"

    return numeric.map(format_one)


def load_sidelink_raw(path: Path) -> pd.DataFrame:
    """Load the audited sidelink columns from Berlin V2X."""

    df = pd.read_parquet(path)
    df = _ensure_timestamp_column(df)
    missing = sorted(set(SIDELINK_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing expected sidelink columns: {missing}")
    return df[SIDELINK_COLUMNS].copy()


def load_cellular_raw(path: Path) -> pd.DataFrame:
    """Load the audited cellular columns from Berlin V2X."""

    df = pd.read_parquet(path)
    df = _ensure_timestamp_column(df)
    missing = sorted(set(CELLULAR_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing expected cellular columns: {missing}")
    return df[["timestamp", *CELLULAR_COLUMNS]].copy()


def build_sidelink_dqi_samples(raw: pd.DataFrame, cci_window: int = 5) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build paper-aligned DQI samples from Berlin V2X sidelink measurements.

    The first target is packet success derived from the measured
    Packet_error_ratio. Invalid PER values are filtered rather than clipped.

    Feature mapping:
    - SNR uses the measured Berlin V2X SNR as gamma_hat, a trace proxy for
      the paper's noise-limited gamma.
    - RSS uses RSRP as rss_dbm, the primary Berlin V2X proxy for xi.
    - Bandwidth uses Sub_channels as a documented resource proxy for B.
    - CCI uses a Doppler proxy from relative Tx/Rx speed because Berlin V2X
      sidelink data does not provide BS-radial velocity.
    """

    if cci_window < 2:
        raise ValueError("cci_window must be at least 2.")

    df = raw.copy()
    row_count_raw = len(df)

    df["packet_error_ratio_raw"] = df["Packet_error_ratio"]
    valid_per = df["Packet_error_ratio"].between(0.0, 1.0, inclusive="both")
    invalid_per_count = int((~valid_per).sum())
    df = df.loc[valid_per].copy()

    required = [
        "timestamp",
        "Scenario",
        "SNR",
        "RSSI",
        "RSRP",
        "MCS",
        "Sub_channels",
        "Packet_error_ratio",
        "speed_kmh_source",
        "speed_kmh_destination",
        "device_source",
        "device_destination",
    ]
    before_required_drop = len(df)
    df = df.dropna(subset=required).copy()
    missing_required_count = before_required_drop - len(df)

    df["dataset"] = "berlin_v2x"
    df["scenario"] = df["Scenario"].astype(str)
    df["link_id"] = df["device_source"].astype(str) + "->" + df["device_destination"].astype(str)
    df["channel_id"] = (
        df["scenario"]
        + ":"
        + df["link_id"]
        + ":mcs"
        + df["MCS"].astype(str)
        + ":subch"
        + df["Sub_channels"].astype(str)
        + ":rate"
        + df["Packet_transmission_rate_hz"].astype(str)
    )

    df = df.sort_values(["link_id", "timestamp"]).copy()
    rolling_std = (
        df.groupby("link_id", sort=False)["SNR"]
        .rolling(window=cci_window, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
    )
    df["snr_stability_cci"] = 1.0 / (1.0 + rolling_std)
    snr_stability_warmup_count = int(df["snr_stability_cci"].isna().sum())

    df["relative_speed_kmh"] = (df["speed_kmh_source"] - df["speed_kmh_destination"]).abs()
    df["relative_speed_ms"] = df["relative_speed_kmh"] / 3.6
    df["doppler_shift_hz"] = df["relative_speed_ms"] * CARRIER_FREQ_HZ / LIGHT_SPEED_MS
    df["cci"] = (1.0 - df["doppler_shift_hz"].abs() / DOPPLER_REF_HZ).clip(lower=0.0, upper=1.0)

    df["snr_db"] = df["SNR"]
    df["rss_dbm"] = df["RSRP"]
    df["rx_power_dbm"] = df["RSSI"]
    df["rsrp_dbm"] = df["RSRP"]
    df["bandwidth_mhz"] = float("nan")
    df["resource_proxy"] = df["Sub_channels"].astype(float)
    df["mcs"] = df["MCS"].astype(float)
    df["packet_success"] = 1.0 - df["Packet_error_ratio"]
    df["target_kind"] = "packet_success"
    df["target_value"] = df["packet_success"]
    df["throughput_mbps"] = float("nan")
    df["delay_ms"] = float("nan")
    df["jitter_ms"] = float("nan")
    df["packet_transmission_rate_hz"] = df["Packet_transmission_rate_hz"]
    df["received_packets"] = df["Received Packets"]
    df["source"] = df["Source"]
    df["destination"] = df["Destination"]

    output_columns = [
        "timestamp",
        "dataset",
        "scenario",
        "link_id",
        "channel_id",
        "snr_db",
        "rss_dbm",
        "rx_power_dbm",
        "rsrp_dbm",
        "bandwidth_mhz",
        "resource_proxy",
        "mcs",
        "cci",
        "snr_stability_cci",
        "throughput_mbps",
        "packet_success",
        "delay_ms",
        "jitter_ms",
        "target_kind",
        "target_value",
        "packet_error_ratio_raw",
        "distance",
        "relative_speed_kmh",
        "relative_speed_ms",
        "doppler_shift_hz",
        "packet_transmission_rate_hz",
        "received_packets",
        "source",
        "destination",
    ]

    samples = df[output_columns].sort_values(["timestamp", "link_id"]).reset_index(drop=True)
    summary = {
        "raw_rows": row_count_raw,
        "invalid_packet_error_ratio_rows": invalid_per_count,
        "missing_required_rows": missing_required_count,
        "snr_stability_warmup_rows": snr_stability_warmup_count,
        "processed_rows": len(samples),
        "scenarios": sorted(samples["scenario"].dropna().astype(str).unique().tolist()),
        "links": _safe_count(samples["link_id"].nunique(dropna=True)),
        "channels": _safe_count(samples["channel_id"].nunique(dropna=True)),
        "target_kind": "packet_success",
        "cci_method": "doppler_from_relative_tx_rx_speed_proxy",
        "cci_formula": "clip(1 - abs(relative_speed_ms * 5.9e9 / 3.0e8) / fd_ref, 0, 1)",
        "cci_note": "Berlin V2X sidelink has Tx/Rx speeds but no BS-radial velocity, so relative speed is used as a Doppler proxy.",
        "snr_stability_cci_window": cci_window,
        "rss_feature": "rss_dbm",
        "rss_source_column": "RSRP",
        "rssi_diagnostic_column": "rx_power_dbm",
        "resource_proxy_source_column": "Sub_channels",
        "doppler_reference_hz": DOPPLER_REF_HZ,
        "carrier_frequency_hz": CARRIER_FREQ_HZ,
    }
    return samples, summary


def build_cellular_downlink_dqi_samples(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build PCell-only A3D downlink throughput DQI samples.

    Feature mapping:
    - SNR uses max(PCell_SNR_1, PCell_SNR_2) as a measured proxy for gamma.
    - RSS uses PCell_RSRP_max as the RSRP proxy for xi.
    - Bandwidth uses PCell_Downlink_bandwidth_MHz directly as B.
    - CCI uses a Doppler proxy from absolute vehicle speed because the trace
      does not expose BS-radial speed.
    """

    row_count_raw = len(raw)
    df = raw.copy()
    mask = (
        (df["scenario"].astype(str) == "A3D")
        & (df["direction"].astype(str) == "downlink")
        & (df["measured_qos"].astype(str) == "datarate")
    )
    df = df.loc[mask].copy()
    filtered_rows = len(df)

    numeric_columns = [
        "datarate",
        "speed_kmh",
        "PCell_SNR_1",
        "PCell_SNR_2",
        "PCell_RSRP_max",
        "PCell_Downlink_bandwidth_MHz",
        "PCell_Cell_ID",
        "PCell_Downlink_frequency",
        "PCell_Downlink_Num_RBs",
        "PCell_Downlink_TB_Size",
        "PCell_Downlink_Average_MCS",
        "target_datarate",
        "operator",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["snr_db"] = df[["PCell_SNR_1", "PCell_SNR_2"]].max(axis=1)
    df["rss_dbm"] = df["PCell_RSRP_max"]
    df["bandwidth_mhz"] = df["PCell_Downlink_bandwidth_MHz"]
    df["throughput_mbps"] = df["datarate"] / 1e6
    df["target_datarate_mbps"] = df["target_datarate"] / 1e6
    df["target_value"] = (df["datarate"] / df["target_datarate"]).clip(lower=0.0, upper=1.0)

    df["speed_ms"] = df["speed_kmh"].abs() / 3.6
    df["doppler_shift_hz"] = df["speed_ms"] * CARRIER_FREQ_HZ / LIGHT_SPEED_MS
    df["cci"] = (1.0 - df["doppler_shift_hz"].abs() / DOPPLER_REF_HZ).clip(lower=0.0, upper=1.0)

    required = [
        "timestamp",
        "device",
        "snr_db",
        "rss_dbm",
        "bandwidth_mhz",
        "PCell_Cell_ID",
        "PCell_Downlink_frequency",
        "speed_kmh",
        "cci",
        "throughput_mbps",
        "target_datarate_mbps",
        "target_value",
    ]
    missing_by_required = {column: int(df[column].isna().sum()) for column in required}
    before_required_drop = len(df)
    df = df.dropna(subset=required).copy()
    missing_required_count = before_required_drop - len(df)

    valid_target = df["target_value"].between(0.0, 1.0, inclusive="both") & (df["throughput_mbps"] >= 0.0)
    invalid_target_count = int((~valid_target).sum())
    df = df.loc[valid_target].copy()

    cell_id = _format_numeric_identifier(df["PCell_Cell_ID"])
    dl_frequency = _format_numeric_identifier(df["PCell_Downlink_frequency"])
    bandwidth = _format_numeric_identifier(df["bandwidth_mhz"])
    df["dataset"] = "berlin_v2x"
    df["scenario"] = df["scenario"].astype(str)
    df["device"] = df["device"].astype(str)
    df["link_id"] = "pcell:" + cell_id + "->" + df["device"]
    df["channel_id"] = "pcell:" + cell_id + ":dl_freq" + dl_frequency + ":bw" + bandwidth
    df["target_kind"] = "throughput"
    df["snr_source"] = "max(PCell_SNR_1,PCell_SNR_2)"
    df["rss_source"] = "PCell_RSRP_max"
    df["bandwidth_source"] = "PCell_Downlink_bandwidth_MHz"
    df["cci_source"] = "absolute_speed_doppler_proxy"
    df["resource_proxy"] = float("nan")
    df["packet_success"] = float("nan")
    df["delay_ms"] = float("nan")
    df["jitter_ms"] = float("nan")

    output_columns = [
        "timestamp",
        "dataset",
        "scenario",
        "device",
        "link_id",
        "channel_id",
        "snr_db",
        "rss_dbm",
        "bandwidth_mhz",
        "resource_proxy",
        "cci",
        "throughput_mbps",
        "packet_success",
        "delay_ms",
        "jitter_ms",
        "target_kind",
        "target_value",
        "datarate",
        "target_datarate",
        "target_datarate_mbps",
        "speed_kmh",
        "speed_ms",
        "doppler_shift_hz",
        "PCell_SNR_1",
        "PCell_SNR_2",
        "PCell_RSRP_max",
        "PCell_Downlink_bandwidth_MHz",
        "PCell_Cell_ID",
        "PCell_Downlink_frequency",
        "PCell_Downlink_Num_RBs",
        "PCell_Downlink_TB_Size",
        "PCell_Downlink_Average_MCS",
        "operator",
        "direction",
        "measured_qos",
        "snr_source",
        "rss_source",
        "bandwidth_source",
        "cci_source",
    ]

    samples = df[output_columns].sort_values(["timestamp", "device", "channel_id"]).reset_index(drop=True)
    summary = {
        "raw_rows": row_count_raw,
        "a3d_downlink_datarate_rows": filtered_rows,
        "missing_required_rows": missing_required_count,
        "missing_by_required": missing_by_required,
        "invalid_target_rows": invalid_target_count,
        "processed_rows": len(samples),
        "scenarios": sorted(samples["scenario"].dropna().astype(str).unique().tolist()),
        "devices": sorted(samples["device"].dropna().astype(str).unique().tolist()),
        "device_rows": samples["device"].value_counts().sort_index().astype(int).to_dict(),
        "channels": _safe_count(samples["channel_id"].nunique(dropna=True)),
        "target_kind": "throughput",
        "target_value_normalization": "datarate / target_datarate, clipped to [0, 1]",
        "throughput_unit": "Mbps",
        "snr_feature": "snr_db",
        "snr_source_column": "max(PCell_SNR_1, PCell_SNR_2)",
        "rss_feature": "rss_dbm",
        "rss_source_column": "PCell_RSRP_max",
        "bandwidth_feature": "bandwidth_mhz",
        "bandwidth_source_column": "PCell_Downlink_bandwidth_MHz",
        "channel_id_source_columns": [
            "PCell_Cell_ID",
            "PCell_Downlink_frequency",
            "PCell_Downlink_bandwidth_MHz",
        ],
        "cci_method": "doppler_from_absolute_speed_proxy",
        "cci_formula": "clip(1 - abs(speed_kmh/3.6 * 5.9e9 / 3.0e8) / fd_ref, 0, 1)",
        "cci_note": "Berlin V2X cellular trace has vehicle speed but not BS-radial speed, so absolute speed is used as a Doppler proxy.",
        "doppler_reference_hz": DOPPLER_REF_HZ,
        "carrier_frequency_hz": CARRIER_FREQ_HZ,
    }
    return samples, summary


def build_sidelink_file(raw_path: Path, output_path: Path, summary_path: Path, cci_window: int) -> None:
    raw = load_sidelink_raw(raw_path)
    samples, summary = build_sidelink_dqi_samples(raw, cci_window=cci_window)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples.to_parquet(output_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(samples)} DQI samples to {output_path}")
    print(f"Wrote summary to {summary_path}")


def build_cellular_downlink_file(raw_path: Path, output_path: Path, summary_path: Path) -> None:
    raw = load_cellular_raw(raw_path)
    samples, summary = build_cellular_downlink_dqi_samples(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples.to_parquet(output_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(samples)} cellular downlink DQI samples to {output_path}")
    print(f"Wrote summary to {summary_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        choices=("sidelink", "cellular_downlink"),
        default="sidelink",
        help="Which Berlin V2X DQI sample table to build.",
    )
    parser.add_argument(
        "--raw-sidelink",
        type=Path,
        default=Path("data/raw/BerlinV2X/sidelink_dataframe.parquet"),
        help="Path to Berlin V2X sidelink_dataframe.parquet.",
    )
    parser.add_argument(
        "--raw-cellular",
        type=Path,
        default=Path("data/raw/BerlinV2X/cellular_dataframe.parquet"),
        help="Path to Berlin V2X cellular_dataframe.parquet.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_sidelink_samples.parquet"),
        help="Output parquet path for unified DQI samples.",
    )
    parser.add_argument(
        "--cellular-output",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet"),
        help="Output parquet path for cellular downlink DQI samples.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_sidelink_summary.json"),
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--cellular-summary",
        type=Path,
        default=Path("data/processed/berlin_v2x/dqi_cellular_downlink_summary.json"),
        help="Output JSON summary path for cellular downlink samples.",
    )
    parser.add_argument(
        "--cci-window",
        type=int,
        default=5,
        help="Rolling window size for diagnostic SNR-stability CCI.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.build == "cellular_downlink":
        build_cellular_downlink_file(args.raw_cellular, args.cellular_output, args.cellular_summary)
    else:
        build_sidelink_file(args.raw_sidelink, args.output, args.summary, args.cci_window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

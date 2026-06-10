"""Schema declarations for trace-driven DQI validation.

The schema is intentionally declarative. It records what the first
processed table must contain without inventing rows before public data is
downloaded and audited.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    """One field in the unified DQI sample table."""

    name: str
    dtype: str
    required: bool
    description: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class DatasetExpectation:
    """Raw-data expectations for a public V2X dataset."""

    name: str
    raw_dir: str
    processed_dir: str
    expected_patterns: tuple[str, ...]
    source_url: str
    notes: str


UNIFIED_DQI_SCHEMA: tuple[FieldSpec, ...] = (
    FieldSpec("timestamp", "datetime64/ns or float seconds", True, "Aligned sample time."),
    FieldSpec("dataset", "string", True, "Source dataset identifier."),
    FieldSpec("scenario", "string", True, "Drive, route section, or experiment scenario."),
    FieldSpec("link_id", "string", True, "Vehicle, receiver, or Tx/Rx pair identifier."),
    FieldSpec("channel_id", "string", True, "Candidate channel, cell, resource, or proxy identifier."),
    FieldSpec("snr_db", "float", False, "Measured or unit-validated derived SNR in dB.", ("SNR", "SINR")),
    FieldSpec("rss_dbm", "float", False, "Primary RSS proxy in dBm; use RSRP when available.", ("RSRP",)),
    FieldSpec("rx_power_dbm", "float", False, "Diagnostic RSSI or Rx power in dBm-like units.", ("RSSI", "Rx power")),
    FieldSpec("rsrp_dbm", "float", False, "Reference signal received power when available.", ("RSRP",)),
    FieldSpec("bandwidth_mhz", "float", False, "Measured bandwidth or documented resource proxy.", ("bandwidth", "RBs", "MCS")),
    FieldSpec("resource_proxy", "float", False, "Non-MHz resource proxy such as subchannel count, RB count, or MCS context."),
    FieldSpec("cci", "float", True, "Bounded Doppler-derived channel coherence indicator."),
    FieldSpec("snr_stability_cci", "float", False, "Diagnostic rolling-SNR stability proxy, not the paper primary CCI."),
    FieldSpec("throughput_mbps", "float", False, "Measured or carefully derived throughput target."),
    FieldSpec("packet_success", "float", False, "Packet success label or probability in [0, 1]."),
    FieldSpec("delay_ms", "float", False, "Measured delay target."),
    FieldSpec("jitter_ms", "float", False, "Measured jitter target."),
    FieldSpec("target_kind", "string", True, "Training target type: throughput, packet_success, or pseudo_capacity."),
    FieldSpec("target_value", "float", True, "Normalized target used by the DQI trainer."),
)


DATASET_EXPECTATIONS: dict[str, DatasetExpectation] = {
    "berlin_v2x": DatasetExpectation(
        name="Berlin V2X",
        raw_dir="data/raw/BerlinV2X",
        processed_dir="data/processed/berlin_v2x",
        expected_patterns=("*.parquet", "*.csv", "*.zip"),
        source_url="https://github.com/fraunhoferhhi/BerlinV2X",
        notes="Prefer merged cellular/sidelink parquet files for the first DQI run.",
    ),
    "bme_v2xdatasets": DatasetExpectation(
        name="BME v2xdatasets",
        raw_dir="data/raw/BME_v2xdatasets",
        processed_dir="data/processed/bme_v2xdatasets",
        expected_patterns=("**/Rx.json", "**/Tx.json", "*.zip"),
        source_url="https://github.com/BMEAutomatedDrive/v2xdatasets",
        notes="Packet-level ITS-G5 traces; Tx/Rx matching is required for packet success labels.",
    ),
    "see_v2x": DatasetExpectation(
        name="SEE-V2X",
        raw_dir="data/raw/SEE_V2X",
        processed_dir="data/processed/see_v2x",
        expected_patterns=("**/*", "*.zip"),
        source_url="https://cisl.ucr.edu/SEE-V2X/",
        notes="Use first as C-V2X QoS/USRP-related validation evidence after field audit.",
    ),
}


FEATURE_COLUMNS: tuple[str, ...] = ("snr_db", "rss_dbm", "bandwidth_mhz", "cci")
TARGET_COLUMNS: tuple[str, ...] = ("target_kind", "target_value")

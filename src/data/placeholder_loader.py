"""Placeholder raw-data loader for public V2X datasets.

This module only discovers downloaded files and exposes the intended schema.
It deliberately refuses to fabricate samples when raw traces are absent.
Dataset-specific parsers should be added after the raw files and field names
are audited.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schema import DATASET_EXPECTATIONS, DatasetExpectation, UNIFIED_DQI_SCHEMA


@dataclass(frozen=True)
class RawDatasetManifest:
    """Discovery result for one raw dataset directory."""

    key: str
    name: str
    raw_dir: Path
    expected_patterns: tuple[str, ...]
    files: tuple[Path, ...]
    available: bool
    message: str


def _iter_matching_files(raw_dir: Path, patterns: Iterable[str]) -> tuple[Path, ...]:
    files: list[Path] = []
    if not raw_dir.exists():
        return ()

    for pattern in patterns:
        files.extend(path for path in raw_dir.glob(pattern) if path.is_file())

    return tuple(sorted(set(files)))


def get_manifest(dataset_key: str) -> RawDatasetManifest:
    """Return a raw-data manifest for a supported dataset."""

    if dataset_key not in DATASET_EXPECTATIONS:
        supported = ", ".join(sorted(DATASET_EXPECTATIONS))
        raise KeyError(f"Unsupported dataset '{dataset_key}'. Supported datasets: {supported}")

    expectation: DatasetExpectation = DATASET_EXPECTATIONS[dataset_key]
    raw_dir = Path(expectation.raw_dir)
    files = _iter_matching_files(raw_dir, expectation.expected_patterns)
    available = bool(files)

    if available:
        message = f"Found {len(files)} candidate raw file(s) for {expectation.name}."
    else:
        message = (
            f"No raw files found for {expectation.name}. Download from "
            f"{expectation.source_url} and place files under {raw_dir}."
        )

    return RawDatasetManifest(
        key=dataset_key,
        name=expectation.name,
        raw_dir=raw_dir,
        expected_patterns=expectation.expected_patterns,
        files=files,
        available=available,
        message=message,
    )


def get_all_manifests() -> tuple[RawDatasetManifest, ...]:
    """Return raw-data manifests for all configured datasets."""

    return tuple(get_manifest(key) for key in sorted(DATASET_EXPECTATIONS))


def require_raw_data(dataset_key: str) -> RawDatasetManifest:
    """Return the manifest or raise a clear error if the dataset is missing."""

    manifest = get_manifest(dataset_key)
    if not manifest.available:
        raise FileNotFoundError(manifest.message)
    return manifest


def load_dataset(dataset_key: str):
    """Placeholder for future dataset-specific parsers.

    The function validates that raw files exist, then stops. This prevents
    downstream experiments from accidentally running on fabricated or empty
    data before a field mapping document and parser are implemented.
    """

    manifest = require_raw_data(dataset_key)
    schema_fields = ", ".join(field.name for field in UNIFIED_DQI_SCHEMA)
    raise NotImplementedError(
        f"Raw files are present for {manifest.name}, but no parser has been "
        f"implemented yet. First create docs/{dataset_key}_field_mapping.md "
        f"and map raw columns to: {schema_fields}"
    )


def _main() -> int:
    for manifest in get_all_manifests():
        status = "available" if manifest.available else "missing"
        print(f"[{status}] {manifest.key}: {manifest.message}")
        for path in manifest.files[:10]:
            print(f"  - {path}")
        if len(manifest.files) > 10:
            print(f"  - ... {len(manifest.files) - 10} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


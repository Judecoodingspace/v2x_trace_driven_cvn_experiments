# DQI Trace-Driven Validation Experiment Plan

Updated: 2026-05-27

## Purpose

Dynamic Quality Index (DQI) means the learned or computed scalar score that ranks a candidate channel by expected link quality. The first experiment must show what DQI learns, whether it correlates with real V2X link quality, and whether Transformer-DQI is justified against simpler alternatives.

Channel coherence indicator (CCI) means a Doppler-derived channel coherence feature. For the paper-aligned Berlin V2X run it is built from relative Tx/Rx speed because BS-radial velocity is unavailable in the sidelink trace.

This first-stage plan deliberately avoids full ESN-DDQN replay. The minimum deliverable is a trace-driven DQI supervised-learning and ranking-validation pipeline.

## Reviewer Questions Addressed

| Reviewer concern | Experiment answer |
|---|---|
| DQI lacks target, label, loss, and validation | Define explicit targets: normalized throughput, packet success, or physics-inspired pseudo-label; train with MSE or BCE; validate with error, correlation, and ranking metrics |
| Transformer may be over-designed | Compare Weighted-DQI, MLP-DQI, Transformer-DQI, and feature ablations |
| Pure simulation is weak | Use public real V2X traces from Berlin V2X, then BME and SEE-V2X as additional evidence |
| State terms may be redundant | Keep DQI validation separate first; later compare instantaneous sensing, DQI, and prediction features on different time scales |

## Minimum Data Contract

The first processed table should be saved under `data/processed/<dataset>/dqi_samples.parquet` or `dqi_samples.csv` with this logical schema:

| Field | Required | Role |
|---|---|---|
| `timestamp` | yes | time alignment and split |
| `dataset` | yes | source trace |
| `scenario` | yes | drive, route, or experiment condition |
| `link_id` | yes | vehicle, receiver, or Tx/Rx pair |
| `channel_id` | yes | candidate channel, resource, cell, or proxy |
| `snr_db` | conditional | DQI feature `gamma` |
| `rss_dbm` | conditional | DQI feature `xi` |
| `bandwidth_mhz` | conditional | DQI feature `B` or documented proxy |
| `cci` | yes | DQI feature `rho` |
| `throughput_mbps` | optional | regression target |
| `packet_success` | optional | probability/classification target |
| `delay_ms` | optional | auxiliary QoS target |
| `jitter_ms` | optional | auxiliary QoS target |
| `target_kind` | yes | `throughput`, `packet_success`, or `pseudo_capacity` |
| `target_value` | yes | normalized target used to train DQI |

At least one measured target must be available for the main experiment. The physics-inspired pseudo-label is allowed only as a fallback or ablation, and must be labeled as pseudo-supervision.

## Pipeline

```mermaid
flowchart TD
    A[Raw public V2X traces] --> B[Dataset field audit]
    B --> C[Unified DQI sample builder]
    C --> D[Train/validation/test split by drive or time block]
    D --> E1[Weighted-DQI baseline]
    D --> E2[MLP-DQI baseline]
    D --> E3[Transformer-DQI candidate]
    E1 -. baseline comparison .-> F[Metric table and figures]
    E2 -. baseline comparison .-> F
    E3 -. baseline comparison .-> F
    C --> G[Feature ablation samples]
    G -. remove SNR/RSS/CCI .-> F
    F --> H[Reviewer-facing evidence summary]

    style A fill:#cfe8ff,stroke:#4472c4,color:#111
    style B fill:#dff5df,stroke:#5b9f5b,color:#111
    style C fill:#dff5df,stroke:#5b9f5b,color:#111
    style D fill:#dff5df,stroke:#5b9f5b,color:#111
    style E1 fill:#dff5df,stroke:#5b9f5b,color:#111
    style E2 fill:#dff5df,stroke:#5b9f5b,color:#111
    style E3 fill:#dff5df,stroke:#5b9f5b,color:#111
    style G fill:#dff5df,stroke:#5b9f5b,color:#111
    style F fill:#ffe0b2,stroke:#c77700,color:#111
    style H fill:#ffe0b2,stroke:#c77700,color:#111
```

## Step 1: Field Audit

For each downloaded dataset:

1. List raw files and sizes.
2. Inspect column names, timestamp units, units of radio fields, and missingness.
3. Write a dataset-specific field mapping note before training.
4. Mark every derived field with its formula and source columns.

Pass condition: the mapping can explain every DQI feature and every target without invented values.

Fail or downgrade condition: if a measured QoS target is absent, use the dataset only for feature distribution analysis or pseudo-label ablation, not for the main validation claim.

## Step 2: Feature Construction

Primary DQI feature vector:

```text
x_t^j = [snr_db, rss_dbm, bandwidth_or_resource_proxy, cci]
```

Feature rules:

- `snr_db`: use measured SNR when present; otherwise derive from signal and noise fields only after confirming units.
- `rss_dbm`: use RSRP as the primary trace proxy for paper RSS; keep RSSI/Rx power only as diagnostic fields when present.
- `bandwidth_mhz`: use measured bandwidth when present; otherwise use a documented proxy such as assigned RBs, MCS, channel number, or fixed channel bandwidth.
- `cci`: compute Doppler CCI from relative Tx/Rx speed, `rho = clip(1 - |v_rel * f_c / c| / f_d_ref, 0, 1)`. Keep SNR-stability CCI only as a diagnostic ablation.

All feature scaling parameters must be fitted on the training split only and saved with the experiment config.

## Step 3: Targets and Losses

Target options in priority order:

1. `target_kind = throughput`: normalize measured throughput within the training split and train with MSE.
2. `target_kind = packet_success`: use packet success probability or binary success labels and train with BCE or MSE for probability regression.
3. `target_kind = pseudo_capacity`: compute `Norm(B log2(1 + SNR_linear)) * cci` and train with MSE. This is a fallback label, not proof of real QoS prediction.

The first Berlin V2X run starts with sidelink packet success because `sidelink_dataframe.parquet` already contains measured `Packet_error_ratio` together with SNR, RSRP/RSSI, resource proxies, mobility, and distance in one aligned table. Cellular throughput remains the second-stage target after direction and QoS-mode filtering.

## Step 4: Models

Weighted-DQI:

- Hand-weighted or ridge-fitted linear score over normalized features.
- Purpose: show whether a simple interpretable score is sufficient.

MLP-DQI:

- Small feed-forward network over one timestamp feature vector.
- Purpose: test nonlinear mapping without attention.

Transformer-DQI:

- Sequence model over a short window or multiple candidate channels only after enough aligned sequence samples exist.
- Purpose: test whether temporal or cross-link attention improves ranking and target prediction.

No-DQI / feature-removed:

- Remove DQI features from the downstream ranking or remove one feature group at a time.
- Purpose: quantify whether SNR, RSS/Rx power, bandwidth/resource proxy, and CCI contribute distinct information.

## Step 5: Splits

Use leakage-resistant splits:

- Berlin V2X: split by drive/scenario/time block, not random rows.
- BME: split by route section or vehicle pair.
- SEE-V2X: split by scenario or experiment condition.

Cross-dataset generalization is a second-pass experiment after both Berlin and BME schemas are stable. It should be reported separately because feature definitions may be proxies rather than identical measurements.

## Step 6: Metrics

Required metrics:

- MSE and MAE for DQI target prediction.
- Pearson and Spearman correlation between DQI score and real throughput, packet success, or PER.
- Ranking accuracy: whether predicted best channel/link equals the measured best channel/link within a timestamp group.
- Top-k channel selection gain: measured QoS of predicted top-k channels compared with random and oracle.
- Feature ablation delta for removing CCI, signal strength, SNR, and bandwidth/resource proxy.

## High-Speed Augmentation Policy

Because the available Berlin V2X trace has very few high-speed relative-motion samples, high-speed expansion is allowed only as a labeled counterfactual stress test.

- Script: `src/data/augment_high_speed.py`
- Measured input: `data/processed/berlin_v2x/dqi_sidelink_samples.parquet`
- Augmented-only output: `data/processed/berlin_v2x/dqi_sidelink_high_speed_augmented.parquet`
- Combined output: `data/processed/berlin_v2x/dqi_sidelink_with_high_speed_augmented.parquet`
- Default generated bins: `30-60`, `60-90`, and `90-120 km/h`, 10000 rows per bin.
- Formula: keep measured SNR/RSRP/resource features, regenerate Doppler CCI from synthetic relative speed, then set `target_aug = target_measured * clip((cci_aug / cci_base), 0, 1)`.
- Required interpretation: rows with `is_augmented = True` and `target_is_measured = False` are not real field measurements. They can support sensitivity analysis of Doppler-aware DQI, but not primary trace-validation claims.

Minimum output files:

| Output | Path |
|---|---|
| run config | `results/logs/<run_id>_config.json` |
| metrics | `results/metrics/<run_id>_metrics.json` |
| predictions | `results/metrics/<run_id>_predictions.csv` |
| field audit | `docs/<dataset>_field_mapping.md` |
| paper-ready tables | `reports/tables/<run_id>_dqi_metrics.csv` |
| paper-ready figures | `reports/figures/<run_id>_*.png` |

## Initial Run Definition

Run name: `berlin_sidelink_dqi_paper_aligned_v1`

Inputs:

- `data/processed/berlin_v2x/dqi_sidelink_samples.parquet`

Minimal model set:

1. Weighted-DQI
2. Ridge-DQI
3. MLP-DQI
4. Ridge feature ablations for SNR, signal strength, resource proxy, and CCI

Transformer-DQI should be added only after the minimal pipeline produces stable metrics and enough sequence samples.

## Claim Boundaries for the Paper

Allowed claim:

> Public real V2X traces support the proposed quality-aware access design by showing that DQI can be trained to predict and rank measured link quality, and by quantifying when more complex attention-based DQI is or is not beneficial.

Disallowed claim:

> The authors built and validated the algorithm on their own USRP/SDR vehicular testbed.

The honest revision wording should say this is an external public trace-driven validation supplementing simulation, not a replacement for an in-house over-the-air testbed.

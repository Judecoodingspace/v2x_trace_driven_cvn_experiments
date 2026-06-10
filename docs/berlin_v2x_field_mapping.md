# Berlin V2X Dataset → Paper Symbol Field Mapping

> **Purpose**: Authoritative mapping between Berlin V2X dataset fields and the paper's mathematical symbols. Documents known definitional discrepancies.
> **Audience**: Claude Code in the experiment directory (`D:\v2x_trace_driven_cvn_experiments`). Read this before building feature pipelines.
> **Last updated**: 2026-05-28
> **Maintained by**: Paper-side Claude Code; updated when paper symbol definitions change.

---

## 1. Berlin V2X Dataset Overview

| Attribute | Value |
|-----------|-------|
| Source | Berlin V2X measurement campaign (TU Berlin / Fraunhofer HHI) |
| Scenario | Urban vehicular V2V/V2I at 5.9 GHz |
| Typical fields | SNR, RSSI, RSRP, RSRQ, Rx power, noise power, GPS, speed, delay, datarate, jitter, packet error rate |
| Native format | CSV / JSON per measurement run |
| Reference paper | "Berlin V2X: A Machine Learning Dataset from Automotive Radar, Lidar, and Vehicle-to-X Communication" |

---

## 2. Core Field Mapping (Berlin V2X → Paper Symbol)

| Berlin V2X Field | Paper Symbol | Mapping Type | Transformation |
|------------------|-------------|-------------|----------------|
| `snr` or `sinr` | `γ_t^{i,j}` (SNR) | **Proxy with caveat** | Dataset may report SINR (includes interference from other transmitters). Paper defines pure SNR = P\|h\|²/(μ₀B). If dataset field is SINR, treat as `γ̂` (estimated SNR) and document the difference. |
| `rsrp` | `ξ_t^{i,j}` (RSS) | **Best proxy** | RSRP = Reference Signal Received Power = average power of reference symbols. Closest to paper's RSS definition (P − PL + g). Use `rsrp` in dBm directly as `ξ`. |
| `rssi` | `ξ_t^{i,j}` (RSS) | **Weak proxy** | RSSI = total received wideband power (signal + noise + interference). **Overestimates** the paper's RSS because it includes noise floor and adjacent-channel interference. Only use if RSRP is unavailable. Apply correction: `ξ ≈ rssi − 10*log10(1 + 1/snr_linear)` if SNR is known. |
| `rsrq` | — (derived) | **Secondary** | RSRQ = N_PRB * RSRP / RSSI. Can be used to cross-validate SNR estimates. |
| `rx_power` or `rx_pwr` | — (derived) | **Contextual** | Total received power in W/dBm. Similar to RSSI. |
| `noise_power` or `noise` | `μ_t` (noise power) | **Direct** | Noise power in W or dBm. Can use directly: `μ_t = noise_power_watts`. |
| `tx_power` or `tx_pwr` | `P_t^j` (transmit power) | **Direct** | Transmit power. Use directly in dBm or W. |
| `bandwidth` or `bw` | `B_t^j` (bandwidth) | **Direct** | Channel bandwidth in Hz. Use directly. |
| `speed` (GPS) | `v_t^i` (absolute speed) | **Partial** | Paper needs **relative radial velocity** `v_t^{i,rel}` between VT and BS. GPS `speed` is absolute scalar speed. See §4 below for conversion. |
| `latitude`, `longitude` (GPS) | Position → `d_{ij}` (distance) | **Indirect** | Need BS position to compute distance. Berlin V2X may not include BS positions — see §4. |
| `delay` | — (QoS output) | **Output metric** | End-to-end latency. Not a DQI input; use as evaluation metric. |
| `datarate` or `throughput` | `C_t^{i,j}` (throughput) | **Direct (output)** | Use as DQI training target (normalized throughput). See `model_spec.md` §5. |
| `packet_error_rate` or `per` | — (QoS output) | **Output metric** | Use as DQI training target: `y = 1 − PER`. |

---

## 3. Known Definitional Discrepancies (Read This Before Building Features)

### Discrepancy 1: SNR vs. SINR

| | Paper Definition | Berlin V2X Typical Field |
|------|-----------------|--------------------------|
| What | `γ = P|h|²/(μ₀B)` — thermal noise only | `sinr` field — includes interference from other vehicles |
| Impact | Paper assumes noise-limited system | Real data is interference-limited in dense urban scenarios |
| Handling | Use dataset value directly but label as `γ̂` (estimated) in code. In experimental analysis, report: "Dataset SNR includes interference from co-channel transmitters, which makes it a conservative proxy for the paper's noise-limited SNR definition." |

### Discrepancy 2: RSS vs. RSSI/RSRP

| | Paper RSS `ξ` | RSSI | RSRP |
|------|---|---|---|
| Definition | `P − PL + g` (dBm) — signal power only | Total received power in measurement bandwidth | Average power of reference signal subcarriers |
| Includes noise? | No | Yes | No (averaging removes noise) |
| Includes interference? | No | Yes | Partial (depends on reference signal collisions) |
| Recommendation | — | **Avoid** for DQI input | **Use** as primary proxy |

**Transformation when only RSSI is available:**
```
# Estimate RSS from RSSI and SNR
snr_linear = 10 ** (snr_db / 10)
rss_dbm_approx = rssi_dbm - 10 * log10(1 + 1/snr_linear)
```

### Discrepancy 3: Doppler / CCI Derivation

**This is the most critical discrepancy.** See `model_spec.md` §4 and §6 for the paper definition.

| | Paper CCI | SNR-Correlation Proxy (common in experiments) |
|------|-----------|----------------------------------------------|
| Derivation | `ρ = 1 − max_i\|f_d^{i}\|/f_d^{ref}` where `f_d = v_rel·f_c/c` | `ρ̂ = |corr(SNR_t, SNR_{t−1})|` over a sliding window |
| What it measures | Doppler spread → channel coherence time | Temporal stability of SNR (which is affected by Doppler + shadowing + PU activity + interference) |
| Data requirement | GPS positions + BS position (for relative velocity) | Only SNR time series |
| Physical purity | Pure physical quantity | Confounded — SNR varies for many reasons beyond Doppler |
| When to use | **Primary** CCI — this is the paper's definition | **Supplementary** evidence only. Include as ablation: "SNR-based coherence proxy vs. paper's Doppler CCI" |

**If Berlin V2X has GPS positions but no BS positions:**
- Use **Approximation A1** from `model_spec.md` §6: absolute speed as upper-bound proxy
- `f_d_approx = speed_ms * 5.9e9 / 3.0e8`
- `cci_approx = 1 − f_d_approx / 655`  (where 655 = f_d_ref for 120 km/h)
- Document: "CCI uses GPS absolute speed as a proxy for relative radial velocity. In the absence of BS position data, this provides an upper-bound estimate of Doppler spread."

---

## 4. Feature Construction Pipeline

### Pipeline Schematic

```
Berlin V2X raw CSV
    │
    ├─→ [rsrp] ──────────────────→ ξ_t^j (RSS, dBm) ──→ normalize to [0,1]
    │
    ├─→ [noise_power] ───────────→ μ_t (noise power)
    │
    ├─→ [snr or sinr] ───────────→ γ̂_t^j (SNR proxy) ──→ normalize to [0,1]
    │
    ├─→ [bandwidth] ─────────────→ B_t^j (Hz) ──→ normalize to [0,1]
    │
    ├─→ [speed, lat, lon] ───────→ f_d_approx → ρ_t^j (CCI) ──→ [0,1]
    │         │
    │         └─→ If no BS position: f_d ≈ |speed| * f_c / c
    │             If BS position available: f_d = v_rel * f_c / c
    │
    └─→ [datarate or 1−PER] ─────→ y_t^j (DQI training target) ──→ normalize
```

### Feature Vector Output

After processing, each time slot produces:

```python
x_tj = np.array([snr_norm, rss_norm, bw_norm, cci_raw])  # shape (4,)
y_tj = dqi_target  # scalar, normalized throughput or packet success
```

### Required Documentation Per Feature

For each feature in the experiment code, the docstring MUST state:
1. Which Berlin V2X field(s) it comes from
2. Whether it matches the paper definition exactly, or is a proxy
3. If proxy: what the discrepancy is and why the paper definition can't be replicated

---

## 5. Data Quality Checks

Before using Berlin V2X data for DQI training, verify:

| Check | Method | Threshold |
|-------|--------|-----------|
| SNR range sanity | `assert -20 < snr_db < 50` | Warn if out of range |
| RSS range sanity | `assert -140 < rss_dbm < -30` | Warn if out of range |
| Speed range sanity | `assert 0 <= speed_ms < 50` | Warn if > 180 km/h |
| CCI range sanity | `assert 0 <= cci <= 1` | Hard error if violated |
| Temporal continuity | Gap between consecutive rows | Flag gaps > 10× sampling interval |
| GPS fix quality | Check if lat/lon changes between rows | Flag if stationary > 60s (possible GPS loss) |

---

## 6. Divergence Log

Record any additional discrepancies discovered during experiment implementation here:

| Date | Berlin V2X Field | Paper Symbol | Divergence Description | Resolution |
|------|-----------------|-------------|----------------------|------------|
| 2026-05-28 | — | — | Initial mapping created | — |
| | | | | |

---

## References

- Model spec: `paper_state/model_spec.md`
- Notation ledger: `paper_state/notation_ledger.md`
- Experiment prompt: `revision/analysis/v2x_trace_experiment_codex_prompt.md`
- Berlin V2X paper: "Berlin V2X: A Machine Learning Dataset from Automotive Radar, Lidar, and Vehicle-to-X Communication"

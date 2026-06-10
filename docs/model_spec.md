# Model Specification — Paper-to-Code Contract

> **Purpose**: Authoritative translation of paper equations into implementable computational models.
> **Audience**: Claude Code in the experiment directory. Read this file first to understand paper definitions.
> **Last updated**: 2026-05-28
> **Maintained by**: Paper-side Claude Code; updated whenever a formula in `main.tex` changes.

---

## Quick Reference: Paper Symbols → Code Variables

| Paper | Code Variable | Unit | Typical Range |
|-------|--------------|------|---------------|
| `|h_t^{i,j}|^2` | `chan_gain_linear[i,j,t]` | linear (W/W) | [1e-15, 1e-8] |
| `γ_t^{i,j}` | `snr_linear[i,j,t]` | linear ratio | [-10, 30] dB |
| `ξ_t^{i,j}` | `rss_dbm[i,j,t]` | dBm | [-120, -60] |
| `B_t^j` | `bandwidth[j,t]` | Hz | 180e3 (LTE PRB) |
| `ρ_t^j` | `cci[j,t]` | [0, 1] | 0.1–0.99 |
| `PL_t^j` | `path_loss_db[j,t]` | dB | [80, 160] |
| `g_t^j` | `shadowing_db[j,t]` | dB | [-12, 12] |
| `f_{d,t}^{i,j}` | `doppler_shift[i,j,t]` | Hz | [0, 1111] |
| `v_t^{i,rel}` | `rel_velocity[i,t]` | m/s | [0, 33.3] |
| `Φ_t'^{j}` | `dqi[j,t]` | [0, 1] | 0–1 |
| `θ_t^j` | `pred_idle_prob[j,t]` | [0, 1] | 0–1 |

## Global Constants

| Constant | Value | Source |
|----------|-------|--------|
| `f_c` | 5.9 GHz | IEEE 802.11p / C-V2X |
| `c` | 3.0e8 m/s | Speed of light |
| `Δt` | 1 ms | Slot duration |
| `P_max` | 23 dBm (200 mW) | VT hardware limit |
| `μ_0` | -174 dBm/Hz | Thermal noise PSD at 290K |
| `K_dB` | 3 dB | Rician K-factor |
| `σ_g` | 4 dB | Log-normal shadowing std |
| `v_max` | 120 km/h = 33.3 m/s | Max expected vehicle speed |
| `f_d^ref` | `v_max * f_c / c` ≈ 655 Hz | Reference Doppler |

---

## 1. Channel Power Gain

### Paper Definition (main.tex §III)

$$|h_t^{i,j}|^2 = |\tilde{h}_t^{i,j}|^2 \cdot 10^{-(PL_t^{j} + g_t^{j})/10}$$

### Decomposition

The channel gain is the product of three independent physical effects:

```
chan_gain_linear = rician_fading_linear * 10**(-(path_loss_db + shadowing_db) / 10)
```

The generation order in simulation MUST be:
1. Compute path loss from distance (deterministic)
2. Draw shadowing from log-normal (spatially correlated optional)
3. Draw Rician fading from complex Gaussian (i.i.d. per slot)
4. Combine

### Implementation Pseudocode

```python
def channel_gain(distance_m: float, t: int, seed: int) -> float:
    """
    Returns |h_t^{i,j}|^2 in linear scale.
    
    Paper ref: Eq. in §III System Model, main.tex line 247.
    """
    # 1. Path loss — 3GPP UMi-Street Canyon at 5.9 GHz
    fc = 5.9e9  # Hz
    c = 3.0e8
    pl_db = 20 * np.log10(4 * np.pi * fc * distance_m / c) \
          + 10 * np.log10(distance_m / 10)
    # For distances < 10m, use free-space path loss only:
    # pl_db = 20 * np.log10(4 * np.pi * fc * max(distance_m, 1.0) / c)
    
    # 2. Log-normal shadowing — N(0, sigma_g^2), sigma_g = 4 dB
    rng = np.random.default_rng(seed)
    shadowing_db = rng.normal(0, 4.0)
    
    # 3. Rician small-scale fading
    K_linear = 10 ** (3 / 10)  # K_dB = 3 dB
    h_los = 1.0 + 0j  # Normalized LOS component
    h_nlos = (rng.normal(0, 1/np.sqrt(2)) + 1j * rng.normal(0, 1/np.sqrt(2)))
    h_rician = np.sqrt(K_linear / (K_linear + 1)) * h_los \
             + np.sqrt(1 / (K_linear + 1)) * h_nlos
    rician_power = np.abs(h_rician) ** 2
    
    # 4. Combine
    chan_gain = rician_power * 10 ** (-(pl_db + shadowing_db) / 10)
    return chan_gain
```

---

## 2. SNR (Signal-to-Noise Ratio)

### Paper Definition (main.tex Eq. \ref{eq:snr})

$$\gamma_t^{i,j} = \frac{P_t^{i,j} \cdot |h_t^{i,j}|^2}{\mu_0 \cdot B_t^j}$$

### Implementation

```python
def compute_snr(chan_gain_linear: float, tx_power_watt: float,
                bandwidth_hz: float, noise_psd_w_per_hz: float = 4e-21) -> float:
    """
    Returns SNR in linear scale.
    
    noise_psd_w_per_hz = k * T = 1.38e-23 * 290 ≈ 4e-21 W/Hz  (= -174 dBm/Hz)
    """
    noise_power = noise_psd_w_per_hz * bandwidth_hz
    return tx_power_watt * chan_gain_linear / noise_power
```

**Metric conversion**: `snr_db = 10 * np.log10(snr_linear)`

---

## 3. RSS (Received Signal Strength)

### Paper Definition (main.tex Eq. \ref{eq:rss})

$$\xi_t^{i,j} = P_t^{i,j} - PL_t^j + g_t^j \quad \text{(dBm)}$$

All terms are in dBm/dB scale.

### Implementation

```python
def compute_rss_dbm(tx_power_dbm: float, path_loss_db: float,
                    shadowing_db: float) -> float:
    return tx_power_dbm - path_loss_db + shadowing_db
```

**Note**: RSS is in dBm. This is distinct from RSSI (see `berlin_v2x_field_mapping.md`).

---

## 4. CCI (Channel Coherence Indicator) — Doppler-Derived

### Paper Definition (main.tex Eq. \ref{eq:cci})

$$\rho_t^{j} = 1 - \frac{\max_i |f_{d,t}^{i,j}|}{f_d^{\mathrm{ref}}}, \quad
f_{d,t}^{i,j} = \frac{v_t^{i,\mathrm{rel}} \cdot f_c}{c}$$

**CRITICAL**: Doppler is derived from **relative radial velocity** (from CAM position reports), NOT from SNR.

### Velocity Computation

```
v_t^{i,rel} = rate of change of distance between VT_i and BS, from consecutive CAM reports

Given CAM at 10 Hz:
  pos_t = (x_t, y_t, z_t) of VT i at time t
  pos_{t-1} = position 100ms ago
  bs_pos = fixed BS position
  d_t = ||pos_t - bs_pos||_2
  d_{t-1} = ||pos_{t-1} - bs_pos||_2
  v_t^{i,rel} = (d_t - d_{t-1}) / 0.1   [m/s]
```

### Implementation

```python
def compute_doppler_shift(rel_velocity_ms: float) -> float:
    """
    Returns Doppler shift in Hz.
    f_d = v_rel * f_c / c
    """
    fc = 5.9e9
    c = 3.0e8
    return rel_velocity_ms * fc / c

def compute_cci(doppler_shifts: list[float]) -> float:
    """
    Returns CCI in [0, 1].
    rho = 1 - max(|f_d|) / f_d_ref
    
    doppler_shifts: list of f_d for all VTs on this channel
    """
    f_d_ref = (120/3.6) * 5.9e9 / 3.0e8  # ≈ 655 Hz for v_max=120km/h
    max_fd = max(abs(fd) for fd in doppler_shifts)
    return max(0.0, min(1.0, 1.0 - max_fd / f_d_ref))
```

---

## 5. DQI Input Feature Vector

### Paper Definition

$$\mathbf{x}_t^j = [\gamma_t^j,\; \xi_t^j,\; B_t^j,\; \rho_t^j]$$

### Feature Normalization

Before feeding into the Transformer/DQI model, each feature MUST be normalized:

| Feature | Raw Range | Normalization | Normalized Range |
|---------|-----------|---------------|------------------|
| `γ_t^j` (SNR) | [-10, 30] dB | `(snr_db + 10) / 40` | [0, 1] |
| `ξ_t^j` (RSS) | [-120, -60] dBm | `(rss_dbm + 120) / 60` | [0, 1] |
| `B_t^j` (BW) | [0, 20] MHz | `bw_hz / 20e6` | [0, 1] |
| `ρ_t^j` (CCI) | [0, 1] | None needed | [0, 1] |

### Feature Construction from Berlin V2X Data (Divergence-Aware)

**See `paper_state/berlin_v2x_field_mapping.md` for the complete mapping.**

When constructing these features from Berlin V2X data, the following divergences are KNOWN and DOCUMENTED:

| Feature | Paper Source | Berlin V2X Proxy | Divergence |
|---------|-------------|------------------|------------|
| SNR | `P * |h|^2 / (μ_0 * B)` from model | `sinr` or `rsrp/rsrq` field | Dataset provides SINR (includes interference), not pure SNR |
| RSS | `P - PL + g` in dBm | `rsrp` or `rssi` field | RSSI includes noise+interference; RSRP is closer to paper RSS |
| BW | `high(f) - low(f)` | Channel bandwidth config | Dataset has fixed channel BW, not per-slot variable |
| CCI | Doppler from CAM velocity | Derived from `speed` GPS field | Dataset speed is absolute, not relative radial; need BS position assumption |

---

## 6. Doppler: Paper Definition vs. Common Experimental Approximations

### Paper Ground Truth

```
CCI/Doppler ← CAM velocity (10 Hz position reports) → f_d = v_rel * f_c / c
```

This is a **physical-layer derivation** and the authoritative definition.

### Known Divergence in Experiments

If the Berlin V2X dataset lacks BS-tagged position data, the following approximations are acceptable **when documented**:

| Approximation | Derivation | Divergence from Paper | Acceptability |
|--------------|-----------|----------------------|---------------|
| A1: Absolute speed proxy | `f_d ≈ v_abs * f_c / c` (use GPS `speed` field) | Uses absolute speed instead of relative radial velocity. Overestimates Doppler when VT moves tangentially to BS. | Acceptable if noted: "uses GPS speed as upper-bound proxy for relative velocity" |
| A2: SNR-coherence proxy | `ρ ≈ correlation_coefficient(SNR_{t}, SNR_{t-1})` | Confounds Doppler with all SNR variation sources (shadowing, interference, PU activity). NOT a clean Doppler measure. | **Use only as supplementary evidence, not primary CCI.** Must explain why paper's CAM-based CCI cannot be replicated with this dataset. |
| A3: Static BS assumption | Assume BS at dataset recording site centroid; compute relative velocity from GPS track | Requires knowing/estimating BS locations for Berlin V2X. The dataset is vehicle-to-vehicle, so BS positions are not native. | Best approximation if BS positions can be reasonably estimated from measurement campaign metadata. |

**Rule**: When the experiment uses an approximation, the experiment code's docstring MUST cite which approximation is used and why the paper definition cannot be replicated with the available data.

---

## 7. Path Loss Model

### 3GPP UMi-Street Canyon (TR 36.814)

For `f_c = 5.9 GHz`:

```
PL(d) = 20*log10(4π*f_c/c) + 10*n*log10(d/d_0)   [dB]
```

where:
- `d_0 = 10 m` (reference distance)
- `n = 3.76` (path loss exponent for UMi LOS)
- LOS probability model optional for trace-driven experiments

### Implementation

```python
def umi_path_loss_db(distance_m: float, fc_hz: float = 5.9e9,
                     los: bool = True) -> float:
    c = 3.0e8
    d0 = 10.0
    n = 3.76 if los else 4.5  # UMi LOS / NLOS
    pl_d0 = 20 * np.log10(4 * np.pi * fc_hz * d0 / c)
    return pl_d0 + 10 * n * np.log10(max(distance_m, d0) / d0)
```

---

## 8. Summary: What the Experiment-Side Claude Code MUST Know

When Claude Code opens the experiment directory, it should read this file and understand:

1. **Channel gain** = Rician fading × path loss × shadowing (three separable effects)
2. **SNR** = from channel model, NOT directly from dataset RSSI
3. **RSS** = in dBm, simpler than RSSI (no noise floor mixing)
4. **CCI/Doppler** = from position/velocity, NOT from SNR correlation
5. **If the dataset can't provide a quantity**, document the approximation and explain why the paper definition is different
6. **All constants** (f_c, K_dB, σ_g, etc.) are defined here — do not change them without updating this file

---

## References

- Paper: `main.tex` §III (System Model), lines 236–298
- Notation ledger: `paper_state/notation_ledger.md`
- Field mapping: `paper_state/berlin_v2x_field_mapping.md`
- Formula reference: `revision/analysis/channel_reward_formulas_rendered.md`

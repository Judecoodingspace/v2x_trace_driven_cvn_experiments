# Notation Ledger

> **Purpose**: Single source of truth for all mathematical symbols in this paper.
> **Last updated**: YYYY-MM-DD
> **Auditor**: latex-notation-auditor

---

## Global Index Rules

| Index | Position | Meaning | Scope |
|-------|----------|---------|-------|
| `t` | Subscript | Time slot index | Whole paper |
| `i` | Superscript | VT (vehicular terminal) index | Whole paper |
| `j` | Superscript | Channel index | Whole paper |
| `k` | | (define if used) | |
| `n` | | (define if used) | |

## Style Rules

| Category | Rule | Example |
|----------|------|---------|
| Vectors | `\mathbf{lowercase}` | `\mathbf{x}_t^j` |
| Matrices | `\mathbf{UPPERCASE}` | `\mathbf{W}` |
| Scalars | Normal italic | `x`, `\gamma` |
| Sets | `\mathcal{UPPERCASE}` | `\mathcal{C}` |
| Distributions / Spaces | `\mathbb{UPPERCASE}` | `\mathbb{E}` |
| Time index | ALWAYS subscript | `x_t` ✅, `x^t` ❌ |

---

## Symbol Table

| Concept | LaTeX Symbol | Meaning | Type | Subscript Rule | Superscript Rule | First Occurrence | Notes |
|---------|-------------|---------|------|---------------|------------------|------------------|-------|
| Number of channels | `M` | Number of channels | Scalar (constant) | — | — | Sec III | |
| Number of VTs | `N` | Number of vehicular terminals | Scalar (constant) | — | — | Sec III | |
| Time slot index | `t` | Slot (time) index | Index (integer) | — | — | Sec III | ALWAYS subscript |
| Slot duration | `\Delta t` | Slot duration | Scalar (constant) | — | — | Sec III | |
| Sensing outcome | `\delta_t^{i,j}` | Sensing outcome of VT i on channel j at slot t | Scalar (binary) | Time t | VT i, channel j | Sec III | |
| DQI | `\Phi_t^{\prime j}` | Dynamic quality index of channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| Predicted idle probability | `\theta_t^{j}` | Predicted idle probability of channel j at slot t | Scalar (probability) | Time t | Channel j | Sec III | |
| Update interval | `T_{upd}` | Update interval | Scalar (constant) | — | — | Sec III | |
| Validity time | `T_{stat}` | Validity time of statistical descriptors | Scalar (constant) | — | — | Sec III | |
| SNR indicator | `\gamma_t^{j}` | SNR indicator for channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| Channel power gain | `h_t^{j}` | Channel power gain of channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| Nominal transmit power | `P_t^{j}` | Nominal transmit power of channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| Noise PSD | `\mu_0` | Noise power spectral density | Scalar (constant) | — | — | Sec III | |
| Bandwidth | `B_t^{j}` | Bandwidth of channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| RSS indicator | `\xi_t^{j}` | Received signal strength indicator for channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| Path loss | `PL_t^{j}` | Large-scale path loss of channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| Fading effects | `g_t^{j}` | Shadowing and/or small-scale fading effects | Scalar | Time t | Channel j | Sec III | |
| Upper frequency | `\mathrm{high}(f_t^{j})` | Upper frequency limit of channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| Lower frequency | `\mathrm{low}(f_t^{j})` | Lower frequency limit of channel j at slot t | Scalar | Time t | Channel j | Sec III | |
| Historical feature sequence | `\mathbf{X}_t^{j}` | Historical feature sequence | Vector | Time t | Channel j | Sec III | |
| Quality data matrix | `\mathbf{U}` | Quality data matrix | Matrix | — | — | Sec III | |
| Learnable embedding matrix | `\mathbf{W_L}` | Learnable embedding matrix | Matrix | — | — | Sec III | |
| Positional encoding | `\mathbf{\overline U}` | Positional encoding matrix | Matrix | — | — | Sec III | |
| *(Add rows as new symbols are discovered)* | | | | | | | |

---

## Conflict Log

| Date | Symbol | Issue | Resolution | Status |
|------|--------|-------|------------|--------|
| | | | | |

---

## Notes

- The time index `t` MUST always appear as a subscript. Any instance of `t` as a superscript (e.g., `x^t`) is a violation and must be corrected.
- VT index `i` is conventionally a superscript: `\delta_t^{i,j}`.
- Channel index `j` is conventionally a superscript: `\Phi_t^{\prime j}`, `\theta_t^{j}`, `\gamma_t^{j}`.
- Vectors use `\mathbf{}` (bold lowercase), matrices use `\mathbf{}` (bold uppercase).

# 2026-06-10 Berlin Cellular-DQI v9 CCI Future-Stability Audit

## 实验身份

- 运行编号：`berlin_cellular_dqi_downlink_v9_cci_future_stability_audit`
- 实验目的：验证 CCI 是否更适合作为未来 DQI 稳定性因子，而不是当前吞吐拟合的普通并列特征。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit.py`

## 实验设置

最终运行命令：

```powershell
python -m src.experiments.berlin_cellular_dqi_downlink_v9_cci_future_stability_audit
```

固定设置：

- future horizon：1 秒、3 秒、5 秒。
- 主分析 horizon：3 秒。
- split：timestamp-safe chronological 70/30 fallback。
- 基础 DQI：`snr_bandwidth_rule`、`ridge_snr_bw`。
- CCI-aware scorer：硬乘法惩罚、软乘法惩罚、`ridge_snr_bw_cci`、`ridge_snr_bw_cci_interactions`。
- CCI 分层：low/mid/high coherence，其中 low coherence 对应 high Doppler/high speed。
- 稳定性标签：future throughput decay、drop >20 Mbps、stable abs change <=10 Mbps。
- CI：整体 paired delta 使用 1000 次 timestamp-group bootstrap；CCI decay gap 使用 1000 次 candidate-row bootstrap。
- 跨信道检查：top-8 `channel_id` leave-channel-out Ridge/rule 诊断。

## 产物

- `results/logs/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_predictions.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_metrics.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_paired_delta_ci.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_stability_by_cci.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_instant_dqi_cci_interaction.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_cci_decay_gap_ci.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_channel_holdout.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_paper_table.csv`

## 主要结果

3 秒 future ranking 中：

| 对比 | 指标 | delta | 95% CI |
| --- | --- | ---: | --- |
| `ridge_snr_bw_cci - ridge_snr_bw` | Top-1 future gain | -0.07 Mbps | [-0.17, 0.04] |
| `ridge_snr_bw_cci_interactions - ridge_snr_bw` | Top-1 future gain | +0.47 Mbps | [0.17, 0.80] |
| `ridge_snr_bw_cci_interactions - ridge_snr_bw` | Mean regret | -0.47 Mbps | [-0.81, -0.16] |

5 秒 future ranking 中：

| 对比 | 指标 | delta | 95% CI |
| --- | --- | ---: | --- |
| `ridge_snr_bw_cci_interactions - ridge_snr_bw` | Top-1 future gain | +0.56 Mbps | [0.18, 0.99] |
| `ridge_snr_bw_cci_interactions - ridge_snr_bw` | Mean regret | -0.56 Mbps | [-0.95, -0.16] |

同等瞬时 DQI bin 下，low CCI 相对 high CCI 的 3 秒 drop >20 Mbps 风险更高：

| Instant DQI bin | drop20 delta | 95% CI |
| --- | ---: | --- |
| low | +0.041 | [0.028, 0.055] |
| mid | +0.091 | [0.071, 0.111] |
| high | +0.132 | [0.107, 0.159] |

同等瞬时 DQI bin 下，low CCI 的 3 秒 stable <=10 Mbps rate 更低：

| Instant DQI bin | stable10 delta | 95% CI |
| --- | ---: | --- |
| low | -0.169 | [-0.200, -0.141] |
| mid | -0.242 | [-0.272, -0.209] |
| high | -0.244 | [-0.277, -0.212] |

## 解释

CCI 作为普通线性并列特征并不稳定：`ridge_snr_bw_cci` 相对 `ridge_snr_bw` 的 3 秒 Top-1 delta 为 -0.07 Mbps，CI 跨 0。

CCI 作为交互或稳定性修正项更合理：`ridge_snr_bw_cci_interactions` 在 3 秒和 5 秒 future ranking 中显著降低 regret，但 MAE 略差，说明它更像排序/鲁棒性修正，而不是校准拟合改进。

CCI 的机制证据更强：在相同 `SNR+BW` 瞬时 DQI 分位内，low CCI 的 drop >20 Mbps 风险显著更高，stable <=10 Mbps rate 显著更低。这个结果支持把 CCI 写成 future-stability factor。

## 风险与边界

top-8 channel leave-channel-out 诊断没有稳定复现 `ridge_snr_bw_cci_interactions` 的 Top-1 收益，多数 channel 的 delta 接近 0，少数为负。因此当前结果支持“CCI 影响未来稳定性”，但还不能强支持“CCI-aware scorer 已经具备跨信道泛化优势”。

论文中更稳妥的写法是：DQI 主体使用 `BW+SNR`；CCI 作为 future stability / coherence moderator，通过交互或鲁棒性修正进入扩展模型。Transformer 或时序模型只有在进一步证明跨时间、跨信道鲁棒性收益后才适合进入主方法。

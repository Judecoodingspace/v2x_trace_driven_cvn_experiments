# 2026-06-10 Berlin Cellular-DQI v10 Temporal CCI Robustness

## 实验身份

- 运行编号：`berlin_cellular_dqi_downlink_v10_temporal_cci_robustness`
- 实验目的：验证历史时序窗口是否能显著提高 CCI 影响下的 future-DQI 稳定性预测，并判断是否有必要继续实现 Transformer。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness.py`

## 实验设置

最终运行命令：

```powershell
python -m src.experiments.berlin_cellular_dqi_downlink_v10_temporal_cci_robustness
```

固定设置：

- future horizon：3 秒、5 秒、10 秒。
- 主分析 horizon：3 秒。
- split：timestamp-safe chronological 70/30 fallback。
- 历史窗口：10 秒、30 秒、60 秒。
- 历史统计按 `device + channel_id` 严格过去窗口构造，rolling window 使用 `closed="left"`，不包含当前样本或未来样本。
- 静态基线：`snr_bandwidth_rule`、`ridge_snr_bw`、`ridge_snr_bw_cci_interactions`。
- temporal rule：过去 30/60 秒 target 均值，缺失时回退到 `snr_bandwidth_rule`。
- temporal model：`ridge_temporal_30s`、`ridge_temporal_all`。
- paired CI：1000 次 timestamp-group bootstrap。
- 跨信道检查：top-8 `channel_id` leave-channel-out 诊断。

## 产物

- `results/logs/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_predictions.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_metrics.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_paired_delta_ci.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_stratified_metrics.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_history_coverage.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_channel_holdout.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_paper_table.csv`

## 历史覆盖率

3 秒 horizon 的测试集历史覆盖率：

| Window | Rows with history | Share | Mean count | Median count |
| --- | ---: | ---: | ---: | ---: |
| 10 s | 13,957 / 14,278 | 0.978 | 8.83 | 10 |
| 30 s | 13,974 / 14,278 | 0.979 | 22.11 | 30 |
| 60 s | 13,988 / 14,278 | 0.980 | 34.43 | 35 |

说明当前数据确实支持历史窗口建模，不是多数样本无历史的伪时序实验。

## 主要结果

3 秒 future ranking 中：

| 模型 | MAE | Spearman | Top-1 gain |
| --- | ---: | ---: | ---: |
| `ridge_snr_bw` | 0.0896 | 0.7377 | 23.81 Mbps |
| `ridge_snr_bw_cci_interactions` | 0.0902 | 0.7324 | 24.28 Mbps |
| `hist_target_mean_30s_fallback` | 0.0577 | 0.8245 | 28.14 Mbps |
| `ridge_temporal_30s` | 0.0457 | 0.8977 | 28.74 Mbps |
| `ridge_temporal_all` | 0.0411 | 0.9117 | 28.95 Mbps |

相对 v9 静态 CCI interaction 基线：

| 对比 | Horizon | Top-1 delta | 95% CI | Regret delta | 95% CI |
| --- | ---: | ---: | --- | ---: | --- |
| `ridge_temporal_30s - ridge_snr_bw_cci_interactions` | 3 s | +4.46 Mbps | [4.00, 4.93] | -4.46 Mbps | [-4.92, -4.02] |
| `ridge_temporal_all - ridge_snr_bw_cci_interactions` | 3 s | +4.67 Mbps | [4.22, 5.14] | -4.67 Mbps | [-5.11, -4.19] |
| `ridge_temporal_30s - ridge_snr_bw_cci_interactions` | 5 s | +4.41 Mbps | [3.91, 4.90] | -4.41 Mbps | [-4.90, -3.95] |
| `ridge_temporal_all - ridge_snr_bw_cci_interactions` | 10 s | +4.80 Mbps | [4.22, 5.41] | -4.80 Mbps | [-5.40, -4.22] |

3 秒 CCI 分层中，`ridge_temporal_all` 相对 `ridge_snr_bw_cci_interactions` 均有明显收益：

| CCI stratum | Static Top-1 gain | Temporal Top-1 gain |
| --- | ---: | ---: |
| low coherence / high Doppler | 19.49 Mbps | 22.73 Mbps |
| mid coherence | 21.55 Mbps | 26.04 Mbps |
| high coherence / low Doppler | 28.00 Mbps | 33.67 Mbps |

## 跨信道诊断

top-8 channel leave-channel-out 的 3 秒 delta 均值：

| 对比 | Mean Top-1 delta | Positive channels |
| --- | ---: | ---: |
| `ridge_temporal_30s - ridge_snr_bw_cci_interactions` | +2.07 Mbps | 6 / 8 |
| `ridge_temporal_all - ridge_snr_bw_cci_interactions` | +2.27 Mbps | 6 / 8 |
| `snr_bandwidth_rule_soft_cci_penalty - snr_bandwidth_rule` | -0.10 Mbps | 3 / 8 |

temporal model 的跨信道平均收益为正，但仍有 2 个 channel 为负，因此不能写成已经稳定解决跨信道泛化。

## 结论

历史窗口特征显著提升 future-DQI ranking 和校准指标，且收益远大于 v9 中单纯 CCI interaction 的收益。这说明 CCI/未来稳定性问题确实更适合放在 temporal robustness 任务中，而不是静态 DQI 拟合任务中。

下一步可以实现 Transformer，但它必须以 `ridge_temporal_all`、`ridge_temporal_30s` 和 `hist_target_mean_30s_fallback` 为强基线，而不是只和 `BW+SNR` 比较。

## 风险与边界

v10 使用历史吞吐统计，因此它不再是纯 instantaneous DQI scorer。论文中必须区分：

- instantaneous DQI：`BW+SNR`。
- CCI-aware static extension：`BW+SNR+CCI interaction`。
- temporal robustness model：使用历史 `SNR/CCI/throughput` 序列或摘要预测 future stability。

如果论文主线强调“轻量可部署的静态 DQI”，v10 只能作为时序鲁棒性补充。如果论文需要保留 Transformer，v10 提供了更合理的任务定义和强基线。

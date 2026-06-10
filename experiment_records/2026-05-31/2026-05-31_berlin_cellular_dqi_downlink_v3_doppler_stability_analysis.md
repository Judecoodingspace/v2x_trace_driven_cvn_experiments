# 2026-05-31 Berlin Cellular-DQI v3 Doppler Stability Analysis

## 实验身份

- 运行编号：`berlin_cellular_dqi_downlink_v3_doppler_stability_analysis`
- 实验目的：在 v3 future labels 上把 CCI/Doppler 作为未来质量稳定性的条件变量分析，而不是作为普通 DQI 拟合特征。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_downlink_v3_doppler_stability_analysis.py`

## 分析定义

DQI 稳定性在本实验中定义为当前吞吐到未来吞吐的保持程度：

- `abs_change = |future_throughput - current_throughput|`
- `drop_gt_20mbps = future_throughput < current_throughput - 20 Mbps`
- `retention_ratio = future_throughput / current_throughput`

CCI/Doppler 不再作为拟合输入特征，而作为分层变量：

- `low_coherence_high_doppler`
- `mid_coherence`
- `high_coherence_low_doppler`

## 产物

- `reports/tables/2026-05-31_v3_future_stability_cci/berlin_cellular_dqi_downlink_v3_doppler_stability_analysis_stability_by_cci.csv`
- `reports/tables/2026-05-31_v3_future_stability_cci/berlin_cellular_dqi_downlink_v3_doppler_stability_analysis_stability_by_speed.csv`
- `reports/tables/2026-05-31_v3_future_stability_cci/berlin_cellular_dqi_downlink_v3_doppler_stability_analysis_quality_cci_interaction.csv`
- `reports/tables/2026-05-31_v3_future_stability_cci/berlin_cellular_dqi_downlink_v3_doppler_stability_analysis_correlations.csv`
- `reports/figures/cellular/2026-05-31_v3_future_stability_cci/berlin_cellular_dqi_downlink_v3_doppler_stability_analysis_drop_by_cci.{png,pdf}`
- `reports/figures/cellular/2026-05-31_v3_future_stability_cci/berlin_cellular_dqi_downlink_v3_doppler_stability_analysis_quality_cci_interaction.{png,pdf}`

## 3 秒主结果

| CCI/Doppler stratum | Rows | Mean Doppler | Mean abs change | Drop >20 Mbps | Stable <=10 Mbps | Current-future Pearson |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low coherence / high Doppler | 4,256 | 226.78 Hz | 16.37 Mbps | 0.1438 | 0.4908 | 0.8711 |
| mid coherence | 3,477 | 112.30 Hz | 13.49 Mbps | 0.1044 | 0.5522 | 0.9012 |
| high coherence / low Doppler | 6,545 | 9.87 Hz | 9.26 Mbps | 0.0617 | 0.6996 | 0.9615 |

当前 DQI 高的样本中，Doppler 的影响更明显：

| Current DQI bin | CCI/Doppler stratum | Drop >20 Mbps |
| --- | --- | ---: |
| high current DQI | low coherence / high Doppler | 0.3346 |
| high current DQI | mid coherence | 0.2647 |
| high current DQI | high coherence / low Doppler | 0.1323 |

## 结论

该分析支持把 CCI/Doppler 解释为 future-DQI 稳定性变量：低 coherence / 高 Doppler 条件下，当前质量到未来质量的变化更大，drop risk 更高，current-future 相关性更低。

这比“把 CCI 当作普通特征拟合 DQI”更符合机制解释，也更适合论文叙述。

# 2026-06-10 Berlin Cellular-DQI Candidate Pool v8 RSS Bias Diagnostics

## 实验身份

- 运行编号：`berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics`
- 实验目的：在 v7 `window_current` K=10 candidate pool 上诊断 RSS/RSRP 加入 `BW+SNR` 后性能下降的原因。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics.py`

## 实验设置

最终运行命令：

```powershell
python -m src.experiments.berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics
```

固定设置：

- evaluation track：`window_current`
- pool mode：`same_device_window`
- 候选窗口：900 秒
- 候选数：K=10
- 标签：候选观测时刻 current throughput
- 模型：Ridge
- paired CI：1000 次 candidate-group bootstrap

分层诊断：

- `bandwidth_stratum`：same-bandwidth / different-bandwidth。
- `anchor_device`：pc1、pc2、pc3、pc4。
- `anchor_channel_group`：高频 anchor channel_id + other。
- `base_selected_age_bin`：以 `ridge_bw_snr` 选中候选年龄分层。

## 产物

- `results/logs/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_config.json`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_metrics.json`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_predictions.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_metrics.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_paired_delta_ci.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_strata_metrics.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_strata_delta_ci.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_rss_bias_summary.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_paper_table.csv`

## 主要结果

整体对比：

| 对比 | 指标 | delta | 95% CI |
| --- | --- | ---: | --- |
| `ridge_bw_snr_rss - ridge_bw_snr` | Top-1 gain | -7.58 Mbps | [-8.20, -6.98] |
| `ridge_bw_snr_rss - ridge_bw_snr` | Mean regret | +7.58 Mbps | [6.99, 8.14] |
| `ridge_bw_snr_rss - ridge_bw_snr` | NDCG@5 | -0.0137 | [-0.0156, -0.0117] |

分层诊断：

| 分层 | stratum | Top-1 delta | 95% CI | RSS effect |
| --- | --- | ---: | --- | --- |
| bandwidth | same-bandwidth | -8.12 Mbps | [-9.06, -7.27] | negative |
| bandwidth | different-bandwidth | -6.61 Mbps | [-7.14, -6.13] | negative |
| base selected age | 0 s | -0.01 Mbps | [-0.42, 0.37] | unstable |
| base selected age | 60-300 s | -7.10 Mbps | [-8.24, -6.03] | negative |
| base selected age | 300-600 s | -17.59 Mbps | [-19.66, -15.77] | negative |
| base selected age | 600-900 s | -60.29 Mbps | [-67.32, -53.27] | negative |

## 结论

在 v7 K=10 route-window candidate benchmark 上，RSS/RSRP 加入 `BW+SNR` 后整体显著降低 Top-1 gain、增加 regret，并降低 NDCG@5。

RSS 的负效应在候选年龄较大时明显增强；当 `ridge_bw_snr` 选择 age=0 的当前候选时，RSS delta 不稳定且接近 0。这说明 RSS/RSRP 更容易受到历史窗口候选过时、设备/小区偏置或空间位置变化影响。

论文中不应把 RSS 写成稳定增益特征。推荐表述为：RSS/RSRP 是物理相关但在当前 trace-augmented historical candidate pool 中边际贡献不稳定，SNR+BW 是更稳健的轻量 DQI ranking scorer。

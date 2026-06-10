# 2026-06-10 Berlin Cellular-DQI v8 RSS Future Contribution

## 实验身份

- 运行编号：`berlin_cellular_dqi_downlink_v8_rss_future_contribution`
- 实验目的：在 v3/v6 原始 future-stability benchmark 上复核 RSS/RSRP 对 DQI 的边际贡献，尤其比较加入 RSS 前后的 `SNR+BW` 组合。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_downlink_v8_rss_future_contribution.py`

## 实验设置

最终运行命令：

```powershell
python -m src.experiments.berlin_cellular_dqi_downlink_v8_rss_future_contribution
```

固定设置：

- 主 horizon：3 秒。
- split：沿用 timestamp-safe chronological 70/30 fallback。
- 模型：Ridge。
- RSS 字段：`rss_dbm`，来自 `PCell_RSRP_max`，是 RSRP-derived RSS proxy，不是 RSSI。
- paired CI：1000 次 timestamp-group bootstrap。

## 产物

- `results/logs/berlin_cellular_dqi_downlink_v8_rss_future_contribution_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_predictions.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_metrics.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_paired_delta_ci.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_paper_table.csv`

## 主要结果

| 对比 | 指标 | delta | 95% CI |
| --- | --- | ---: | --- |
| `ridge_snr_rss_bw - ridge_snr_bw` | MAE | -0.00019 | [-0.00159, -0.00091] |
| `ridge_snr_rss_bw - ridge_snr_bw` | Top-1 future gain | -3.51 Mbps | [-4.22, -2.81] |
| `ridge_snr_rss_bw - ridge_snr_bw` | Mean regret | +3.51 Mbps | [2.90, 4.17] |

`ridge_snr_bw` 的 Top-1 future gain 为 +23.81 Mbps；加入 RSS 后 `ridge_snr_rss_bw` 降为 +20.29 Mbps。

## 结论

在原始 future-stability benchmark 上，RSS/RSRP 可以轻微改善 MAE，但会显著降低 Top-1 future selection gain 并增加 regret。因此，当前数据不支持把 RSS 写成稳定的 DQI 排序增益特征。

论文中更稳妥的表述是：RSS/RSRP 具有物理意义，但在当前 Berlin cellular PCell 数据中与 SNR/BW 存在冗余或偏置，边际贡献主要表现为校准残差信息，而不是更好的 Top-1 选择收益。

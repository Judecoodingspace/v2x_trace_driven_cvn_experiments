# 2026-05-31 Berlin Cellular-DQI Downlink v6 Feature Subset Future Stability

## 实验身份

- 运行编号：`berlin_cellular_dqi_downlink_v6_feature_subset_future_stability`
- 实验目的：验证单个特征与若干特征组合对 3 秒 future DQI 的独立预测能力，判断多特征融合是否有必要。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability.py`

## 实验设置

本轮基于 v3 future-stability pipeline，但把模型扩展为 feature-subset 对照。

最终运行命令：

```powershell
python -m src.experiments.berlin_cellular_dqi_downlink_v6_feature_subset_future_stability --horizons 3 --max-mlp-iter 25 --max-mlp-train-rows 20000 --bootstrap-samples 1000
```

说明：

- 本轮只运行主 horizon 3 秒，用于回答当前计划中的 future-gain 主问题。
- MLP 使用固定随机种子下的 20,000 行训练上限；Ridge 和规则 baseline 使用完整训练集。
- bootstrap CI 使用预计算 timestamp-group 重采样，保留 MAE、ranking accuracy、top-1 future gain、mean regret 的 CI；Spearman 保留点估计。

## Feature Subsets

测试的主要组合：

- `snr_only`
- `rss_only`
- `bandwidth_only`
- `cci_only`
- `snr_rss`
- `snr_bw`
- `rss_bw`
- `snr_rss_bw`
- `snr_bw_cci`
- `snr_rss_bw_cci`
- CCI interaction：`snr_db_x_cci`、`rss_dbm_x_cci`、`bandwidth_mhz_x_cci`
- CCI penalty：`model_score * cci`

## 产物

指标：

- `results/logs/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_predictions.csv`

表格：

- `reports/tables/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_group_sizes.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_bandwidth_strata.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_cci_speed_strata.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_candidate_audit.csv`

## 3 秒主结果

| 方法 | Spearman | Ranking accuracy | Top-1 future gain | Mean regret | MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge bandwidth only | 0.5200 | 0.8146 | +26.37 Mbps | 3.56 Mbps | 0.1073 |
| Bandwidth-only rule | 0.5200 | 0.8146 | +26.37 Mbps | 3.56 Mbps | 0.7090 |
| Ridge SNR+BW | 0.7377 | 0.7825 | +23.81 Mbps | 6.12 Mbps | 0.0896 |
| SNR+BW rule | 0.7343 | 0.7687 | +23.68 Mbps | 6.25 Mbps | 0.2310 |
| MLP SNR+RSS+BW+CCI | 0.5941 | 0.7837 | +22.68 Mbps | 7.25 Mbps | 0.1123 |
| Ridge SNR+RSS+BW | 0.6836 | 0.7410 | +20.29 Mbps | 9.64 Mbps | 0.0894 |
| Ridge SNR+RSS+BW+CCI | 0.6775 | 0.7389 | +20.23 Mbps | 9.70 Mbps | 0.0898 |
| Ridge SNR only | 0.6320 | 0.6190 | +13.89 Mbps | 16.04 Mbps | 0.0944 |
| Ridge RSS only | 0.5499 | 0.6227 | +9.20 Mbps | 20.72 Mbps | 0.0960 |

Bootstrap CI 重点：

| 方法 | Top-1 future gain | 95% CI |
| --- | ---: | --- |
| Ridge bandwidth only | +26.37 Mbps | [25.54, 27.26] |
| Bandwidth-only rule | +26.37 Mbps | [25.54, 27.26] |
| Ridge SNR+BW | +23.81 Mbps | [22.94, 24.76] |
| SNR+BW rule | +23.68 Mbps | [22.77, 24.65] |
| MLP SNR+RSS+BW+CCI | +22.68 Mbps | [21.77, 23.58] |
| Ridge SNR+RSS+BW+CCI | +20.23 Mbps | [19.28, 21.29] |

## 结论

v6 不支持“多特征 DQI 在 future top-1 gain 上优于 bandwidth-only”的结论。主 horizon 3 秒下，带宽单特征仍是最强 top-1 future-gain 选择器。

但是 v6 也说明不能只看 top-1 gain：`ridge_snr_bw` 的 Spearman 和 MAE 明显优于 bandwidth-only，说明 SNR+BW 对连续 future-DQI 校准更有意义；只是转成 top-1 选择收益时，带宽仍然主导。

CCI 作为普通特征或乘法 penalty 在 v6 中没有稳定提升。当前应把 CCI 写成条件性 future-stability 变量，而不是 DQI 的必然强特征。

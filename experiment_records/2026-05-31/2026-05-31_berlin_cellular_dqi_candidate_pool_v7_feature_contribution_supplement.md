# 2026-05-31 Berlin Cellular-DQI Candidate Pool v7 Feature Contribution Supplement

## 实验身份

- 运行编号：`berlin_cellular_dqi_candidate_pool_v7_feature_contribution_supplement`
- 实验目的：在 v7 的 `window_current` K=10 candidate pool 上补全特征排列组合，用于论文中的特征贡献表。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_candidate_pool_v7_feature_contribution_supplement.py`

## 实验设置

只使用 `window_current` track。该 track 更符合论文中“多候选信道排序”的叙述，但需要明确它是 trace-augmented route-window candidate benchmark，不是同步多小区测量。

补充组合包括：

- 单特征：BW、SNR、RSS、CCI
- 两两组合：BW+SNR、BW+RSS、SNR+RSS、BW+CCI、SNR+CCI、RSS+CCI
- 三特征组合：BW+SNR+RSS、BW+SNR+CCI、BW+RSS+CCI、SNR+RSS+CCI
- 四特征 additive：BW+SNR+RSS+CCI
- gated：`f_theta(BW,SNR,RSS) * CCI`

## 产物

- `reports/tables/2026-05-31_v7_candidate_pool_baseline_ci/berlin_cellular_dqi_candidate_pool_v7_feature_contribution_supplement_metrics.csv`
- `reports/tables/2026-05-31_v7_candidate_pool_baseline_ci/berlin_cellular_dqi_candidate_pool_v7_feature_contribution_supplement_paper_table.csv`
- `reports/tables/2026-05-31_v7_candidate_pool_baseline_ci/berlin_cellular_dqi_candidate_pool_v7_feature_contribution_supplement_paper_table.tex`
- `reports/figures/cellular/2026-05-31_v7_candidate_pool_baseline_ci/berlin_cellular_dqi_candidate_pool_v7_feature_contribution_supplement_top1_gain.{png,pdf}`

## 主要结果

| 方法 | MSE | Pearson | Top-1 gain | Mean regret |
| --- | ---: | ---: | ---: | ---: |
| BW only | 0.0094 | 0.3691 | +36.67 Mbps | 23.87 Mbps |
| SNR only | 0.0060 | 0.6462 | +45.18 Mbps | 15.36 Mbps |
| RSS only | 0.0077 | 0.4497 | +28.87 Mbps | 31.67 Mbps |
| CCI only | 0.0095 | 0.0698 | +14.99 Mbps | 45.55 Mbps |
| BW+SNR | 0.0058 | 0.7091 | +49.57 Mbps | 10.97 Mbps |
| BW+SNR+RSS additive | 0.0061 | 0.6524 | +41.99 Mbps | 18.55 Mbps |
| BW+SNR+RSS+CCI MLP additive | 0.0056 | 0.7084 | +46.93 Mbps | 13.61 Mbps |
| BW+SNR+RSS MLP x CCI gated | 0.0076 | 0.6278 | +41.28 Mbps | 19.25 Mbps |

## 结论

在 `window_current` 多候选排序中，当前数据不支持“bandwidth-only 是最强单特征”。SNR-only 的 MSE、Pearson、Top-1 gain 均优于 BW-only。

更稳妥的论文表述是：BW 是重要特征，但在 route-window candidate pool 中不是唯一主导项；BW+SNR 是当前最强的简单可解释组合，RSS/CCI 的作用需要按相同带宽或稳定性条件分层解释。

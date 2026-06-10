# 2026-06-01 v3/v4 Dataset Comparison

本文件夹用于固定存放 v3 与 v4 数据集构成差异的 LaTeX 表格。

## 文件

- `berlin_cellular_v3_v4_dataset_difference.tex`
  - `tab:v3_v4_dataset_difference`：v3 future-stability benchmark 与 v4 candidate-pool benchmark 的构造差异。
  - `tab:v3_v4_dataset_size`：关键规模统计。

## 数据来源

- `experiment_records/2026-05-31/2026-05-31_berlin_cellular_dqi_downlink_v3_future_stability.md`
- `experiment_records/2026-05-31/2026-05-31_berlin_cellular_candidate_pool_v4.md`
- `data/processed/berlin_v2x/dqi_cellular_downlink_summary.json`
- `data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4_summary.json`
- `reports/tables/2026-05-31_v3_future_stability_cci/berlin_cellular_dqi_downlink_v3_future_stability_group_sizes.csv`

## 论文使用提醒

v3 应表述为 future-stability benchmark；v4 应表述为 trace-augmented route-window candidate-pool benchmark。v4 的 K=10 same-device-window 数据不能写成同一车辆同一时刻真实观测到 10 个候选小区。

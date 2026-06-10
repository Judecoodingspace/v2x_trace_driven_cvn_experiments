# 2026-05-31 Berlin Cellular-DQI Candidate Pool v7 Baseline CI

## 实验身份

- 运行编号：`berlin_cellular_dqi_candidate_pool_v7_baseline_ci`
- 实验目的：在 v5/v4 candidate pool 上加入 current-anchor baseline、top-k 指标、bootstrap CI、paired delta CI，并判断多候选场景下 DQI 是否只是复现当前连接或带宽规则。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_candidate_pool_v7_baseline_ci.py`

## 实验设置

最终运行命令：

```powershell
python -m src.experiments.berlin_cellular_dqi_candidate_pool_v7_baseline_ci
```

主要 track：

- `exact_future`：`exact_timestamp` 候选池，标签为 3 秒 future throughput。
- `window_current`：`same_device_window` K=10 候选池，标签为候选观测时刻当前 throughput。

新增 baseline：

- `current_anchor`：选择 anchor 当前 serving PCell。
- `min_age`：选择候选年龄最小的候选。
- `recency_rank`：按候选新鲜度排序。

新增统计：

- top-1 gain vs random
- mean/p90 regret
- top-3 oracle hit
- NDCG@3 / NDCG@5
- candidate-group bootstrap 95% CI，1000 次重采样
- paired delta CI：`left_run - right_run`
- same-bandwidth feature contrast

## 产物

指标：

- `results/logs/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_config.json`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_metrics.json`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_predictions.csv`

表格：

- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_metrics.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_topk_metrics.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_paired_delta_ci.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_candidate_audit.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_bandwidth_strata.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_age_strata.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_same_bandwidth_feature_contrast.csv`

## exact_future 结果

| 方法 | Ranking accuracy | Top-1 gain | Mean regret | NDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| bandwidth-only | 0.8113 | +26.84 Mbps | 3.08 Mbps | 0.9812 |
| MLP full | 0.8360 | +26.81 Mbps | 3.12 Mbps | 0.9839 |
| current-anchor | 0.8118 | +26.40 Mbps | 3.53 Mbps | 0.9803 |
| Ridge SNR+BW | 0.7825 | +23.81 Mbps | 6.12 Mbps | 0.9730 |
| SNR+BW rule | 0.7687 | +23.68 Mbps | 6.25 Mbps | 0.9704 |

paired delta 重点：

- `MLP full - current_anchor` 的 top-1 gain delta 为 +0.41 Mbps，95% CI 为 [0.00, 0.81]。
- `MLP full - bandwidth_only` 的 top-1 gain delta 为 -0.03 Mbps，95% CI 为 [-0.30, 0.23]。
- 因此 exact-future track 不能证明 MLP/multifeature 明显优于 bandwidth-only，只能说明相对 current-anchor 有很小收益。

## window_current 结果

| 方法 | Ranking accuracy | Top-1 gain | Mean regret | Top-3 oracle hit | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge SNR+BW+CCI | 0.5800 | +49.62 Mbps | 10.92 Mbps | 0.8218 | 0.9059 |
| Ridge SNR+BW | 0.5805 | +49.57 Mbps | 10.97 Mbps | 0.8170 | 0.9014 |
| SNR+BW rule | 0.5777 | +49.23 Mbps | 11.31 Mbps | 0.8196 | 0.9000 |
| MLP full | 0.5362 | +44.63 Mbps | 15.91 Mbps | 0.8103 | 0.8313 |
| bandwidth-only | 0.4567 | +36.67 Mbps | 23.87 Mbps | 0.6646 | 0.7491 |
| current-anchor | 0.3825 | +32.61 Mbps | 27.92 Mbps | 0.4856 | 0.6910 |

paired delta 重点：

- `Ridge SNR+BW+CCI - current_anchor` top-1 gain delta 为 +17.01 Mbps，95% CI 为 [16.34, 17.69]。
- `Ridge SNR+BW+CCI - bandwidth_only` top-1 gain delta 为 +12.95 Mbps，95% CI 为 [12.28, 13.61]。
- `Ridge SNR+BW+CCI - SNR+BW rule` top-1 gain delta 为 +0.39 Mbps，95% CI 为 [0.31, 0.47]。

这说明在 trace-augmented K=10 candidate pool 中，SNR+BW 已经明显优于 current-anchor 和 bandwidth-only；CCI 对 Ridge SNR+BW 是小幅但稳定的增益。

## Same-Bandwidth Feature Contrast

| track | feature | groups | Ranking accuracy | Top-1 gain | Mean regret |
| --- | --- | ---: | ---: | ---: | ---: |
| exact_future | SNR | 625 | 0.7152 | +12.94 Mbps | 4.17 Mbps |
| exact_future | RSS | 625 | 0.8416 | +15.35 Mbps | 1.77 Mbps |
| exact_future | CCI | 379 | 0.5646 | +3.70 Mbps | 8.28 Mbps |
| window_current | SNR | 8,693 | 0.5974 | +61.54 Mbps | 10.09 Mbps |
| window_current | RSS | 8,693 | 0.3986 | +40.69 Mbps | 30.94 Mbps |
| window_current | CCI | 8,693 | 0.2614 | +16.65 Mbps | 54.98 Mbps |

相同带宽下，SNR/RSS 仍有独立排序信号；CCI alone 明显弱，比较适合作为条件变量或稳定性修正项。

## 结论

v7 支持把 candidate-pool 主结果放在 `window_current` track：在较大候选池中，完全依赖带宽或保持当前连接都不是最优，SNR+BW 类 DQI 打分有稳定收益。

v7 不支持在 `exact_future` track 中声称多特征模型显著优于 bandwidth-only。exact-future 的最强结论是：MLP 相对 current-anchor 有小幅收益，但相对 bandwidth-only 没有显著 top-1 gain 优势。

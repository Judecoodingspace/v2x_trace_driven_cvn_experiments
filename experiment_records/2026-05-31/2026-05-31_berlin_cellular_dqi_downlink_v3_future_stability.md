# 2026-05-31 Berlin Cellular-DQI Downlink v3 Future Stability

## 实验身份

- 运行编号：`berlin_cellular_dqi_downlink_v3_future_stability`
- 实验目的：验证 CCI 是否更适合作为瞬时信道质量的未来可信度或稳定性信号，而不是普通瞬时吞吐拟合特征。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_downlink_v3_future_stability.py`

## 实验设置

本轮保持 v1/v2 的数据过滤、PCell-only 特征和 chronological split 不变。

新增 future-stability 标签：

- 主 horizon：3 秒。
- 辅助 horizon：1 秒、5 秒。
- 标签构造：在 train/test split 之后，只在同一 split 内按 `device + channel_id + timestamp+horizon` 精确匹配未来记录。
- 不做插值；没有未来记录的样本被过滤。
- 评价 target：`future_target_value`。
- ranking/gain target：`future_throughput_mbps`。

模型与 baseline：

- `weighted_future`
- `ridge_future`
- `mlp_future`
- `ridge_future_remove_cci`
- `mlp_future_remove_cci`
- `bandwidth_only`
- `max_snr`
- `max_rsrp`
- `snr_bandwidth_rule`
- `mlp_current`
- `bandwidth_only_cci_penalty`
- `snr_bandwidth_rule_cci_penalty`
- `mlp_current_cci_penalty`

最终完整运行参数：

- `--bootstrap-samples 1000`
- `--max-mlp-iter 40`
- `--horizons 1 3 5`

说明：默认 80 次 MLP 迭代的完整三 horizon 运行超过当前命令时间限制，因此最终完整产物使用 40 次迭代，并在 config 中记录。MLP 有 convergence warning，因此绝对数值需要保守解释；但 full/remove CCI 的 MLP 对比使用相同训练上限，机制对比仍可用。

## 产物

指标：

- `results/logs/berlin_cellular_dqi_downlink_v3_future_stability_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v3_future_stability_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v3_future_stability_predictions.csv`

表格：

- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_group_sizes.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_bandwidth_strata.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_candidate_audit.csv`

图片：

- `reports/figures/cellular/baseline_comparison/berlin_cellular_dqi_downlink_v3_future_stability_future_top1_gain.{eps,pdf,png}`
- `reports/figures/cellular/feature_ablation/berlin_cellular_dqi_downlink_v3_future_stability_cci_ablation.{eps,pdf,png}`
- `reports/figures/cellular/stratified_analysis/berlin_cellular_dqi_downlink_v3_future_stability_bandwidth_strata.{eps,pdf,png}`
- `reports/figures/cellular/evaluation_diagnostics/berlin_cellular_dqi_downlink_v3_future_stability_bootstrap_ci.{eps,pdf,png}`
- `reports/figures/cellular/evaluation_diagnostics/berlin_cellular_dqi_downlink_v3_future_stability_group_sizes.{eps,pdf,png}`

## 数据有效性

| horizon | train future rows | test future rows | test ranking groups |
| ---: | ---: | ---: | ---: |
| 1 秒 | 35,319 | 15,032 | 4,794 |
| 3 秒 | 34,031 | 14,278 | 4,336 |
| 5 秒 | 32,897 | 13,603 | 3,960 |

候选语义审计：

- 全数据 `timestamp + device` group 数为 51,450。
- `timestamp + device` 下候选数大于等于 2 的 group 数为 0。
- `timestamp + device` 最大候选数为 1。

因此 v3 仍不能写成“同一 VT 同时选择多个小区”的严格接入选择实验，只能写成同 timestamp PCell 观测记录的近似 ranking 评估。

## 3 秒主结果

| 方法 | Spearman | Ranking accuracy | Top-1 future gain | Mean regret | P90 regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted future | 0.7486 | 0.8609 | +27.48 Mbps | 2.45 Mbps | 5.90 Mbps |
| MLP future | 0.7472 | 0.8395 | +26.80 Mbps | 3.13 Mbps | 9.65 Mbps |
| MLP future remove CCI | 0.7062 | 0.7685 | +21.12 Mbps | 8.81 Mbps | 34.25 Mbps |
| Ridge future | 0.6775 | 0.7389 | +20.23 Mbps | 9.70 Mbps | 39.70 Mbps |
| Ridge future remove CCI | 0.6836 | 0.7410 | +20.29 Mbps | 9.64 Mbps | 39.60 Mbps |
| bandwidth-only | 0.5200 | 0.8146 | +26.37 Mbps | 3.56 Mbps | 11.80 Mbps |
| SNR+bandwidth rule | 0.7343 | 0.7687 | +23.68 Mbps | 6.25 Mbps | 23.90 Mbps |
| MLP current x CCI | 0.7291 | 0.8409 | +26.88 Mbps | 3.05 Mbps | 9.16 Mbps |

Bootstrap CI 重点：

| 方法 | 指标 | 点估计 | 95% CI |
| --- | --- | ---: | --- |
| MLP future | Spearman | 0.7472 | [0.7387, 0.7555] |
| MLP future remove CCI | Spearman | 0.7062 | [0.6972, 0.7151] |
| MLP future | Top-1 future gain | +26.80 Mbps | [25.96, 27.61] |
| MLP future remove CCI | Top-1 future gain | +21.12 Mbps | [20.17, 22.10] |
| bandwidth-only | Top-1 future gain | +26.37 Mbps | [25.52, 27.22] |
| MLP current x CCI | Top-1 future gain | +26.88 Mbps | [26.08, 27.71] |

## 结果解释

v3 与 v2 的关键差异是：当标签从当前瞬时吞吐换成未来 3 秒吞吐时，CCI 在 MLP 中表现出明显贡献。MLP future 的 Spearman 为 0.7472，remove CCI 后降到 0.7062；Top-1 future gain 从 +26.80 Mbps 降到 +21.12 Mbps；mean regret 从 3.13 Mbps 增加到 8.81 Mbps。

这个结果支持一个更谨慎的机制解释：CCI 不适合作为简单线性加性特征，但可能对非线性模型判断未来链路质量稳定性有帮助。

但是不能夸大 CCI。Ridge future remove CCI 略好于 Ridge future，说明 CCI 在线性模型里没有稳定正贡献。`bandwidth_only` 的 Top-1 future gain 仍达到 +26.37 Mbps，接近 MLP future。因此，v3 不能写成“CCI 或 MLP 显著超过带宽 baseline 的选择收益”，更适合写成“CCI 改善 MLP 的未来排序一致性和降低 remove CCI 后的 regret 风险”。

## 分层观察

3 秒主 horizon 下，同带宽 group 和不同带宽 group 的表现不同：

| stratum | 方法 | ranking groups | Spearman | Top-1 future gain | Mean regret |
| --- | --- | ---: | ---: | ---: | ---: |
| same bandwidth | MLP future | 625 | 0.5628 | +11.22 Mbps | 5.89 Mbps |
| same bandwidth | MLP future remove CCI | 625 | 0.5170 | +14.22 Mbps | 2.89 Mbps |
| same bandwidth | bandwidth-only | 625 | 0.1471 | +7.02 Mbps | 10.10 Mbps |
| different bandwidth | MLP future | 3,711 | 0.7654 | +29.43 Mbps | 2.66 Mbps |
| different bandwidth | MLP future remove CCI | 3,711 | 0.6768 | +22.28 Mbps | 9.81 Mbps |
| different bandwidth | bandwidth-only | 3,711 | 0.6316 | +29.63 Mbps | 2.45 Mbps |

CCI 的收益主要体现在总体和 different-bandwidth groups 中；same-bandwidth group 里 remove CCI 的 Top-1 gain 和 regret 反而更好。因此下一步不能只报告总体均值，必须继续做 failure case 和分层机制分析。

## 当前论文可写结论

- 可以写：future-stability 实验显示，CCI 在 MLP future model 中对未来 3 秒吞吐排序有明显贡献。
- 可以写：CCI 的贡献不是稳定线性加性效应；Ridge 结果不支持 CCI 的线性贡献。
- 可以写：bandwidth-only 在未来 Top-1 选择中仍是强 baseline。
- 必须保守写：CCI 的有效性主要体现为非线性未来稳定性信号，而不是普遍有效的瞬时质量特征。
- 不能写：当前实验已经验证真实同一 VT 的多小区选择。

## 下一步

1. 对 v3 做 failure case 分析，重点比较 MLP future 和 MLP future remove CCI 的大 regret group。
2. 检查 CCI 贡献是否与速度区间、带宽差异、SNR/RSRP 冲突有关。
3. 将 v2 当前吞吐 DQI 和 v3 未来稳定性 DQI 分开写入论文实验表，避免混淆瞬时质量和时间可信度。

# 2026-05-30 Berlin Cellular-DQI Downlink v2 Baseline CI

## 实验身份

- 运行编号：`berlin_cellular_dqi_downlink_v2_baseline_ci`
- 实验目的：补强 v1 cellular-DQI 主结果可信度，检查 learned DQI 是否优于强 single-feature rule baseline，并给出 bootstrap confidence interval。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 代码入口：`src/experiments/berlin_cellular_dqi_downlink_v2_baseline_ci.py`

## 实验设置

本轮保持 v1 的数据、特征、标签和 split 不变：

- 数据：Berlin V2X cellular PCell A3D downlink datarate。
- 标签：`target_value = datarate / target_datarate`。
- 划分：timestamp-safe chronological 70/30。
- ranking 单位：timestamp group。
- ranking 有效条件：group size >= 2。

本轮新增：

- `bandwidth_only`
- `max_snr`
- `max_rsrp`
- `snr_bandwidth_rule`
- timestamp-group bootstrap 95% confidence interval，1000 次重采样
- train/test group-size 分布表

## 产物

指标：

- `results/logs/berlin_cellular_dqi_downlink_v2_baseline_ci_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v2_baseline_ci_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v2_baseline_ci_predictions.csv`

表格：

- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_group_sizes.csv`

图片：

- `reports/figures/cellular/baseline_comparison/berlin_cellular_dqi_downlink_v2_baseline_ci_top1_gain.{eps,pdf,png}`
- `reports/figures/cellular/baseline_comparison/berlin_cellular_dqi_downlink_v2_baseline_ci_regret.{eps,pdf,png}`
- `reports/figures/cellular/evaluation_diagnostics/berlin_cellular_dqi_downlink_v2_baseline_ci_bootstrap_ci.{eps,pdf,png}`
- `reports/figures/cellular/evaluation_diagnostics/berlin_cellular_dqi_downlink_v2_baseline_ci_group_sizes.{eps,pdf,png}`

## Group-size 结果

| split | group size = 1 | group size = 2 | group size = 3 | group size = 4 | group size >= 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 1,223 | 13,652 | 880 | 1,212 | 0 |
| test | 5,313 | 5,061 | 0 | 0 | 0 |

测试集中所有有效 ranking group 都是 size 2。因此当前 ranking 结果仍应写成 two-candidate ranking validation，不能写成复杂多候选信道选择验证。

## 主指标

| 方法 | Spearman | Ranking accuracy | Top-1 gain vs random | Mean regret |
| --- | ---: | ---: | ---: | ---: |
| Weighted-DQI | 0.7581 | 0.8577 | +26.14 Mbps | 2.42 Mbps |
| MLP-DQI | 0.7717 | 0.8510 | +25.56 Mbps | 2.99 Mbps |
| Ridge-DQI | 0.6996 | 0.7295 | +18.83 Mbps | 9.72 Mbps |
| bandwidth-only | 0.5076 | 0.8091 | +24.91 Mbps | 3.64 Mbps |
| SNR+bandwidth rule | 0.7547 | 0.7728 | +22.66 Mbps | 5.90 Mbps |
| max-SNR | 0.6624 | 0.6270 | +13.91 Mbps | 14.64 Mbps |
| max-RSRP | 0.5716 | 0.6374 | +9.57 Mbps | 18.99 Mbps |

## Bootstrap CI 重点结果

| 方法 | 指标 | 点估计 | 95% CI |
| --- | --- | ---: | --- |
| Weighted-DQI | Top-1 gain | +26.14 Mbps | [25.45, 26.79] |
| MLP-DQI | Top-1 gain | +25.56 Mbps | [24.84, 26.30] |
| bandwidth-only | Top-1 gain | +24.91 Mbps | [24.19, 25.70] |
| SNR+bandwidth rule | Top-1 gain | +22.66 Mbps | [21.91, 23.45] |
| MLP-DQI | Spearman | 0.7717 | [0.7645, 0.7790] |
| SNR+bandwidth rule | Spearman | 0.7547 | [0.7458, 0.7625] |

## 结果解释

v2 最重要的发现是：bandwidth-only 已经是很强的 selection baseline。它的 Top-1 gain 为 +24.91 Mbps，接近 Weighted-DQI 和 MLP-DQI。这说明 cellular PCell A3D throughput ranking 中，带宽单变量本身具有很强选择能力。

MLP-DQI 的 Spearman 明确高于 SNR+bandwidth rule，说明 learned DQI 在全局排序相关性上仍有优势。但 Top-1 gain 相比 bandwidth-only 的提升较小，且 bootstrap CI 有重叠。因此，论文中不能强写“learned DQI 在选择收益上显著优于 bandwidth-only”。更稳妥的结论是：多特征 DQI 能提供更好的整体排序一致性，但当前 two-candidate selection gain 的主要贡献很大程度来自 bandwidth。

Weighted-DQI 的 Top-1 gain 最高，但 MAE 很差，因此它仍应被解释为排序打分器，而不是校准预测器。

## 当前论文可写结论

- 可以写：真实 cellular trace 支持 PCell 特征构造 throughput-DQI。
- 可以写：bandwidth 是 throughput-DQI 中最强、最稳定的特征之一。
- 可以写：MLP-DQI 在 Spearman 排序相关性上优于强 rule baseline。
- 必须保守写：Top-1 gain 上 learned DQI 相比 bandwidth-only 的增益有限。
- 不能写：当前实验已经证明复杂 learned DQI 明显优于所有简单规则。

## 下一步

下一轮应转向 CCI future-stability 实验，构造未来吞吐或吞吐稳定性标签，检验 CCI 是否应作为瞬时质量的可信度、有效期或惩罚项。

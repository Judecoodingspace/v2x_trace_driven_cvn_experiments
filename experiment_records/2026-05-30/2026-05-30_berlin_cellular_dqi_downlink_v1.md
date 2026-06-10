# 2026-05-30 Berlin Cellular-DQI Downlink v1

## 实验身份

- 运行编号：`berlin_cellular_dqi_downlink_v1`
- 实验目的：使用公开真实 Berlin V2X cellular 下行 trace 验证基站端 DQI。
- 输入文件：`data/raw/BerlinV2X/cellular_dataframe.parquet`
- 处理后样本：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 数据摘要：`data/processed/berlin_v2x/dqi_cellular_downlink_summary.json`

## 实验契约

本实验测试 PCell 信号质量和带宽特征是否能够预测并排序真实测得的下行吞吐。

必需数据过滤条件：

- `scenario == "A3D"`
- `direction == "downlink"`
- `measured_qos == "datarate"`

特征映射：

- `snr_db = max(PCell_SNR_1, PCell_SNR_2)`
- `rss_dbm = PCell_RSRP_max`
- `bandwidth_mhz = PCell_Downlink_bandwidth_MHz`
- `cci = absolute-speed Doppler proxy`
- `channel_id = PCell_Cell_ID + PCell_Downlink_frequency + PCell_Downlink_bandwidth_MHz`

标签：

- `target_kind = "throughput"`
- `target_value = datarate / target_datarate`，裁剪到 `[0, 1]`
- `throughput_mbps = datarate / 1e6`

## 数据构造结果

| 项目 | 数值 |
| --- | ---: |
| cellular 原始表总行数 | 207,434 |
| A3D/downlink/datarate 行数 | 65,802 |
| 因必需字段缺失移除行数 | 14,352 |
| 最终处理后行数 | 51,450 |
| 设备 | pc1、pc2、pc3、pc4 |
| 唯一 channel_id 数 | 224 |
| 带宽取值 | 5、15、20 MHz |
| CCI 范围 | 0.34254 到 1.0 |

设备行数：

| 设备 | 行数 |
| --- | ---: |
| pc1 | 19,092 |
| pc2 | 8,770 |
| pc3 | 14,115 |
| pc4 | 9,473 |

## 划分结果

原计划划分方式是 device holdout：使用 pc1/pc2/pc3 训练，使用 pc4 测试。

但是 pc4-only 测试集中每个 timestamp 只有一个候选，ranking 指标会失效。因此本轮运行使用 timestamp-safe chronological 70/30 回退。

| 划分项目 | 数值 |
| --- | --- |
| 实际划分 | chronological 70/30 |
| 回退原因 | pc4 holdout 有 0 个多候选 timestamp group |
| 训练行数 | 36,015 |
| 测试行数 | 15,435 |
| 有效 ranking group 数 | 5,061 |

测试集 ranking group size：

| group size | 数量 | 占比 |
| ---: | ---: | ---: |
| 1 | 5,313 | 51.21% |
| 2 | 5,061 | 48.79% |
| 3 | 0 | 0.00% |
| >=5 | 0 | 0.00% |

只有 group size 2 参与 ranking 指标。因此当前 ranking 任务有意义，但难度相对简单。

## 主指标

| 方法 | MAE | Spearman | Ranking accuracy | Top-1 gain vs random | Mean regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted-DQI | 0.2436 | 0.7581 | 0.8577 | +26.52 Mbps | 2.42 Mbps |
| Ridge-DQI | 0.0853 | 0.6996 | 0.7295 | +19.22 Mbps | 9.72 Mbps |
| MLP-DQI | 0.0920 | 0.7717 | 0.8510 | +25.95 Mbps | 2.99 Mbps |

解释：

- MLP-DQI 是当前最强 learned ranking model。
- Weighted-DQI 是很强的手工排序基线，但数值校准较差。
- Ridge-DQI 在三个 full-feature 模型中数值校准最好。

## 消融结果

| Ridge 变体 | MAE | Spearman | Ranking accuracy | Top-1 gain vs random | 解释 |
| --- | ---: | ---: | ---: | ---: | --- |
| Full Ridge-DQI | 0.0853 | 0.6996 | 0.7295 | +19.22 Mbps | 参考结果 |
| Remove SNR | 0.0909 | 0.5987 | 0.6965 | +14.50 Mbps | SNR 对排序和收益有帮助。 |
| Remove RSS | 0.0851 | 0.7523 | 0.7769 | +22.79 Mbps | RSS 在当前划分下可能冗余或带来负向线性影响，需要 single-feature 检查。 |
| Remove bandwidth | 0.0879 | 0.6522 | 0.6534 | +13.86 Mbps | bandwidth 对选择有明显贡献。 |
| Remove CCI | 0.0850 | 0.7044 | 0.7352 | +19.60 Mbps | 当前 CCI proxy 的边际贡献弱或不稳定。 |

## 结果解释

最强证据来自 bandwidth 特征 $B$：去掉 `bandwidth_mhz` 后，ranking accuracy 和 Top-1 gain 都明显下降。

CCI 结果较弱。由于去掉 CCI 不会让 Ridge-DQI 变差，论文中不能声称本轮 v1 实验证明了 Doppler-aware CCI 的有效性。更稳妥的说法是：当前实验记录并分析了一个 mobility-related CCI proxy，但其边际贡献有限。

Weighted-DQI 结果很重要：一个简单的手工加权分数已经有很强排序能力。这意味着后续如果要声称 learned DQI 有优势，必须和 lightweight rule 充分比较，不能只和 random selection 比。

## 未解决风险

- 当前没有强 cross-device generalization 证据，因为 device holdout 对 ranking 无效。
- 当前 ranking group 全部是 size 2，ranking accuracy 可能高估真实多候选选择难度。
- 当前没有 bootstrap confidence interval。
- 当前没有 single-feature baseline，因此尚不清楚 MLP-DQI 是否主要利用 bandwidth 或某个强单变量。

## 下一步最小实验

1. 增加 bandwidth-only、max-SNR、max-RSRP baselines。
2. 增加 Spearman、ranking accuracy、Top-1 gain 的 bootstrap confidence interval。
3. 增加 group-size-aware reporting，并保留 v1 ranking group 只有 size 2 的限制说明。

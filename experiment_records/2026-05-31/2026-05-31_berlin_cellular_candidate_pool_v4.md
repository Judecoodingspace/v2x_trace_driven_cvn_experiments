# 2026-05-31 Berlin Cellular Candidate Pool v4

## 数据扩充身份

- 运行编号：`berlin_cellular_candidate_pool_v4`
- 目的：在不生成虚假标签的前提下，把 Berlin cellular PCell 数据扩充为多候选 ranking benchmark。
- 输入文件：`data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- 输出文件：`data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4.parquet`
- 构造脚本：`src/data/berlin_cellular_candidate_pool_v4.py`

## 构造原则

本轮只使用真实观测行作为候选，不对 SNR、RSRP、带宽、CCI 或吞吐标签做随机扰动。

构造顺序：

1. 先沿用 cellular v1/v2/v3 的 chronological 70/30 split。
2. 在 train/test split 内部分别构造候选池。
3. 不允许跨 split 查找候选。
4. 所有候选的 `target_value` 和 `throughput_mbps` 均来自真实观测行。
5. future label 使用同一 `device + channel_id` 在候选观测时间后 3 秒的真实记录，不插值。

## 候选池类型

已生成两类候选池：

- `exact_timestamp`：严格同 timestamp 观测候选，保留为真实 baseline。
- `same_device_window`：同一设备在最近 900 秒内观测过的候选，每个 `channel_id` 取距离 anchor 最近的一条真实观测，固定 K=10。

`fleet_window` 暂未物化。原因是逐 anchor 构造 fleet-window 数据在当前命令时间限制内过慢。脚本保留 `--include-fleet-window` 和 `--audit-fleet-window` 参数，后续可单独运行。

## 产物

数据：

- `data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4.parquet`
- `data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4_summary.json`

表格：

- `reports/tables/berlin_cellular_candidate_pool_v4_audit.csv`
- `reports/tables/berlin_cellular_candidate_pool_v4_group_sizes.csv`
- `reports/tables/berlin_cellular_candidate_pool_v4_candidate_age.csv`

流程图：

- `Mermaid/2026-05-31/cellular_candidate_pool_expansion_overview.mmd`

## 主要规模

| 项目 | 数值 |
| --- | ---: |
| 原始 PCell 样本行数 | 51,450 |
| v4 candidate pool 行数 | 406,600 |
| v4 candidate group 总数 | 62,856 |
| same-device K=10 candidate group 总数 | 35,515 |
| same-device K=10 train groups | 22,010 |
| same-device K=10 test groups | 13,505 |
| same-device K=10 行数 | 355,150 |

## 候选年龄

same-device K=10 候选池的候选年龄如下：

| 指标 | 数值 |
| --- | ---: |
| median candidate_age_sec | 231 秒 |
| P90 candidate_age_sec | 578 秒 |
| max candidate_age_sec | 900 秒 |

年龄分布说明：

- 每个 K=10 group 中，1 个候选通常是 anchor 当前 serving PCell，因此年龄为 0。
- 大部分候选来自过去 60 到 600 秒。
- 没有候选超过 900 秒窗口。

## 可用性审计

same-device window 的可构造性如下：

| split | window | K | eligible anchors | eligible share |
| --- | ---: | ---: | ---: | ---: |
| train | 600s | 10 | 13,988 | 38.84% |
| test | 600s | 10 | 8,664 | 56.13% |
| train | 900s | 10 | 22,010 | 61.11% |
| test | 900s | 10 | 13,505 | 87.50% |
| train | 1800s | 10 | 27,398 | 76.07% |
| test | 1800s | 10 | 13,660 | 88.50% |

因此 900 秒窗口是一个折中选择：候选数量足够，候选年龄仍受控。

## 重要限制

v4 不是严格的“同一 VT 同一时刻观测到 10 个小区”数据集。

更准确的定义是：

基于同一设备近期真实 PCell 观测构造的 trace-augmented multi-candidate benchmark。

论文中不能写：

- 同一 VT 同时观测 10 个候选小区。
- v4 等价于真实多小区 handover decision。

论文中可以写：

- 我们构造了一个基于真实 PCell trace 的 route-window candidate pool。
- 每个候选的信道特征和吞吐标签均来自真实观测。
- 该 benchmark 用于评估 DQI 在较大候选池中的排序能力。

## Future label 注意事项

same-device K=10 candidate pool 的 future label 覆盖率较低，约 9.3%。

原因是许多历史候选是该 channel 在窗口内最后一次出现的观测，之后 3 秒未必仍有同一 `device + channel_id` 记录。

因此 v4 当前更适合做当前吞吐多候选 ranking；若要做 future-stability，多候选标签策略需要单独设计。

## 下一步

1. 基于 v4 candidate pool 跑多候选 ranking 实验。
2. 新增 Top-3 gain、NDCG@3、NDCG@5、mean regret、P90 regret。
3. 分 candidate age、bandwidth strata、group source 报告结果。
4. 如需网络侧候选池，再单独运行 `--include-fleet-window` 版本或实现更快的 fleet-window 构造。

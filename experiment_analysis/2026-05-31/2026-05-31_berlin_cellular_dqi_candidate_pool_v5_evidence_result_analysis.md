## 2026-05-31 `berlin_cellular_dqi_candidate_pool_v5_evidence`

本轮分析对象是 Berlin Cellular-DQI v5 candidate-pool evidence 实验。它承接 v4 构造的 trace-augmented candidate pool，目标不是替代 v3 的 future-stability 实验，而是回答两个更具体的问题：第一，同 timestamp 的未来 3 秒 QoS 证据是否仍然成立；第二，基于同一设备 900 秒历史窗口构造的 K=10 候选池能否提供更接近多候选排序的评估证据。

### 已读取材料与缺失项

已读取材料：

- `results/logs/berlin_cellular_dqi_candidate_pool_v5_evidence_config.json`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v5_evidence_metrics.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v5_evidence_spectral_efficiency.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v5_evidence_candidate_audit.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v5_evidence_bandwidth_strata.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v5_evidence_age_strata.csv`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v5_evidence_predictions.csv`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v5_evidence_metrics.json`
- `data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4_summary.json`
- `experiment_records/2026-05-31_berlin_cellular_candidate_pool_v4.md`
- `concept_explanations/2026-05-30_cellular_dqi_terms.md`
- `experiment_records/current_status.md`
- `experiment_records/experiment_index.md`

补充计算：

- 从 `predictions.csv` 重新计算了 wrong-group rate、large-regret rate、Top-3 oracle hit、NDCG@3、NDCG@5 和 selected/oracle candidate age，用于弥补 v5 输出表没有 top-k ranking 指标的问题。

缺失材料：

- 未发现 `experiment_contract.md`，因此本轮继续以 v4 记录、v5 config、metrics 和 candidate audit 作为契约代理。
- 未发现独立 `run_log.md`、`train.log`、`eval.log`，无法审计完整命令行和训练过程重试。
- `current_status.md` 和 `experiment_index.md` 尚未登记 v5，项目状态文档仍停留在 v3/v4。
- v5 没有生成 bootstrap CI 表，因此统计稳定性只能报告点估计和补充的 deterministic group-level 诊断。
- v5 没有输出独立 Top-3/NDCG 表，本分析中的 Top-3/NDCG 是基于 predictions 重新计算，不是脚本持久化产物。
- 未发现 current-anchor / keep-current-cell baseline；这会限制对 same-device window K=10 结果的工程解释。

## 1. 实验目标复述

- 实验编号：`berlin_cellular_dqi_candidate_pool_v5_evidence`
- 核心假设：v4 构造的真实观测候选池可以把 cellular-DQI 从二候选 timestamp ranking 推进到更大的 K=10 trace-augmented candidate ranking，同时保留一条同 timestamp future-QoS 证据链。
- 对应失败模式：v2/v3 的测试有效 ranking group 全部退化为 size 2，无法支撑多候选排序；v4 只构造候选池，还没有模型指标。
- 对应论文论点：DQI 可以作为候选链路/资源的排序打分器；在更大候选池中，DQI 排序应优于随机选择和简单单变量规则。
- baseline：Weighted-DQI、Ridge-DQI、MLP-DQI、bandwidth-only、max-SNR、max-RSRP、SNR+bandwidth rule、SNR+bandwidth x CCI penalty，以及 Ridge feature ablation。
- 本轮改动：同时评估 `exact_future` 和 `window_current` 两个 track；加入 spectral-efficiency 辅助评价、bandwidth strata 和 candidate-age strata。
- 应保持不变的变量：Berlin cellular A3D/PCell-only，四个特征 `snr_db`、`rss_dbm`、`bandwidth_mhz`、`cci`，chronological 70/30 fallback，seed = 42，v4 候选池的 split 内构造和真实观测标签约束。

## 2. 实验设置一致性检查

| 检查项 | 契约要求 | 实际设置 | 是否一致 | 风险说明 |
| --- | --- | --- | --- | --- |
| 数据集 | v4 candidate pool，来自 Berlin cellular A3D/PCell downlink | 输入为 `dqi_cellular_candidate_pool_v4.parquet` | 一致 | v4 本身是 trace-augmented benchmark，不是真实同步多小区观测 |
| split | 沿用 v1-v4 chronological 70/30 fallback，并在 split 内构造候选 | v4 summary 记录 pc4 holdout 失败后回退 chronological 70/30；candidate pool split 内构造 | 一致 | 仍不能支持 cross-device generalization |
| exact_future track | 同 timestamp observed PCell group，使用未来 3 秒 QoS | `pool_mode=exact_timestamp`，`target=future_target_value_3s`，`ranking=future_throughput_mbps_3s` | 一致 | 测试有效 group 全部 size 2 |
| window_current track | same-device route-window K=10 当前 QoS 排序 | `pool_mode=same_device_window`，`target=target_value`，`ranking=throughput_mbps` | 一致 | 不是同步候选，也不是 future-QoS ranking |
| window future claim | 若 future group size >= 2 为 0，则禁止声明 window future ranking | candidate audit 显示 test `future_groups_size_ge_2 = 0` | 一致 | 不能写 K=10 future selection |
| 特征字段 | PCell SNR、RSRP、带宽、CCI | `snr_db`、`rss_dbm`、`bandwidth_mhz`、`cci` | 一致 | CCI 仍是 absolute-speed Doppler proxy |
| 标签 | exact future 用未来吞吐；window current 用当前观测吞吐 | config 与 metrics 表一致 | 一致 | 两个 track 的 label semantics 不同，不能直接混写 |
| baseline | 需要 strong rule 和 learned baseline | rule、Weighted/Ridge/MLP、CCI penalty、Ridge ablation 均有 | 基本一致 | 缺少 current-anchor baseline |
| MLP 设置 | 可训练 learned baseline | `max_mlp_iter=25`，window MLP train rows capped at 50,000 | 部分一致 | exact/window MLP 均有 convergence warning，不能强称 MLP 已充分优化 |
| 评价指标 | 校准、排序、Top-1 gain、regret、分层 | MAE/MSE/Pearson/Spearman/ranking/Top-1/regret、bandwidth/age/spectral 表均有 | 基本一致 | 没有 bootstrap CI、没有脚本输出 NDCG@3/@5 |
| 谱效率 | 作为带宽控制辅助评价 | config 明确不是 primary training target | 一致 | 不能把 spectral-efficiency 当主标签结论 |
| 结果登记 | 实验索引应反映最新主实验 | `current_status.md` 和 `experiment_index.md` 未登记 v5 | 不一致 | 项目状态文档需要更新，否则论文整理时容易遗漏 v5 |

结论：v5 的配置与 v4 后续实验目标基本一致，但两个 track 的语义边界必须严格区分。`exact_future` 是二候选 future-QoS 证据；`window_current` 是 K=10 route-window 当前 QoS 排序证据，不是 K=10 future ranking，也不是同步多小区选择。

## 3. 数据划分与评估有效性

### 3.1 当前划分方式

基础 split 仍是 timestamp-safe chronological 70/30 fallback。v4 候选池在 train/test split 内分别构造，因此没有跨 split 查找历史候选的直接泄漏。`exact_future` 在 split 内使用同一 `device + channel_id` 未来 3 秒真实记录作为标签，不插值。`window_current` 使用 same-device 900 秒窗口，每个 anchor 选 K=10 个历史真实 PCell 候选，测试集 13,505 个 group、135,050 行。

### 3.2 可以支撑的结论

- 可以支撑：在同 timestamp 二候选 future-QoS 设定下，带宽和加权/学习分数能获得稳定 Top-1 future gain。
- 可以支撑：在 same-device route-window K=10 当前 QoS 候选池中，SNR+bandwidth rule、Ridge remove RSS、CCI penalty rule 等 lightweight scorer 明显优于随机选择。
- 可以支撑：v4/v5 候选池确实把测试 ranking 从 size=2 扩展到了固定 K=10，但这是 trace-augmented candidate benchmark。
- 可以支撑：bandwidth-only 在 K=10 window-current 中不再足够强，SNR+bandwidth 或去除 RSS 的 Ridge 明显更好。

### 3.3 不能支撑的结论

- 不能支撑 cross-device 或 cross-cell generalization，因为 split 不是 device/cell holdout。
- 不能支撑同一 VT 同一时刻真实观测 10 个小区并做接入选择。
- 不能支撑 K=10 future-QoS ranking，因为 window-current 测试集中 future group size >= 2 为 0。
- 不能支撑 MLP 是 v5 的 strongest model；它在 window-current 中输给多个 rule/ablation scorer。
- 不能支撑 CCI 在 v5 中有效；Ridge remove CCI 几乎不变，CCI penalty 没有带来稳定 Top-1/regret 优势。

### 3.4 论文表述建议

论文中应写成：“我们进一步构造了一个基于同一设备历史真实 PCell 观测的 route-window K=10 candidate benchmark，用于评估 DQI 在更大候选池中的当前 QoS 排序能力。” 不应写成：“我们已经验证同一车辆同步观测 10 个候选小区时的 future handover decision。”

## 4. Ranking group / evaluation group 难度分析

`exact_future` 测试集在去除无 future label 后有 9,942 个 group，其中 4,336 个 group 可用于 ranking；这些有效 group 全部是 size 2。

| group size | 数量 | 占比 | 对实验难度的影响 |
| ---: | ---: | ---: | --- |
| 1 | 5,606 | 56.39% | 无法排序，被排除 |
| 2 | 4,336 | 43.61% | 全部有效 ranking group，仍是二候选 |
| 3 | 0 | 0.00% | 无三候选压力 |
| 4 | 0 | 0.00% | 无四候选压力 |
| >=5 | 0 | 0.00% | 不能代表复杂候选池 |

`window_current` 测试集有 13,505 个 group，全部固定为 K=10。

| group size | 数量 | 占比 | 对实验难度的影响 |
| ---: | ---: | ---: | --- |
| 1 | 0 | 0.00% | 无单候选退化 |
| 2 | 0 | 0.00% | 不再是二候选 |
| 3 | 0 | 0.00% | 无 |
| 4 | 0 | 0.00% | 无 |
| 10 | 13,505 | 100.00% | 固定十候选，明显比 v2/v3 难 |

`window_current` 的多候选难度更充分，但候选年龄是关键风险。测试集 candidate age 均值为 258.9 秒，P90 为 573 秒，最大为 900 秒。该 track 的 Top-1 gain 能反映 trace-augmented pool 上的当前吞吐排序收益，但不能直接解释为实时可测候选选择收益。

## 5. 核心指标对比

### 5.1 exact_future：同 timestamp 二候选 future-QoS

| 方法 | MAE | Spearman | Ranking accuracy | Top-1 future gain | Mean regret | P90 regret | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Weighted-DQI | 0.2350 | 0.7486 | 0.8609 | +27.48 Mbps | 2.45 Mbps | 5.90 Mbps | Top-1 最强，但校准差 |
| bandwidth-only | 0.7090 | 0.5200 | 0.8113 | +26.84 Mbps | 3.08 Mbps | 11.30 Mbps | 仍是极强 baseline |
| MLP-DQI | 0.1038 | 0.7138 | 0.8360 | +26.81 Mbps | 3.12 Mbps | 9.80 Mbps | 与 bandwidth-only Top-1 几乎相同 |
| SNR+bandwidth rule | 0.2310 | 0.7343 | 0.7687 | +23.68 Mbps | 6.25 Mbps | 23.90 Mbps | 全局排序强于 MLP，但 Top-1 较弱 |
| SNR+bandwidth x CCI | 0.1800 | 0.6976 | 0.7698 | +23.70 Mbps | 6.23 Mbps | 23.67 Mbps | CCI penalty 未提升主指标 |
| Ridge-DQI | 0.0898 | 0.6775 | 0.7389 | +20.23 Mbps | 9.70 Mbps | 39.70 Mbps | 校准好但选择弱 |
| max-SNR | 0.3821 | 0.6320 | 0.6190 | +13.89 Mbps | 16.04 Mbps | 59.57 Mbps | 单 SNR 不足 |
| max-RSRP | 0.4733 | 0.5499 | 0.6227 | +9.20 Mbps | 20.72 Mbps | 86.40 Mbps | 单 RSRP 不足 |

该 track 与 v3 的主要结论一致：二候选 future-QoS 中 bandwidth-only 仍然强，Weighted/MLP 的选择收益只比 bandwidth-only 略高。不同 bandwidth group 中，Weighted-DQI 和 bandwidth-only 的 Top-1 结果完全一致，说明相当一部分收益仍由带宽主导。

### 5.2 window_current：same-device route-window K=10 当前 QoS

| 方法 | MAE | Spearman | Ranking accuracy | Top-1 current gain | Mean regret | P90 regret | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Ridge remove RSS | 0.0437 | 0.7216 | 0.5800 | +49.62 Mbps | 10.92 Mbps | 37.86 Mbps | Top-1/regret 最强，说明 RSS 在 Ridge 中有负作用 |
| SNR+bandwidth rule | 0.0978 | 0.6773 | 0.5777 | +49.23 Mbps | 11.31 Mbps | 38.30 Mbps | 最强 lightweight rule |
| SNR+bandwidth x CCI | 0.0699 | 0.6613 | 0.5836 | +48.18 Mbps | 12.35 Mbps | 41.00 Mbps | accuracy 略高，但 gain/regret 不如 SNR+bandwidth |
| max-SNR | 0.3296 | 0.6041 | 0.5074 | +45.18 Mbps | 15.36 Mbps | 49.80 Mbps | 比 bandwidth-only 强 |
| MLP-DQI | 0.0572 | 0.6161 | 0.5362 | +44.63 Mbps | 15.91 Mbps | 57.80 Mbps | 未超过强 rule |
| Ridge-DQI | 0.0429 | 0.7337 | 0.4880 | +41.99 Mbps | 18.54 Mbps | 49.60 Mbps | Spearman 高但 Top-1 弱 |
| Weighted-DQI | 0.3965 | 0.6848 | 0.5266 | +40.75 Mbps | 19.79 Mbps | 52.30 Mbps | 排序有用但不校准 |
| bandwidth-only | 0.8074 | 0.5326 | 0.4567 | +36.67 Mbps | 23.87 Mbps | 64.50 Mbps | K=10 下明显不够 |
| max-RSRP | 0.4951 | 0.5239 | 0.2926 | +28.87 Mbps | 31.67 Mbps | 74.00 Mbps | 弱 baseline |

这个 track 的关键变化是：在 K=10 候选池中，bandwidth-only 不再接近最优；SNR+bandwidth rule 和 Ridge remove RSS 明显更强。与此同时，MLP 没有成为 strongest learned baseline，且两个 MLP track 均有 convergence warning，因此不能把 v5 写成 learned DQI 相对 rule baseline 的胜利。

### 5.3 Top-k 与 NDCG 补充

`window_current` 的 Top-3/NDCG 是本分析从 predictions 重新计算，脚本尚未持久化输出。

| 方法 | Top-3 oracle hit | NDCG@3 | NDCG@5 | wrong rate | regret > 30 Mbps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge remove RSS | 0.8218 | 0.8776 | 0.9059 | 42.00% | 13.68% |
| SNR+bandwidth rule | 0.8196 | 0.8769 | 0.8999 | 42.23% | 13.82% |
| SNR+bandwidth x CCI | 0.8204 | 0.8680 | 0.8898 | 41.64% | 14.89% |
| max-SNR | 0.8134 | 0.8550 | 0.8787 | 49.26% | 20.86% |
| MLP-DQI | 0.8103 | 0.8192 | 0.8313 | 46.39% | 21.61% |
| bandwidth-only | 0.6646 | 0.7258 | 0.7491 | 54.34% | 28.73% |

Top-k 结果强化了同一个判断：v5 的 K=10 当前 QoS 排序中，强 rule 和 Ridge ablation 比 MLP 更可靠。

## 6. Baseline 充分性检查

| baseline | 是否已有 | 作用 | 是否必要 | 缺失风险 |
| --- | --- | --- | --- | --- |
| random baseline | 已通过 group mean 期望体现 | 计算 Top-1 gain vs random | 必要 | 无 |
| bandwidth-only | 已有 | 检查是否只利用带宽 | 必要 | K=10 中证明其不够强 |
| max SNR | 已有 | 检查信噪比单变量 | 必要 | 无 |
| max RSRP | 已有 | 检查接收功率单变量 | 必要 | 无 |
| SNR+bandwidth rule | 已有 | 强轻量容量代理 | 必要 | 当前是最强 baseline 之一 |
| SNR+bandwidth x CCI | 已有 | 检查 CCI penalty 是否有帮助 | 必要 | 当前帮助不稳定 |
| Weighted-DQI | 已有 | 手工 DQI 排序基线 | 必要 | 校准差 |
| Ridge/Linear | 已有 | 校准和消融解释 | 必要 | Top-1 与 Spearman 有冲突 |
| MLP learned baseline | 已有 | 非线性 learned baseline | 必要 | convergence warning，且未超过 strong rules |
| current-anchor / keep-current-cell | 未有 | 检查是否只需选择 anchor 当前 PCell | 必要 | K=10 中很多方法选择 age=0 候选，缺少该 baseline 会高估工程收益 |
| oracle upper bound | 已通过 oracle/gap/regret 体现 | 给出选择上界 | 必要 | 无 |
| bootstrap CI | 未有 | 判断模型差异稳定性 | 必要 | 不能证明方法间差异显著 |

当前 baseline 比 v3 更完整，但 `current-anchor` 缺失是 v5 的最大 baseline 风险。因为 `window_current` 每组通常包含一个 age=0 的 anchor 当前服务 PCell，而不少强方法的 selected median age 为 0 秒。没有“总是选择当前 anchor”或“选择最近候选”的 baseline，就不能判断 DQI 是否真的优于最简单的工程策略。

## 7. 指标含义分层解释

| 指标 | 衡量内容 | 适合支持的论文论点 | 不适合支持的论文论点 |
| --- | --- | --- | --- |
| MAE/MSE | DQI 数值校准 | Ridge 可作为 calibrated predictor | 不能说明 Top-1 选择最好 |
| Spearman | 全局排序一致性 | DQI 分数是否整体可排序 | 不能单独说明 oracle top 是否命中 |
| Ranking accuracy | 每组 Top-1 是否命中 oracle | 局部选择能力 | exact_future size=2 时容易偏乐观 |
| Top-1 gain | 相对随机选择的实际吞吐收益 | DQI selection 的工程收益 | 不能说明收益来自 learned model |
| Mean/P90 regret | 错选代价和长尾风险 | 失败风险是否可控 | 不能单独解释失败机制 |
| Top-3/NDCG | K=10 中 top-k 排序质量 | 多候选排序质量 | 当前不是脚本持久化指标 |
| Spectral efficiency | 控制带宽后的吞吐效率排序 | 判断是否只是 bandwidth effect | 不能替代主 QoS 标签 |
| Candidate age strata | 候选新鲜度影响 | 评估 trace-augmented pool 的可靠边界 | 不能证明同步候选选择 |

模型定位：

- calibrated predictor：Ridge-DQI 或 Ridge remove CCI，尤其 window-current MAE 约 0.043。
- ranking scorer：window-current 中 Ridge remove RSS 和 SNR+bandwidth rule 最强。
- lightweight baseline：SNR+bandwidth rule 明显强于 bandwidth-only，应作为主 baseline。
- strongest learned baseline：v5 不能给出明确 learned winner；MLP 在 Top-1 上有收益，但弱于 strong rule/ablation。
- “MAE 好但决策收益弱”的情况明显存在：Ridge full 在 window-current 中 Spearman 0.7337、MAE 0.0429，但 Top-1 gain 只有 +41.99 Mbps，低于 SNR+bandwidth rule 的 +49.23 Mbps。
- “MAE 差但 Top-1 强”的情况也存在：exact_future 的 Weighted-DQI MAE 0.2350，但 Top-1 gain 最高。

## 8. 消融实验分析

| 消融项 | 完整模型结果 | 去除后结果 | 变化 | 支持的建模结论 | 风险 |
| --- | ---: | ---: | ---: | --- | --- |
| exact_future remove SNR | Ridge gain +20.23，regret 9.70 | gain +15.10，regret 14.83 | 明显变差 | SNR 对 future-QoS Ridge 有贡献 | 仍是二候选 |
| exact_future remove RSS | Ridge Spearman 0.6775，gain +20.23 | Spearman 0.7342，gain +23.74 | 变好 | RSS 在 Ridge 中不是稳定正贡献 | 可能与 SNR/带宽共线 |
| exact_future remove bandwidth | gain +20.23，regret 9.70 | gain +13.52，regret 16.40 | 明显变差 | 带宽仍是强贡献 | bandwidth-only 太强，需保守解释 |
| exact_future remove CCI | gain +20.23，regret 9.70 | gain +20.29，regret 9.64 | 基本不变 | CCI 没有正贡献证据 | 不能支撑 v5 的 CCI 有效性 |
| window_current remove SNR | Ridge gain +41.99，regret 18.54 | gain +29.62，regret 30.91 | 大幅变差 | SNR 是 K=10 当前排序强贡献 | 与 RSS/带宽耦合 |
| window_current remove RSS | Ridge gain +41.99，regret 18.54 | gain +49.62，regret 10.92 | 明显变好 | RSS 在该线性组合中可能引入噪声 | 不等于 RSRP 无物理意义，只说明当前建模方式不稳 |
| window_current remove bandwidth | gain +41.99，regret 18.54 | gain +39.51，regret 21.03 | 变差 | 带宽仍有贡献 | same-bandwidth group 占多数，弱化了带宽消融幅度 |
| window_current remove CCI | gain +41.99，regret 18.54 | gain +41.99，regret 18.55 | 基本不变 | CCI 对当前 K=10 QoS 排序无稳定贡献 | 不能把 CCI penalty 写成机制验证 |

特征贡献排序在 v5 中更清楚：SNR 和 bandwidth 是稳健特征；RSS/RSRP 在 Ridge 中贡献不稳定；CCI 当前不支持作为有效加性特征或 penalty 特征。

## 9. 机制解释

### 观察事实

- `exact_future` 中 Weighted-DQI Top-1 future gain 为 +27.48 Mbps，bandwidth-only 为 +26.84 Mbps，MLP 为 +26.81 Mbps。
- `exact_future` 的有效 ranking group 全部 size 2。
- `window_current` 中 Ridge remove RSS 的 Top-1 gain 为 +49.62 Mbps，SNR+bandwidth rule 为 +49.23 Mbps，MLP 为 +44.63 Mbps，bandwidth-only 为 +36.67 Mbps。
- `window_current` 中 Ridge remove CCI 与 Ridge full 几乎一致。
- `window_current` 的 test group 全部是 K=10，但 candidate age P90 为 573 秒。
- MLP 在两个 track 中都有 convergence warning；window-current MLP 只使用 50,000/220,100 条训练行。

### 诊断判断

v5 解决了 v2/v3 “只有二候选 ranking”的一部分失败模式：`window_current` 确实提供了固定 K=10 的多候选排序评价。但它没有解决“真实同步多小区候选”的语义问题，也没有提供 K=10 future-QoS ranking。

在 K=10 当前 QoS 下，模型收益不再只是 bandwidth-only；SNR+bandwidth rule 和 Ridge remove RSS 明显优于 bandwidth-only。这支持多特征排序的必要性，但支持的是 lightweight scoring，而不是 MLP learned model 优势。

CCI 机制在 v5 中没有被强化。CCI penalty 的 ranking accuracy 略高，但 Top-1 gain、regret 和 NDCG 不优于 SNR+bandwidth rule；Ridge remove CCI 基本不变。因此 v5 不能作为 CCI 有效性的证据。

### 推测假设

- RSS/RSRP 可能在 same-device historical candidate pool 中引入了时间/设备/小区偏置，导致 Ridge full 的 Top-1 决策变差。
- SNR+bandwidth rule 的失败可能集中在“高 SNR 但非 oracle”的候选；补充计算中 SNR+bandwidth rule 错选时有 96.97% 选择了比 oracle 更高 SNR 的候选。
- candidate age 可能是缺失变量。当前模型没有显式使用 `candidate_age_sec`，但 window pool 候选来自 0 到 900 秒历史窗口，新鲜度可能影响候选可信度。

这些推测需要下一轮 age-aware baseline、current-anchor baseline 和分层回归验证，不能直接写成结论。

## 10. Failure case / regret analysis

### 10.1 exact_future failure case

| 方法 | 错选 group | 错选比例 | regret > 10 Mbps | regret > 30 Mbps | regret > 50 Mbps | 主要风险 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Weighted-DQI | 604 | 13.93% | 7.75% | 2.51% | 1.06% | 主要在同带宽或非带宽可解释场景错 |
| MLP-DQI | 712 | 16.42% | 9.85% | 3.41% | 1.06% | 比 Weighted 长尾略大 |
| bandwidth-only | 819 | 18.89% | 10.89% | 2.65% | 0.88% | 同带宽下无区分力 |
| SNR+bandwidth rule | 1,008 | 23.25% | 16.72% | 8.39% | 4.01% | 过度偏向 SNR+带宽组合 |
| Ridge-DQI | 1,135 | 26.18% | 19.95% | 12.38% | 7.75% | 校准目标与选择目标不一致 |

`exact_future` 的 Top-3 oracle hit 恒为 1.0，因为有效 group 全部 size 2；这个指标在该 track 中没有额外意义。

### 10.2 window_current failure case

| 方法 | 错选 group | 错选比例 | regret > 30 Mbps | regret > 50 Mbps | Top-3 oracle hit | NDCG@5 | 主要风险 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Ridge remove RSS | 5,672 | 42.00% | 13.68% | 4.35% | 0.8218 | 0.9059 | 错选时 97.14% 选择了更高 SNR 候选 |
| SNR+bandwidth rule | 5,703 | 42.23% | 13.82% | 6.33% | 0.8196 | 0.8999 | 仍会高估高 SNR 非 oracle 候选 |
| SNR+bandwidth x CCI | 5,623 | 41.64% | 14.89% | 7.38% | 0.8204 | 0.8898 | accuracy 高但 regret 长尾略差 |
| MLP-DQI | 6,265 | 46.39% | 21.61% | 11.92% | 0.8103 | 0.8313 | Top-k 和 regret 均弱于 strong rules |
| bandwidth-only | 7,338 | 54.34% | 28.73% | 16.60% | 0.6646 | 0.7491 | K=10 下单带宽规则不足 |
| max-RSRP | 9,558 | 70.77% | 39.19% | 24.55% | 0.5398 | 0.7765 | RSRP 单变量失败明显 |

当前 ranking accuracy 会掩盖 regret：例如 CCI penalty 的 accuracy 最高，但 mean regret 和 NDCG@5 均弱于 SNR+bandwidth rule 和 Ridge remove RSS。Top-1 gain 也不能单独报告，必须同时报告 P90 regret 或 NDCG。

## 11. 统计稳定性与显著性

| 指标 | 点估计 | 置信区间 / 方差 | 是否稳定 | 说明 |
| --- | ---: | ---: | --- | --- |
| exact_future Weighted Top-1 gain | +27.48 Mbps | 未输出 CI | 未知 | 点估计高于 bandwidth-only 0.64 Mbps，但没有 CI 不能证明差异稳定 |
| exact_future MLP Top-1 gain | +26.81 Mbps | 未输出 CI | 未知 | 与 bandwidth-only 几乎相同 |
| window_current Ridge remove RSS Top-1 gain | +49.62 Mbps | 未输出 CI | 未知 | 点估计最强 |
| window_current SNR+bandwidth Top-1 gain | +49.23 Mbps | 未输出 CI | 未知 | 与 Ridge remove RSS 差距很小 |
| window_current CCI penalty Top-1 gain | +48.18 Mbps | 未输出 CI | 未知 | accuracy 高但 regret 不占优 |
| window_current NDCG@5 | 0.9059 / 0.8999 | 本分析重算，无 CI | 未知 | Ridge remove RSS 与 SNR+bandwidth rule 接近 |

当前只能报告点估计，尚不能证明模型间差异具有统计稳定性。下一轮应在 v5 脚本中加入 group-level bootstrap CI 和 paired comparison，尤其比较 Ridge remove RSS、SNR+bandwidth rule、CCI penalty、MLP 和 current-anchor baseline。

## 12. 论文论点与实验支撑映射

| 论文论点 | 对应实验 | 支持程度 | 支撑证据 | 风险 | 需要补充的实验 |
| --- | --- | --- | --- | --- | --- |
| DQI 可用于较大候选池排序 | v5 window_current | 中等支持 | K=10 上 SNR+bandwidth/Ridge remove RSS Top-1 gain 约 +49 Mbps，NDCG@5 约 0.90 | 候选是历史窗口，不是同步观测 | current-anchor baseline、bootstrap CI |
| 多特征 scorer 优于 bandwidth-only | v5 window_current | 强支持 | bandwidth-only gain +36.67，SNR+bandwidth +49.23，Ridge remove RSS +49.62 | 仍需 CI | paired bootstrap |
| learned MLP 优于 lightweight rule | v5 | 当前不支持 | MLP Top-1/NDCG/regret 均弱于 SNR+bandwidth 和 Ridge remove RSS | MLP 未收敛 | 调参或多 seed 后再判断 |
| CCI penalty 有助于当前 QoS 排序 | v5 | 当前不支持 | CCI penalty accuracy 略高，但 gain/regret/NDCG 不如 SNR+bandwidth | 指标选择可能误导 | CCI 分层和 paired regret |
| v5 支持 K=10 future-QoS ranking | v5 candidate audit | 当前不支持 | same-device window test future group size >= 2 为 0 | future 标签覆盖不足 | 重新设计 window future label |
| v5 证明真实同步多小区接入选择 | v5/v4 | 当前不支持 | v4 明确是 route-window candidate pool | 候选语义限制 | 需要真实多小区或扫描数据 |
| spectral-efficiency 下模型仍有效 | v5 spectral table | 弱到中等支持 | window-current SNR+bandwidth spectral gain +2.47 Mbps/MHz，Ridge remove RSS +2.48 | 辅助目标，无 CI | 作为附录或 robustness |

## 13. 论文表述建议

### 可以较强表述的结论

- v5 将 cellular-DQI 评价从 timestamp 二候选扩展到了 fixed K=10 的 route-window candidate benchmark。
- 在 K=10 当前 QoS 排序中，SNR+bandwidth rule 和 Ridge remove RSS 明显优于 bandwidth-only，说明单带宽规则不足。
- v5 结果支持把 SNR 和 bandwidth 作为 cellular-DQI 的核心特征。

### 必须保守表述的结论

- `window_current` 只能写成 trace-augmented candidate benchmark，不能写成真实同步候选池。
- exact_future 的 future-QoS 证据仍是二候选，不应包装成复杂多候选 future selection。
- MLP 在 v5 中不是最强方法，learned DQI 的优势需要重新验证。
- CCI 在 v5 中没有稳定正贡献，只能写成需要进一步研究的移动性/可信度信号。

### 不能写的结论

- 不能写 K=10 same-device window 已验证 future QoS ranking。
- 不能写当前实验证明 cross-device/cross-cell generalization。
- 不能写同一 VT 同时观测 10 个候选小区并完成真实接入选择。
- 不能写 CCI penalty 已显著改善 DQI。

可直接用于英文论文的谨慎表达：

- "We construct a trace-augmented route-window candidate benchmark from real PCell observations to evaluate DQI-based ranking under a fixed K=10 candidate pool."
- "In this benchmark, lightweight SNR-bandwidth scoring and a Ridge variant without RSRP outperform bandwidth-only selection, indicating that bandwidth alone is insufficient for multi-candidate current-QoS ranking."
- "The route-window benchmark should not be interpreted as simultaneous multi-cell sensing or future-QoS handover validation."

## 14. 下一轮最小实验计划

| 优先级 | 下一轮实验 | 目的 | 最小改动 | 预期现象 | Go / No-Go 标准 |
| ---: | --- | --- | --- | --- | --- |
| 1 | current-anchor / recency baseline | 检查 K=10 收益是否超过“保持当前 PCell”或“选最近候选” | 在 v5 predictions 中加入 anchor age=0、min-age、recent-top baseline | 若 DQI 真有价值，应在 Top-1 gain、regret、NDCG 上超过 recency baseline | Go：SNR+bandwidth/Ridge remove RSS 稳定超过 anchor；No-Go：anchor 相当或更好 |
| 2 | v5 group bootstrap + paired comparison | 判断强 rule、Ridge ablation、MLP、CCI penalty 差异是否稳定 | 对 candidate_group_id 做 bootstrap，输出 CI 和 paired regret delta | SNR+bandwidth 与 Ridge remove RSS 差距可能不显著，但应稳定强于 bandwidth-only | Go：多特征 scorer CI 明确优于 bandwidth-only；No-Go：CI 大幅重叠 |
| 3 | age-aware / age-stratified scorer | 检查 candidate age 是否是关键缺失变量 | 加入 candidate_age_sec baseline、age penalty 或按 age <= 60/300/900 分层重报 | 如果历史候选过旧会误导，age-aware scorer 应降低 long-tail regret | Go：P90 regret 下降；No-Go：age 不改善则保留当前语义边界 |

## 15. 最终决策

- 决策：Need More Evidence，但 v5 是 candidate-pool 证据链的重要补强。
- 主要理由：v5 成功给出 K=10 route-window 当前 QoS ranking 结果，且多特征 scorer 明显强于 bandwidth-only；但缺少 current-anchor baseline、bootstrap CI，且窗口候选不是同步候选，也没有 K=10 future ranking。
- 当前最强证据：window-current 中 Ridge remove RSS Top-1 gain +49.62 Mbps、NDCG@5 0.9059；SNR+bandwidth rule Top-1 gain +49.23 Mbps、NDCG@5 0.8999，均明显强于 bandwidth-only。
- 当前最大风险：把 trace-augmented historical candidate pool 误写成实时同步多小区选择，或把 strong rule 的结果误写成 MLP/CCI 机制胜利。
- 下一步必须做的最小实验：current-anchor baseline、v5 bootstrap CI、age-aware 分层或惩罚。
- 不建议继续做的方向：不建议在 baseline 和候选语义尚未补齐前引入 Transformer、强化学习或复杂 handover policy。
- 可以写进论文的结论：K=10 trace-augmented candidate benchmark 上，多特征 DQI scorer 优于 bandwidth-only，SNR 和 bandwidth 是稳健核心特征。
- 暂时不能写进论文的结论：K=10 future-QoS ranking 已验证、真实同步多小区接入选择已验证、CCI penalty 显著有效、MLP 已击败 lightweight rules。

## 16. 简短总结

v5 值得保留为候选池补强证据。它最支持 K=10 历史窗口候选上的多特征当前 QoS 排序，最危险的误判是把它写成同步多小区或 future selection。下一步先补 current-anchor baseline 和 bootstrap CI。


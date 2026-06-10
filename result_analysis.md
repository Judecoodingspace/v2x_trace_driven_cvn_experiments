# 实验结果分析记录

## 2026-05-30 `berlin_cellular_dqi_downlink_v2_baseline_ci`

本轮分析对象是 Berlin Cellular-DQI 下行吞吐 v2 实验。分析依据根目录 `EXPERIMENT_RESULT_ANALYSIS_PROMPT.md`，重点不是复述指标，而是审计设置一致性、baseline 强度、ranking group 难度、统计稳定性和论文论点支撑范围。

### 已读取材料与缺失项

已读取材料：

- `results/logs/berlin_cellular_dqi_downlink_v2_baseline_ci_config.json`
- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_group_sizes.csv`
- `results/metrics/berlin_cellular_dqi_downlink_v2_baseline_ci_predictions.csv`
- `data/processed/berlin_v2x/dqi_cellular_downlink_summary.json`
- `experiment_records/current_status.md`
- `experiment_records/experiment_index.md`
- `experiment_records/2026-05-30_berlin_cellular_dqi_downlink_v2_baseline_ci.md`

缺失材料：

- 未发现 `experiment_contract.md`：因此本轮只能以用户给出的实验计划、`current_status.md`、v2 实验记录和 config 作为契约代理。
- 未发现 `run_log.md`、`train.log`、`eval.log`：因此无法审计完整命令行、训练过程日志和异常重试记录。
- 未发现独立 `previous best` 文件：因此 previous best 只能用 v1/v2 内部最佳结果作临时参照。
- 未发现 `EXPERIMENT_CONCEPTS.md`：因此术语解释依据现有概念文档和本轮配置，不额外扩展未记录定义。

这些缺失不影响读取本轮主指标和产物，但会限制对“实验契约完全一致”“训练过程无隐式变化”“模型差异统计显著”的强结论。

## 1. 实验目标复述

- 实验编号：`berlin_cellular_dqi_downlink_v2_baseline_ci`
- 核心假设：PCell 的 SNR、RSRP、带宽和 Doppler proxy CCI 可以构造 cellular 基站端 throughput-DQI，并且 learned DQI 应至少在排序相关性或选择收益上优于简单规则。
- 对应失败模式：v1 只有 learned model 与消融，缺少强 single-feature baseline 和置信区间，容易把 bandwidth 这类强单变量贡献误解释为多特征模型优势。
- 对应论文论点：cellular 基站端可以依据可观测链路特征评估 DQI，并为 VT 提供下行资源或小区质量排序依据。
- baseline：新增 `bandwidth_only`、`max_snr`、`max_rsrp`、`snr_bandwidth_rule`，并保留 Weighted-DQI、Ridge-DQI、MLP-DQI。
- 本轮改动：在 v1 数据、特征、标签和 split 不变的基础上，加入 rule baselines、timestamp-group bootstrap 95% CI、train/test group-size 分布审计。
- 应保持不变的变量：数据过滤条件、PCell-only 特征、`target_value = datarate / target_datarate`、timestamp-safe chronological 70/30 fallback、评价指标集合、随机种子 42。

## 2. 实验设置一致性检查

| 检查项 | 契约要求 | 实际设置 | 是否一致 | 风险说明 |
| --- | --- | --- | --- | --- |
| 数据集 | Berlin V2X cellular，`scenario == "A3D"`、downlink、datarate | 输入为 `dqi_cellular_downlink_samples.parquet`，summary 显示过滤前 A3D/downlink/datarate 65,802 行，过滤后 51,450 行 | 基本一致 | 未发现 `experiment_contract.md`，只能用记录和 summary 代替契约 |
| 特征字段 | PCell-only：SNR、RSRP、带宽、CCI | `snr_db`、`rss_dbm`、`bandwidth_mhz`、`cci` | 一致 | CCI 是 absolute-speed Doppler proxy，不是径向速度或真实干扰测量 |
| 标签 | throughput-DQI | `target_value = datarate / target_datarate`，截断到 $[0,1]$ | 一致 | 标签是瞬时吞吐归一化，不是未来稳定性标签 |
| 主 split | 优先 device holdout；若单设备测试样本过少则 chronological 70/30 | pc4 holdout 有 0 个 multi-candidate timestamp group，回退到 chronological 70/30 | 与 fallback 一致 | 不能声称 cross-device generalization |
| holdout 有效性 | 测试集需要足够 ranking group | test rows 15,435，test ranking groups 5,061 | 部分一致 | 有效 group 全部是 size 2，选择难度偏二分类 |
| 时间泄漏 | 不使用随机行切分 | config 记录 `chronological_70_30` | 基本一致 | 没有独立日志证明具体排序命令，但 config 与记录一致 |
| 输入尺寸 | full features 四维 | `snr_db`、`rss_dbm`、`bandwidth_mhz`、`cci` | 一致 | 无 |
| baseline | 需要 random、强单变量和 learned baseline | random expectation、bandwidth-only、max-SNR、max-RSRP、SNR+bandwidth rule、Weighted/Ridge/MLP 均有 | 基本一致 | 缺少 serving-cell/current-cell baseline 和 CCI-only baseline |
| random seed | 固定 seed | seed = 42 | 一致 | MLP 只有单 seed，尚不能说明多 seed 稳定性 |
| 评价指标 | MAE/MSE、Pearson/Spearman、ranking accuracy、Top-1 gain、regret、CI | 指标表和 bootstrap 表均已生成 | 一致 | Kendall 未生成，但本轮契约中不是强制产物 |
| 配置文件 | 记录特征、split、baseline、bootstrap | config JSON 已生成 | 一致 | 缺少训练日志，无法核查运行命令 |
| 是否引入额外变量 | v2 只新增 baseline 和 CI | 未改变训练特征和标签 | 一致 | baseline 改变了解释参照，不影响模型训练 |
| 隐式改动 | ranking candidate 含义需要清楚 | 当前同 timestamp 的候选主要是不同设备的 PCell 记录 | 有解释风险 | 不能等价写成“同一 VT 同时选择多个小区” |

结论：本轮设置与 v2 目标基本一致，但由于 device holdout 失败、ranking group 全部退化为二候选、候选不是严格同一 VT 的多小区选择，解释必须保守。

## 3. 数据划分与评估有效性

### 3.1 当前划分方式

当前实际划分是 timestamp-safe chronological 70/30。原计划优先使用 device holdout，例如 train pc1/pc2/pc3、test pc4；但 config 明确记录 pc4 holdout 有 0 个 multi-candidate timestamp group，低于 ranking metrics 所需的最小 100 个有效 group，因此回退到按时间排序后的 70/30。

训练行数为 36,015，测试行数为 15,435。测试集中有 10,374 个 timestamp group，其中只有 5,061 个 group 的候选数不少于 2，可以用于 ranking evaluation。

### 3.2 可以支撑的结论

- 可以支撑：在同一 Berlin cellular A3D/PCell 数据分布内，PCell 特征对 throughput-DQI 有较强预测和排序信息。
- 可以支撑：带宽是当前 throughput selection 的强单变量，不能忽略。
- 可以支撑：MLP-DQI 在全局 Spearman 排序相关性上优于 SNR+bandwidth rule。
- 可以支撑：Weighted-DQI 适合作为排序打分器，但不适合作为校准预测器。

### 3.3 不能支撑的结论

- 不能支撑 cross-device generalization，因为最终没有使用 pc4 holdout。
- 不能支撑 cross-cell generalization，因为没有严格按 unseen cell 做 holdout。
- 不能支撑 cross-scene generalization，因为只使用 A3D。
- 不能支撑“同一辆 VT 在同一时刻面对多个真实可选小区时的接入选择已经验证”，因为当前候选主要来自同 timestamp 下不同设备的 PCell 记录。
- 不能支撑 CCI 作为瞬时吞吐拟合特征显著有效；当前消融结果反而提示 CCI 在该设定下没有正贡献。

### 3.4 论文表述建议

论文中应写成：“我们在时间分离的 Berlin cellular A3D PCell trace 上验证 DQI 与下行吞吐的排序相关性和二候选选择收益。” 不应写成：“模型已经证明可跨设备、跨小区泛化，或已经完成真实 VT 多候选接入选择验证。”

## 4. Ranking group / evaluation group 难度分析

测试集 group-size 分布如下：

| group size | 数量 | 占比 | 对实验难度的影响 |
| ---: | ---: | ---: | --- |
| 1 | 5,313 | 51.21% | 无法排序，被排除在 ranking metrics 之外 |
| 2 | 5,061 | 48.79% | 全部有效 ranking group 都是二候选，任务接近二选一 |
| 3 | 0 | 0.00% | 没有三候选选择压力 |
| 4 | 0 | 0.00% | 没有四候选选择压力 |
| >=5 | 0 | 0.00% | 不能评估复杂多候选选择 |

训练集 group-size 分布为：size 1 有 1,223 个，size 2 有 13,652 个，size 3 有 880 个，size 4 有 1,212 个，size >= 5 为 0。

当前 ranking accuracy 可能被小 group size 放大。因为测试集有效 group 全部是 size 2，随机选择的命中概率天然较高，Top-1 accuracy 的解释难度低于多候选资源选择。当前 Top-1 gain 仍有意义，因为它衡量二候选中选择更高吞吐记录的收益，但不能直接推广为真实复杂候选池中的收益。

下一轮如继续报告 ranking，应分 group size 报告，或构造同一设备、多候选、候选含义更严格的 evaluation group。

## 5. 核心指标对比

这里以 `bandwidth_only` 作为强单变量 baseline。previous best 没有独立文件，因此只报告本轮内部最佳参照。

| 方法 | MAE | Spearman | Ranking accuracy | Top-1 gain vs random | Mean regret | 相对 bandwidth-only 的 Top-1 变化 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Weighted-DQI | 0.2436 | 0.7581 | 0.8577 | +26.14 Mbps | 2.42 Mbps | +1.22 Mbps | Top-1 和 regret 最强，但 MAE 差 |
| MLP-DQI | 0.0920 | 0.7717 | 0.8510 | +25.56 Mbps | 2.99 Mbps | +0.65 Mbps | Spearman 最强，选择收益略高于 bandwidth-only |
| Ridge-DQI | 0.0853 | 0.6996 | 0.7295 | +18.83 Mbps | 9.72 Mbps | -6.08 Mbps | 校准较好但选择弱 |
| bandwidth-only | 0.7155 | 0.5076 | 0.8091 | +24.91 Mbps | 3.64 Mbps | 0.00 Mbps | 极强单变量 selection baseline |
| SNR+bandwidth rule | 0.2267 | 0.7547 | 0.7728 | +22.66 Mbps | 5.90 Mbps | -2.26 Mbps | 全局排序接近 Weighted，但 Top-1 弱 |
| max-SNR | 0.4387 | 0.6624 | 0.6270 | +13.91 Mbps | 14.64 Mbps | -11.00 Mbps | SNR 单变量不足 |
| max-RSRP | 0.4739 | 0.5716 | 0.6374 | +9.57 Mbps | 18.99 Mbps | -15.34 Mbps | RSRP 单变量不足 |

指标关系说明：

- MAE 衡量数值校准。Ridge-DQI 的 MAE 最低，但 Top-1 gain 明显低于 MLP/Weighted，说明“校准好”不等于“选择好”。
- Spearman 衡量全局排序。MLP-DQI 最高，说明 learned nonlinear mapping 对整体排序有优势。
- Ranking accuracy 和 Top-1 gain 衡量局部选择。bandwidth-only 的 Top-1 gain 接近 MLP/Weighted，说明当前二候选选择中带宽贡献非常强。
- Regret 衡量错选代价。Weighted-DQI 和 MLP-DQI 的 mean regret 低，说明它们在少数错选时损失相对可控，但仍存在大 regret case。

## 6. Baseline 充分性检查

| baseline | 是否已有 | 作用 | 是否必要 | 缺失风险 |
| --- | --- | --- | --- | --- |
| random baseline | 已有 | 衡量随机二候选选择的期望吞吐 | 必要 | 无 |
| bandwidth-only | 已有 | 检查是否只是利用带宽强单变量 | 必要 | 已证明它很强 |
| max RSRP | 已有 | 检查接收功率单变量解释力 | 必要 | 无 |
| max SINR / max SNR | 已有 max-SNR | 检查信噪比单变量解释力 | 必要 | SINR 不存在，SNR 是可用代理 |
| serving-cell / current-cell | 未单独提供 | 对比“保持当前服务小区”的工程策略 | 必要但受数据限制 | 当前 PCell-only 本身已经是服务小区记录，缺少显式可选集 |
| hand-crafted weighted baseline | 已有 Weighted-DQI | 提供轻量规则型 DQI | 必要 | MAE 差，不能当 calibrated predictor |
| Ridge / Linear baseline | 已有 | 解释线性可拟合性和消融 | 必要 | 无 |
| MLP learned baseline | 已有 | 检查非线性 learned DQI | 必要 | 只有单 seed |
| oracle upper bound | 已在指标中用 oracle throughput/gap 表示 | 给出选择上界 | 必要 | 没有作为单独方法行，但足够计算 regret |
| CCI-only baseline | 未有 | 检查 Doppler proxy 单变量是否有独立信号 | 建议补充 | 当前无法判断 CCI 是弱、冗余还是构造不合适 |

当前 baseline 比 v1 充分得多。最关键发现是：`bandwidth_only` 已经非常强。因此，任何 learned DQI 的论文表述都必须说明它相对 bandwidth-only 的增益主要体现在全局排序一致性，而不是显著扩大 Top-1 throughput gain。

## 7. 指标含义分层解释

| 指标 | 衡量内容 | 适合支持的论文论点 | 不适合支持的论文论点 |
| --- | --- | --- | --- |
| MSE / MAE | DQI 数值是否接近归一化吞吐标签 | 模型能否做 calibrated predictor | 不能单独说明选择收益 |
| Pearson | 线性相关性 | 预测值与吞吐线性一致性 | 不能说明局部 Top-1 选择 |
| Spearman | 全局排序相关性 | DQI 是否可作为 ranking scorer | 不能说明真实多候选接入选择已验证 |
| Ranking accuracy | 每个 group 内是否选中最高吞吐候选 | 二候选或多候选局部排序能力 | 在 group size 全为 2 时不能代表复杂候选池 |
| Top-1 gain | 预测选择相对随机选择的吞吐收益 | DQI selection 的实际收益 | 不能证明收益来自多特征机制 |
| Mean / P90 regret | 错选相对 oracle 的代价 | 错误是否严重、是否有长尾风险 | 不能单独解释错误原因 |
| Bootstrap CI | 点估计稳定性 | 报告统计不确定性 | 不能替代多 seed 或跨数据集验证 |

模型定位：

- Ridge-DQI 适合作为 calibrated predictor 和消融解释模型。
- Weighted-DQI 适合作为 lightweight ranking scorer，但不适合数值校准。
- MLP-DQI 是当前 strongest learned baseline，尤其适合报告 Spearman。
- bandwidth-only 是必须保留的 strong single-feature baseline。

当前存在“MAE 好但决策收益弱”的情况：Ridge-DQI。也存在“MAE 差但 Top-1 强”的情况：Weighted-DQI 和 bandwidth-only。

## 8. 消融实验分析

消融实验基于 Ridge-DQI，与 `ridge_full` 对比。因此它主要说明线性模型中的特征贡献，不应直接外推为 MLP 或 Weighted-DQI 的完整机制。

| 消融项 | 完整模型 Spearman / Top-1 | 去除后 Spearman / Top-1 | 变化 | 支持的建模结论 | 风险 |
| --- | ---: | ---: | ---: | --- | --- |
| remove SNR | 0.6996 / +18.83 | 0.5987 / +14.11 | Spearman -0.1009，Top-1 -4.72 Mbps | SNR 对 Ridge-DQI 有明显贡献 | 可能与带宽、RSRP 存在共线性 |
| remove RSS | 0.6996 / +18.83 | 0.7523 / +22.40 | Spearman +0.0527，Top-1 +3.57 Mbps | RSS 在 Ridge 中不是稳定正贡献 | RSRP 可能引入噪声或与 SNR 冗余 |
| remove bandwidth | 0.6996 / +18.83 | 0.6522 / +13.48 | Spearman -0.0474，Top-1 -5.36 Mbps | 带宽 $B$ 是强贡献特征 | bandwidth-only 已很强，需防止把单变量效应包装成复杂模型贡献 |
| remove CCI | 0.6996 / +18.83 | 0.7044 / +19.22 | Spearman +0.0048，Top-1 +0.38 Mbps | 当前 CCI 作为瞬时拟合特征没有被验证有效 | CCI 可能应作为时间可信度或未来稳定性变量，而不是瞬时质量变量 |

当前能较强支持 SNR 和 bandwidth 的建模价值。RSS 和 CCI 需要保守表述。尤其 CCI 去除后没有下降，当前结果不能支撑“absolute-speed Doppler proxy 对瞬时 throughput-DQI 有显著正贡献”。

## 9. 机制解释

### 观察事实

- MLP-DQI 的 Spearman 为 0.7717，高于 SNR+bandwidth rule 的 0.7547。
- Weighted-DQI 的 Top-1 gain 为 +26.14 Mbps，mean regret 为 2.42 Mbps，是本轮 Top-1 和 regret 最好的方法。
- bandwidth-only 的 Top-1 gain 为 +24.91 Mbps，与 MLP-DQI 的 +25.56 Mbps 接近。
- remove bandwidth 后 Ridge Top-1 gain 从 +18.83 Mbps 降到 +13.48 Mbps。
- remove CCI 后 Ridge Top-1 gain 从 +18.83 Mbps 升到 +19.22 Mbps。
- 测试集有效 ranking group 全部是 group size 2。

### 诊断判断

- 带宽是当前选择收益的主导变量之一。证据是 bandwidth-only 的 Top-1 gain 接近 learned models，且 remove bandwidth 明显降低 Ridge 的 Top-1 gain。
- MLP 的优势主要体现在全局排序相关性，而不是相对 bandwidth-only 的大幅选择收益。证据是 MLP Spearman 更高，但 Top-1 gain 仅比 bandwidth-only 高约 0.65 Mbps，且 CI 有重叠。
- Weighted-DQI 的分数尺度不可解释。证据是 MAE 明显差，但 Top-1 和 regret 很强。
- 当前 CCI 机制没有按预期体现。可能原因不是“Doppler 理论无效”，而是本轮标签和特征设计只评估同一时刻吞吐，CCI 更可能影响未来质量稳定性或当前测量的有效期。

### 推测假设

- CCI 可能应进入 DQI 的惩罚项或置信度项，例如在高速度时降低当前 SNR/RSRP 的可持续性评分，而不是作为与 SNR、RSRP、带宽并列的瞬时加性特征。
- 当前 absolute-speed proxy 可能过粗。真实 Doppler 与基站径向相对速度、载频、散射环境和链路时间变化有关，仅用车辆绝对速度可能稀释机制。
- 当前二候选 cross-device group 可能让带宽支配选择，从而掩盖 CCI 对同一设备时间稳定性的影响。

这些推测需要下一轮 future-stability 或同设备时间窗口实验验证，不能直接写成结论。

## 10. Failure case / regret analysis

本节使用预测文件按 timestamp group 重新计算。设 $regret = oracle\_best - selected$，只统计测试集中 group size >= 2 的 5,061 个有效 group。

| 方法 | 错选 group | 错选比例 | mean regret | P90 regret | regret > 10 Mbps | regret > 30 Mbps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted-DQI | 720 | 14.23% | 2.42 Mbps | 6.00 Mbps | 7.69% | 2.53% |
| MLP-DQI | 754 | 14.90% | 2.99 Mbps | 7.60 Mbps | 8.71% | 3.24% |
| Ridge-DQI | 1,369 | 27.05% | 9.72 Mbps | 39.30 Mbps | 20.31% | 12.39% |
| bandwidth-only | 966 | 19.09% | 3.64 Mbps | 11.70 Mbps | 11.22% | 3.32% |
| SNR+bandwidth rule | 1,150 | 22.72% | 5.90 Mbps | 23.00 Mbps | 16.04% | 7.73% |

| failure case 类型 | 现象 | 证据 | 可能原因 | 下一步验证 |
| --- | --- | --- | --- | --- |
| 高 SNR/RSRP 但低带宽被 MLP 选中 | MLP 的大 regret case 多次选择 pc3 的 15 MHz 记录，而 oracle 是 pc1 的 20 MHz 记录 | MLP 错选中 16.71% 是选中更低带宽；最大 regret case 约 120.1 Mbps | 模型被较高 SNR/RSRP 吸引，低估带宽上界 | 增加 bandwidth interaction 或检查 bandwidth-only 失败/成功条件 |
| SNR+bandwidth rule 偏向高 SNR | rule 错选中 95.57% 是选中更高 SNR，71.48% 是选中更低带宽 | 错选比例 22.72%，P90 regret 23.00 Mbps | 规则对 SNR 权重过高，吞吐上界仍受带宽主导 | 调整规则或报告其作为强但非最优 baseline |
| bandwidth-only 在同带宽或高带宽场景仍会错 | bandwidth-only 错选比例 19.09%，P90 regret 11.70 Mbps | 说明带宽强但不能解释全部质量 | 同带宽下 SNR、RSRP、调度和链路状态仍重要 | 做同带宽分层评价 |
| Ridge 大 regret 长尾明显 | Ridge 的 regret > 30 Mbps 比例为 12.39% | 虽然 MAE 最低，但 Top-1 和 P90 regret 弱 | 数值校准目标与 Top-1 决策目标不一致 | 若用于选择，应调整训练目标或只当校准 baseline |

当前 ranking accuracy 可能掩盖 regret，因为 median regret 为 0，但少数错选会产生几十 Mbps 甚至百 Mbps 级损失。Top-1 gain 也可能受到少数高吞吐差异 group 影响，因此论文中应同时报告 mean regret 和 P90 regret。

## 11. 统计稳定性与显著性

本轮已有 timestamp-group bootstrap 95% CI，重采样次数为 1000，重采样单位为 timestamp group。

| 指标 | 点估计 | 置信区间 / 方差 | 是否稳定 | 说明 |
| --- | ---: | ---: | --- | --- |
| MLP Spearman | 0.7717 | [0.7645, 0.7790] | 较稳定 | 高于 SNR+bandwidth rule，区间轻微重叠风险较小 |
| SNR+bandwidth Spearman | 0.7547 | [0.7458, 0.7625] | 较稳定 | 是强 rule baseline |
| Weighted Top-1 gain | +26.14 Mbps | [25.45, 26.79] | 较稳定 | Top-1 最强 |
| MLP Top-1 gain | +25.56 Mbps | [24.84, 26.30] | 较稳定 | 与 bandwidth-only 区间重叠 |
| bandwidth-only Top-1 gain | +24.91 Mbps | [24.19, 25.70] | 较稳定 | 强单变量 baseline |
| Ridge mean regret | 9.72 Mbps | [9.11, 10.38] | 稳定但偏高 | 不适合作为 selection 最优模型 |

当前只能报告 timestamp-group bootstrap 点估计和置信区间，尚不能证明模型间差异具有多 seed 或跨 split 统计稳定性。

## 12. 论文论点—实验支撑映射

| 论文论点 | 对应实验 | 支持程度 | 支撑证据 | 风险 | 需要补充的实验 |
| --- | --- | --- | --- | --- | --- |
| PCell 特征可以构造 cellular throughput-DQI | v1/v2 PCell A3D downlink | 中等支持 | MLP Spearman 0.7717，Weighted Top-1 gain +26.14 Mbps | 只在时间分离同数据集内验证 | 跨设备/跨小区 holdout |
| 带宽 $B$ 是 DQI 的关键因素 | v2 baseline + ablation | 强支持 | bandwidth-only Top-1 +24.91 Mbps；remove bandwidth 明显下降 | 可能过度支配当前二候选选择 | 同带宽分层实验 |
| learned DQI 明显优于所有简单规则 | v2 baseline | 弱支持 | MLP Spearman 高于 rule；但 Top-1 gain 比 bandwidth-only 仅高约 0.65 Mbps | Top-1 CI 重叠，baseline 很强 | 更多 split、多 seed、同带宽评估 |
| CCI 是瞬时 throughput-DQI 的有效特征 | Ridge CCI ablation | 当前不支持 | remove CCI 后指标没有下降 | CCI 标签设计可能不匹配机制 | future-stability 标签 |
| 当前实验验证了真实 VT 多候选接入选择 | timestamp group ranking | 当前不支持 | 候选主要是不同设备 PCell，不是同一 VT 可选小区 | 候选语义不严格 | 同设备同时间或近时间候选构造 |
| 模型可跨设备泛化 | pc4 holdout 计划 | 当前不支持 | pc4 holdout 无有效 multi-candidate group，已回退 chronological split | 无 device holdout 证据 | 重新设计 device/cell holdout |

可写进论文主文的是 PCell-DQI 的同数据集时间分离验证、带宽强贡献、MLP 排序相关性优势和 baseline 审计。只能作为观察现象的是 CCI 弱贡献、cross-device ranking 近似评估。当前不能写 cross-device/cross-cell 泛化和真实多候选 VT 接入选择已经完成。

## 13. 论文表述建议

### 可以较强表述的结论

- 在 Berlin cellular A3D/PCell 下行吞吐 trace 中，PCell SNR、RSRP、带宽等特征包含明显 throughput-DQI 排序信息。
- 带宽是当前 throughput-DQI 中最稳定、最强的单变量之一。
- MLP-DQI 在 Spearman 排序相关性上优于 SNR+bandwidth rule。

### 必须保守表述的结论

- learned DQI 相比 bandwidth-only 的 Top-1 throughput gain 改善有限，应写成“提供更好的整体排序一致性”，而不是“显著提升选择收益”。
- Weighted-DQI 可作为排序打分器，但不应写成可解释的校准 DQI。
- CCI 在当前瞬时吞吐标签下没有显示稳定正贡献，只能写成“需要 future-stability 设定进一步验证”。

### 不能写的结论

- 不能写当前模型已经证明 cross-device generalization。
- 不能写当前模型已经证明 cross-cell generalization。
- 不能写当前 ranking group 等价于同一 VT 的真实多小区接入选择。
- 不能写 Doppler/CCI 已被实验显著验证为有效瞬时吞吐特征。

可直接用于论文的谨慎中文表达：

- 在 Berlin cellular A3D 下行 trace 中，PCell 测量特征能够为归一化吞吐排序提供有效依据，其中 MLP-DQI 在本轮 learned models 中取得最高 Spearman 相关性。
- 带宽是当前二候选选择设置中的主导因素，因此 learned DQI 相比 bandwidth-only baseline 的选择收益应当保守解释。
- 当前由多普勒构造的 CCI 代理尚未显示出对瞬时吞吐预测的稳定贡献，后续更适合通过未来稳定性或置信度感知 DQI 标签检验移动性影响。

## 14. 下一轮最小实验计划

| 优先级 | 下一轮实验 | 目的 | 最小改动 | 预期现象 | Go / No-Go 标准 |
| ---: | --- | --- | --- | --- | --- |
| 1 | CCI future-stability 实验 | 验证 CCI 是否应作为瞬时质量可信度或有效期惩罚项 | 在同一数据上构造未来 $\Delta t$ 吞吐、未来均值或吞吐保持率标签，比较 full/remove CCI | 如果 CCI 表示快速衰落风险，应提升未来稳定性排序或降低 future regret | Go：加入 CCI 后 future Spearman 或 regret 明显改善；No-Go：仍无改善 |
| 2 | 同带宽分层 ranking | 排除 bandwidth-only 过强造成的解释偏差 | 只在候选带宽相同或带宽差异很小的 group 上重算 ranking/Top-1/regret | 若 SNR/RSRP/MLP 真有额外价值，同带宽内应优于 bandwidth-only | Go：MLP/Weighted 在同带宽组仍有稳定收益；No-Go：收益消失 |
| 3 | 候选语义审计 | 判断能否构造同一 VT 的多候选小区/信道评估 | 检查 PCell/SCell、相邻时间窗口和 channel_id 切换，寻找同 device 多候选 group | 若可构造真实候选集，ranking 解释会更接近论文设定 | Go：获得足够同 device 多候选 group；No-Go：继续把当前实验限定为近似 ranking |

## 15. 最终决策

- 决策：Need More Evidence
- 主要理由：v2 已补强 baseline 和 CI，证明 cellular PCell trace 对 throughput-DQI 有明显价值；但 bandwidth-only 过强、device holdout 失败、ranking group 全部是二候选且候选语义不严格，限制了论文强结论。
- 当前最强证据：MLP-DQI Spearman 0.7717；Weighted-DQI Top-1 gain +26.14 Mbps；bandwidth-only Top-1 gain +24.91 Mbps；remove bandwidth 明显削弱 Ridge。
- 当前最大风险：把 bandwidth 主导的二候选选择收益误写成复杂 learned DQI 或 CCI 机制的证据。
- 下一步必须做的最小实验：CCI future-stability 实验和同带宽分层 ranking。
- 不建议继续做的方向：在没有候选语义修正和 baseline 审计前，不建议引入强化学习、多智能体强化学习或大规模模型重构。
- 可以写进论文的结论：PCell 特征可用于时间分离同数据集 throughput-DQI 排序；带宽是关键建模项；MLP 有较强全局排序相关性。
- 暂时不能写进论文的结论：cross-device/cross-cell generalization、真实 VT 多候选接入选择已验证、CCI 对瞬时 throughput-DQI 显著有效。

## 16. 简短总结

这轮实验值得继续，但最支持的是 PCell throughput-DQI 与带宽强贡献。最大误判是把二候选、带宽主导的收益写成复杂 DQI 机制。下一步应做 CCI future-stability 和同带宽分层验证。

---

## 2026-05-31 `berlin_cellular_dqi_downlink_v3_future_stability`

本轮分析对象是 Berlin Cellular-DQI v3 future-stability 实验。它不是替代 v2 的瞬时吞吐 DQI，而是专门回答：CCI 是否更适合解释“当前信道质量在未来几秒是否可信”，而不是解释当前瞬时吞吐。

### 已读取材料与缺失项

已读取材料：

- `results/logs/berlin_cellular_dqi_downlink_v3_future_stability_config.json`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_group_sizes.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_bandwidth_strata.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_candidate_audit.csv`
- `results/metrics/berlin_cellular_dqi_downlink_v3_future_stability_predictions.csv`
- `experiment_records/2026-05-31_berlin_cellular_dqi_downlink_v3_future_stability.md`

仍然缺失：

- 未发现独立 `experiment_contract.md`，因此继续以实验计划、config 和 experiment records 作为契约代理。
- 未发现独立训练日志文件，训练过程主要依据 config 和命令产物判断。

## 1. 实验目标复述

- 实验编号：`berlin_cellular_dqi_downlink_v3_future_stability`
- 核心假设：CCI 不一定能提升当前瞬时吞吐拟合，但可能提升未来 1/3/5 秒吞吐质量排序，体现为当前质量的时间可信度。
- 对应失败模式：v2 中 remove CCI 没有变差，不能支持 CCI 是瞬时 throughput-DQI 的有效特征。
- 对应论文论点：DQI 不只表示当前链路质量，也可以包含质量在短期未来内是否可靠的稳定性信息。
- baseline：bandwidth-only、SNR+bandwidth rule、MLP current、以及这些分数的 CCI penalty 版本。
- 本轮改动：在 split 后构造同一 `device + channel_id` 的未来吞吐标签，主 horizon 为 3 秒，辅助 horizon 为 1 秒和 5 秒。
- 应保持不变的变量：Berlin cellular A3D/PCell-only、chronological 70/30 fallback、原始四个 PCell 特征、timestamp-group bootstrap。

## 2. 实验设置一致性检查

| 检查项 | 契约要求 | 实际设置 | 是否一致 | 风险说明 |
| --- | --- | --- | --- | --- |
| 数据集 | v1/v2 相同 processed cellular samples | 使用 `dqi_cellular_downlink_samples.parquet` | 一致 | 无 |
| future 标签 | split 后构造，避免跨边界泄漏 | config 记录 `constructed_after_split = true` | 一致 | 未插值，只保留精确未来匹配 |
| 主 horizon | 3 秒 | horizons 为 1/3/5 秒，primary 为 3 秒 | 一致 | 1 秒只适合诊断，5 秒是稳健性 |
| split | 沿用 timestamp-safe chronological 70/30 fallback | pc4 holdout 仍因 0 ranking groups 回退 | 一致 | 仍不能支持 cross-device generalization |
| 模型 | future model、remove CCI、CCI penalty | 均已输出 | 一致 | MLP 使用 `max_mlp_iter=40` 且有 convergence warning |
| baseline | bandwidth-only 和 SNR+bandwidth rule 必须保留 | 已保留，并新增 penalty 版本 | 一致 | bandwidth-only 仍非常强 |
| ranking group | timestamp group，group size >= 2 | 3 秒测试有效 group 为 4,336 | 一致 | 全部仍是二候选；候选语义仍不严格 |
| 候选语义审计 | 需要判断是否同一 VT 多候选 | `timestamp + device` 多候选 group 为 0 | 一致 | 不能写真实 VT 多小区选择 |
| 输出 | config、metrics、predictions、tables、figures、EPS | 均已生成 | 一致 | 无 |

## 3. 数据划分与评估有效性

### 3.1 当前划分方式

仍使用 chronological 70/30 fallback。future 标签在 train/test split 之后分别构造，因此不会把 test 未来信息合并回 train。

3 秒主 horizon 下，train 有 34,031 行带 future label 的样本，test 有 14,278 行，test 有 4,336 个有效 ranking group。

### 3.2 可以支撑的结论

- 可以支撑：CCI 在 MLP future model 中对未来吞吐排序有明显贡献。
- 可以支撑：CCI 的贡献不是稳定线性加性效应，因为 Ridge remove CCI 没有变差。
- 可以支撑：bandwidth-only 对未来 Top-1 selection 仍很强。

### 3.3 不能支撑的结论

- 不能支撑 cross-device 或 cross-cell 泛化。
- 不能支撑真实同一 VT 同时多小区选择。
- 不能支撑 CCI 是所有模型中都有效的通用特征。
- 不能支撑 CCI penalty 一定优于 full future model；它主要是机制诊断。

### 3.4 论文表述建议

应写成：“future-stability 实验显示，CCI 在非线性 MLP future-DQI 中能改善未来吞吐排序，但其效果不是简单线性加性关系。” 不应写成：“CCI 已经被证明是普遍有效的瞬时 DQI 特征。”

## 4. Ranking group / evaluation group 难度分析

3 秒主 horizon 的测试 group-size 分布：

| group size | 数量 | 占比 | 对实验难度的影响 |
| ---: | ---: | ---: | --- |
| 1 | 5,606 | 56.39% | 无法排序，被排除 |
| 2 | 4,336 | 43.61% | 全部有效 ranking group，任务仍是二候选 |
| 3 | 0 | 0.00% | 无三候选压力 |
| 4 | 0 | 0.00% | 无四候选压力 |
| >=5 | 0 | 0.00% | 不能代表复杂候选池 |

候选语义审计显示，所有 `timestamp + device` group 的最大候选数为 1，因此当前 ranking 是同 timestamp 观测记录的近似排序，不是同一车辆的多小区选择。

## 5. 核心指标对比

3 秒主 horizon：

| 方法 | MAE | Spearman | Ranking accuracy | Top-1 future gain | Mean regret | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Weighted future | 0.2350 | 0.7486 | 0.8609 | +27.48 Mbps | 2.45 Mbps | Top-1 最强，但校准差 |
| MLP future | 0.0996 | 0.7472 | 0.8395 | +26.80 Mbps | 3.13 Mbps | 非线性 future model |
| MLP future remove CCI | 0.0891 | 0.7062 | 0.7685 | +21.12 Mbps | 8.81 Mbps | 去掉 CCI 后排序和 regret 明显变差 |
| Ridge future | 0.0898 | 0.6775 | 0.7389 | +20.23 Mbps | 9.70 Mbps | 线性 future baseline |
| Ridge future remove CCI | 0.0894 | 0.6836 | 0.7410 | +20.29 Mbps | 9.64 Mbps | Ridge 不支持 CCI 正贡献 |
| bandwidth-only | 0.7090 | 0.5200 | 0.8146 | +26.37 Mbps | 3.56 Mbps | 未来选择仍很强 |
| MLP current x CCI | 0.1083 | 0.7291 | 0.8409 | +26.88 Mbps | 3.05 Mbps | penalty 版本 Top-1 略高，但 Spearman 低于 MLP future |

## 6. Baseline 充分性检查

| baseline | 是否已有 | 作用 | 是否必要 | 缺失风险 |
| --- | --- | --- | --- | --- |
| bandwidth-only | 已有 | 检查未来选择是否仍由带宽主导 | 必要 | 已证明仍然强 |
| SNR+bandwidth rule | 已有 | 检查轻量容量代理 | 必要 | 无 |
| MLP current | 已有 | 检查当前质量分数是否能预测未来质量 | 必要 | 无 |
| CCI penalty | 已有 | 检查 CCI 是否适合作为可信度折扣 | 必要 | 只能诊断，不能替代 full model |
| oracle | 通过 future regret 体现 | 给出未来选择上界 | 必要 | 无 |

baseline 充分性比 v2 更强，但仍缺少严格同一 VT 多候选 baseline。

## 7. 指标含义分层解释

| 指标 | 衡量内容 | 适合支持的论文论点 | 不适合支持的论文论点 |
| --- | --- | --- | --- |
| MAE | 未来 DQI 数值校准 | 校准预测器 | 不能单独说明选择收益 |
| Spearman | 当前评分与未来吞吐排序一致性 | future-stability ranking | 不能证明真实接入选择 |
| Top-1 future gain | 选择未来吞吐最高候选的收益 | 短期未来选择收益 | 不能证明收益来自 CCI |
| Mean/P90 regret | 错选未来吞吐代价 | 失败风险 | 不能单独解释机制 |
| Bootstrap CI | 点估计稳定性 | 统计不确定性 | 不能替代多 seed |

## 8. 消融实验分析

| 消融项 | 完整模型结果 | 去除后结果 | 变化 | 支持的建模结论 | 风险 |
| --- | ---: | ---: | ---: | --- | --- |
| MLP remove CCI | Spearman 0.7472，Top-1 +26.80，regret 3.13 | Spearman 0.7062，Top-1 +21.12，regret 8.81 | 明显变差 | CCI 对非线性 future model 有贡献 | MLP 有 convergence warning |
| Ridge remove CCI | Spearman 0.6775，Top-1 +20.23，regret 9.70 | Spearman 0.6836，Top-1 +20.29，regret 9.64 | 略变好 | CCI 不是稳定线性加性特征 | 不能用 Ridge 证明 CCI 有效 |
| MLP current x CCI | MLP future Top-1 +26.80 | penalty Top-1 +26.88 | Top-1 略好、Spearman 更低 | CCI penalty 可降低部分选择风险 | 不能说明整体排序更好 |

## 9. 机制解释

### 观察事实

- 3 秒 MLP future remove CCI 后 Spearman 从 0.7472 降到 0.7062。
- 3 秒 MLP future remove CCI 后 mean regret 从 3.13 Mbps 增加到 8.81 Mbps。
- Ridge remove CCI 没有下降。
- bandwidth-only 的 3 秒 Top-1 future gain 为 +26.37 Mbps，接近 MLP future 的 +26.80 Mbps。

### 诊断判断

CCI 对 MLP future 有明显帮助，说明它可能参与非线性地判断未来质量稳定性。但 CCI 不是简单线性项，因为 Ridge 不支持该结论。bandwidth 仍是选择收益的强主导因素，因此 CCI 贡献更适合写成排序一致性和 regret 风险改善，而不是绝对选择收益显著超过带宽 baseline。

### 推测假设

CCI 的作用可能集中在带宽不同、SNR/RSRP 与带宽冲突的 group 中。当前分层结果显示 same-bandwidth group 中 MLP remove CCI 的 Top-1 和 regret 反而更好，因此还需要 failure case 分析确认 CCI 的有效区域。

## 10. Failure case / regret analysis

本轮暂未展开逐样本 failure case 表，但已有 regret 证据：

| failure case 类型 | 现象 | 证据 | 可能原因 | 下一步验证 |
| --- | --- | --- | --- | --- |
| 去掉 CCI 后 MLP 大 regret 增加 | P90 regret 从 9.65 Mbps 增至 34.25 Mbps | 3 秒主结果 | CCI 可能帮助识别未来快速劣化风险 | 抽取 MLP full 正确但 remove CCI 错误的 group |
| 同带宽下 CCI 效果不稳定 | same-bandwidth 中 remove CCI regret 更低 | 分层表 | CCI 可能与带宽差异或设备差异耦合 | 按速度、SNR/RSRP 冲突分层 |
| bandwidth-only 仍强 | Top-1 future gain 接近 MLP future | 3 秒主结果 | 带宽决定吞吐上界 | 同带宽组应单独报告 |

## 11. 统计稳定性与显著性

| 指标 | 点估计 | 95% CI | 是否稳定 | 说明 |
| --- | ---: | ---: | --- | --- |
| MLP future Spearman | 0.7472 | [0.7387, 0.7555] | 稳定 | 高于 remove CCI |
| MLP remove CCI Spearman | 0.7062 | [0.6972, 0.7151] | 稳定 | 与 full 有明显差距 |
| MLP future Top-1 gain | +26.80 Mbps | [25.96, 27.61] | 稳定 | 与 bandwidth-only CI 重叠 |
| bandwidth-only Top-1 gain | +26.37 Mbps | [25.52, 27.22] | 稳定 | 仍是强 baseline |
| MLP current x CCI Top-1 gain | +26.88 Mbps | [26.08, 27.71] | 稳定 | Top-1 略高但 Spearman 较低 |

当前仍只能报告 timestamp-group bootstrap CI，尚不能证明多 seed 稳定性。

## 12. 论文论点—实验支撑映射

| 论文论点 | 对应实验 | 支持程度 | 支撑证据 | 风险 | 需要补充的实验 |
| --- | --- | --- | --- | --- | --- |
| CCI 可作为未来稳定性信号 | v3 MLP future | 中等支持 | full 明显优于 remove CCI | 只在 MLP 中成立 | failure case 和速度分层 |
| CCI 是线性加性 DQI 特征 | v3 Ridge | 当前不支持 | Ridge remove CCI 略好 | 线性模型无贡献 | 不应按线性项强写 |
| 带宽仍是未来选择强 baseline | v3 bandwidth-only | 强支持 | Top-1 +26.37 Mbps | 会掩盖其他机制 | 同带宽报告 |
| 真实 VT 多小区选择已验证 | v3 candidate audit | 当前不支持 | `timestamp + device` 多候选为 0 | 候选语义不满足 | 另找多候选构造 |

## 13. 论文表述建议

### 可以较强表述的结论

- CCI 在 MLP future-DQI 中显著改善未来 3 秒吞吐排序和 regret。
- CCI 的作用更像未来稳定性信号，而不是当前瞬时吞吐的直接线性贡献。
- bandwidth-only 仍是必须比较的强 baseline。

### 必须保守表述的结论

- learned future-DQI 的 Top-1 gain 与 bandwidth-only 接近，不能说选择收益显著超过带宽规则。
- CCI 的有效性不能推广到所有模型。
- 当前 ranking 仍是近似评估。

### 不能写的结论

- 不能写 CCI 已证明为普遍有效的 DQI 特征。
- 不能写当前结果证明 cross-device/cross-cell 泛化。
- 不能写真实同一 VT 多小区接入选择已经验证。

## 14. 下一轮最小实验计划

| 优先级 | 下一轮实验 | 目的 | 最小改动 | 预期现象 | Go / No-Go 标准 |
| ---: | --- | --- | --- | --- | --- |
| 1 | v3 failure case 分析 | 找出 CCI 帮助 MLP 的具体场景 | 从 predictions 中抽取 MLP full 对、remove CCI 错的大 regret group | CCI 贡献集中在高速度或信号冲突场景 | 能定位稳定失败类型则 Go |
| 2 | 速度与 CCI 分层 | 验证 CCI 是否与速度相关 | 按 speed bin 重新报告 full/remove CCI | 高速组差异更明显 | 高速组无差异则削弱 Doppler 解释 |
| 3 | 同带宽主表 | 降低 bandwidth-only 主导风险 | 单独报告 same-bandwidth ranking | 若 CCI 仍有效，说明不是带宽驱动 | 若无效，主文需保守 |

## 15. 最终决策

- 决策：Need More Evidence，但 v3 已提供 CCI future-stability 的中等支持。
- 主要理由：MLP future remove CCI 明显变差，且 bootstrap CI 支持差距；但 Ridge 不支持 CCI，bandwidth-only 仍强，候选语义仍近似。
- 当前最强证据：3 秒 MLP future Spearman 0.7472，高于 remove CCI 的 0.7062；Top-1 future gain +26.80 Mbps，高于 remove CCI 的 +21.12 Mbps。
- 当前最大风险：把 MLP 中的非线性 future-stability 贡献误写成通用 CCI 有效性。
- 下一步必须做的最小实验：v3 failure case 和速度/同带宽分层。
- 不建议继续做的方向：不建议在未解释 CCI 有效区域前引入 Transformer 或强化学习。
- 可以写进论文的结论：CCI 对 MLP future-DQI 的未来排序有帮助。
- 暂时不能写进论文的结论：CCI 是普遍线性有效特征，或当前实验完成真实 VT 多候选选择验证。

## 16. 简短总结

v3 值得继续。它首次给出 CCI 作为未来稳定性信号的中等证据，但只在 MLP 非线性模型中成立。最大误判是把该结果夸大为 CCI 的普遍有效性。下一步应做 failure case、速度分层和同带宽主表。

---

## 2026-05-31 `berlin_cellular_dqi_candidate_pool_v5_evidence`

本节实验分析已拆分到 [experiment_analysis/2026-05-31/2026-05-31_berlin_cellular_dqi_candidate_pool_v5_evidence_result_analysis.md](experiment_analysis/2026-05-31/2026-05-31_berlin_cellular_dqi_candidate_pool_v5_evidence_result_analysis.md)，后续以该独立文件为准。

---

## 2026-06-10 `berlin_cellular_dqi_downlink_v11_temporal_transformer_cci_robustness`

本节实验分析已拆分到 [experiment_analysis/2026-06-10/2026-06-10_berlin_cellular_dqi_downlink_v11_temporal_transformer_cci_robustness_result_analysis.md](experiment_analysis/2026-06-10/2026-06-10_berlin_cellular_dqi_downlink_v11_temporal_transformer_cci_robustness_result_analysis.md)，后续以该独立文件为准。

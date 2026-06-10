# 结果分析：berlin_cellular_dqi_downlink_v1

日期：2026-05-30

## 1. 实验目标复述

| 项目 | 内容 |
| --- | --- |
| 实验编号 | `berlin_cellular_dqi_downlink_v1` |
| 核心假设 | PCell SNR、RSRP、bandwidth 和 mobility-derived CCI 可以形成一个 DQI 分数，用于预测并排序真实下行吞吐。 |
| 对应失败模式 | 原论文没有清楚验证 DQI 学到了什么，也没有证明 DQI 与真实链路质量相关。 |
| 对应论文论点 | 真实 cellular trace 可以支撑质量感知 DQI 构造。 |
| baseline | Weighted-DQI、Ridge-DQI、MLP-DQI、random selection、oracle upper bound。 |
| 本轮改动 | 主证据从 sidelink packet success 切换到 cellular PCell downlink throughput。 |
| 应保持不变的变量 | 数据过滤条件、PCell-only 特征、target normalization、random seed、输出风格、非随机划分策略。 |

## 2. 实验设置一致性检查

| 检查项 | 契约要求 | 实际设置 | 是否一致 | 风险说明 |
| --- | --- | --- | --- | --- |
| 数据集 | Berlin V2X cellular | `cellular_dataframe.parquet` | 一致 | 无 |
| 场景 | A3D downlink datarate | `A3D/downlink/datarate` | 一致 | 无 |
| 特征 | SNR、RSS、bandwidth、CCI | PCell SNR max、PCell RSRP max、PCell DL bandwidth、speed CCI | 一致 | CCI 只是代理特征 |
| 带宽来源 | PCell bandwidth，不使用 Sub_channels | `PCell_Downlink_bandwidth_MHz` | 一致 | 无 |
| 标签 | throughput | `datarate / target_datarate` | 一致 | 标签是归一化值，不是原始 Mbps |
| 划分 | device holdout 有效时使用，否则 chronological | chronological 回退 | 部分一致 | device holdout 对 ranking 无效 |
| 泄漏控制 | 不使用随机行切分 | timestamp-safe chronological split | 一致 | 仍属于同一数据集分布 |
| baseline | Weighted、Ridge、MLP、消融 | 已实现 | 部分一致 | 缺少 single-feature baseline |
| 指标 | MAE/MSE、相关性、ranking、gain、分层分析 | 已实现 | 一致 | 缺少置信区间 |
| 图片 | 使用论文风格输出 EPS/PDF/PNG | 已生成 | 一致 | 无 |

## 3. 数据划分与评估有效性

### 3.1 当前划分方式

原计划 pc4 holdout 因 ranking group 退化被拒绝。这里的“退化”不是指数据行数太少，而是指 pc4-only 测试集中每个 timestamp 只有 1 个候选，无法计算“预测 top-1 是否选中了真实 top-1”。因此，虽然 pc4 有 9,473 行，但这些行不能形成有效 ranking group。

实际使用 timestamp-safe chronological 70/30。它的含义是：先按 timestamp 排序，再按时间边界切分训练集和测试集；同一个 timestamp 下的候选不会被拆到 train 和 test 两边。这比随机行切分更安全，因为随机行切分会把相邻时间甚至同一时刻的强相关样本混进训练和测试，造成时间泄漏。

- 训练行数：36,015
- 测试行数：15,435
- 有效 ranking group 数：5,061

测试行数和有效 ranking group 数不同，是因为二者统计单位不同。测试行数是单条候选记录数量；ranking group 是同一个 timestamp 下可以相互比较的一组候选。当前测试集有 15,435 行，但只有 10,374 个不同 timestamp，其中 5,313 个 timestamp 只有 1 条记录，不能参与 ranking；剩余 5,061 个 timestamp 有 2 条记录，所以有效 ranking group 是 5,061。

### 3.2 可以支撑的结论

- 在时间分离的 Berlin V2X A3D 条件下，当前 DQI 特征与真实下行吞吐存在关联。
- DQI-based selection 在两候选 timestamp group 中优于 random selection。
- bandwidth 是 throughput-oriented DQI 的重要特征。

### 3.3 不能支撑的结论

- 当前结果不能证明 cross-device generalization，因为 device holdout 没有用于有效 ranking。
- 当前结果不能证明 cross-cell generalization。
- 当前结果不能证明 CCI 有效，因为去掉 CCI 后 Ridge-DQI 没有变差。
- 当前结果不能证明 learned DQI 优于所有 lightweight rules，因为 single-feature baseline 尚未补齐。

这里的 cross-device generalization 指模型在 pc1、pc2、pc3 等设备上训练后，能否在未参与训练的 pc4 上仍然有效。它不是简单地说“一个子数据集拟合后能否用于另一个子数据集”，而是更具体地考察模型是否跨设备、跨终端测量条件、跨设备轨迹分布仍然成立。当前实验没有证明这一点，因为真正可计算 ranking 的测试集不是 pc4 holdout，而是 chronological split。

Transformer 或自注意力机制不一定自动解决 cross-device generalization。自注意力可能帮助建模时间上下文、候选间关系或长短期信道变化，但前提是输入中真的包含时间窗口、多候选序列或设备无关的可迁移模式。如果分布差异主要来自设备测量偏置、天线差异、路线差异或字段代理不一致，直接换 Transformer 可能只是增加模型容量和过拟合风险。当前低维特征场景下，应先补强 holdout 设计、single-feature baseline、校准和统计检验，再判断是否需要 Transformer。

### 3.4 论文表述建议

建议保守写法：

> 在 Berlin V2X A3D 下行测量的 chronological split 下，基于 PCell 特征学习得到的 DQI 与真实吞吐具有一致关联，并能在 top-1 selection 中优于随机选择。

不建议写：

> 该模型已经证明跨设备或跨小区泛化。

也不建议写：

> Doppler CCI 已被验证为显著有效特征。

## 4. Ranking Group 难度分析

| group size | 数量 | 占比 | 对实验难度的影响 |
| ---: | ---: | ---: | --- |
| 1 | 5,313 | 51.21% | 不参与 ranking，只用于 regression/correlation。 |
| 2 | 5,061 | 48.79% | 所有 ranking 指标都来自二选一决策。 |
| 3 | 0 | 0.00% | 没有三候选排序难度。 |
| >=5 | 0 | 0.00% | 没有密集多候选选择难度。 |

当前 ranking accuracy 可能被二选一结构放大。Top-1 gain 仍然有意义，但它反映的是二候选选择收益，不是复杂多资源选择收益。

## 5. 核心指标对比

| 方法 | MAE | Spearman | Ranking accuracy | Top-1 gain | Mean regret | 角色 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Weighted-DQI | 0.2436 | 0.7581 | 0.8577 | +26.52 Mbps | 2.42 Mbps | 强 lightweight ranking baseline |
| Ridge-DQI | 0.0853 | 0.6996 | 0.7295 | +19.22 Mbps | 9.72 Mbps | 校准型线性 baseline |
| MLP-DQI | 0.0920 | 0.7717 | 0.8510 | +25.95 Mbps | 2.99 Mbps | 当前最强 learned baseline |

MLP-DQI 的 learned ranking 表现最好。Ridge-DQI 的 MAE 更低，但排序收益较弱。Weighted-DQI 的 MAE 较差但 ranking 很强，说明 calibration 和 decision quality 是两个不同目标。

## 6. Baseline 充分性检查

| baseline | 是否已有 | 作用 | 是否必要 | 缺失风险 |
| --- | --- | --- | --- | --- |
| random | 已有 | selection gain 下界 | 保留 | 无 |
| oracle | 已有 | selection 上界 | 保留 | 无 |
| Weighted-DQI | 已有 | 手工 DQI 基线 | 保留 | 无 |
| Ridge-DQI | 已有 | 线性/校准 baseline | 保留 | 无 |
| MLP-DQI | 已有 | 非线性 learned baseline | 保留 | 无 |
| bandwidth-only | 缺失 | 检查是否 $B$ 单独解释收益 | 需要补充 | 可能高估多特征 DQI 的必要性 |
| max-SNR | 缺失 | 信号质量规则 | 需要补充 | 不清楚 MLP 是否主要跟踪 SNR |
| max-RSRP | 缺失 | 接收功率规则 | 需要补充 | 不清楚 RSS 是否冗余 |

## 7. 指标含义分层解释

| 指标 | 衡量内容 | 适合支持的论文论点 | 不适合支持的论文论点 |
| --- | --- | --- | --- |
| MAE/MSE | 数值校准能力 | predictor quality | top-cell 决策能力 |
| Spearman | 全局排序一致性 | ranking validity | 绝对 DQI 数值可信度 |
| ranking accuracy | 局部 top-1 正确性 | selection behavior | 泛化能力 |
| Top-1 gain | 实际吞吐收益 | access-selection relevance | 机制归因 |
| regret | 错误选择代价 | failure severity | 平均拟合质量 |

当前最适合作 calibrated predictor 的模型是 Ridge-DQI。当前 strongest learned ranking scorer 是 MLP-DQI。当前 strongest lightweight scorer 是 Weighted-DQI。

## 8. 消融实验分析

| 消融项 | 完整 Ridge 结果 | 去除后结果 | 变化 | 支持的建模结论 | 风险 |
| --- | ---: | ---: | ---: | --- | --- |
| Remove SNR | Spearman 0.6996 | 0.5987 | -0.1009 | SNR 有助于排序。 | 需要 max-SNR baseline。 |
| Remove RSS | Spearman 0.6996 | 0.7523 | +0.0527 | RSS 在当前线性模型中可能冗余。 | 可能与 SNR/bandwidth 共线。 |
| Remove bandwidth | Spearman 0.6996 | 0.6522 | -0.0474 | bandwidth 支持 DQI selection。 | 需要 bandwidth-only baseline。 |
| Remove CCI | Spearman 0.6996 | 0.7044 | +0.0048 | 当前 v1 不支持 CCI 有效性。 | 不应声称 Doppler gain。 |

最强建模证据来自 bandwidth。CCI 应写成“已纳入并分层分析”，而不是“已验证有效”。

## 9. 机制解释

### 观察事实

- MLP-DQI 和 Weighted-DQI 都取得较高 Spearman 和 Top-1 gain。
- Ridge-DQI 在 full-feature 模型中 MAE 最低。
- 去掉 bandwidth 后 Top-1 gain 和 ranking accuracy 明显下降。
- 去掉 CCI 后 Ridge-DQI 没有变差。

### 诊断判断

- throughput-oriented DQI 受 bandwidth 影响是合理的，因为带宽与可达下行容量直接相关。
- Weighted-DQI 的高 ranking 和低 calibration 表明它能提供有用的单调排序，但分数不可直接解释为吞吐比例。
- MLP-DQI 可能捕获非线性交互，但当前证据尚不能证明它充分利用了所有四个特征。

### 尚未验证的推测

- MLP-DQI 可能主要利用 bandwidth 或 SNR。
- CCI 可能只在特定高速或切换相关场景中有用。
- 如果每个 timestamp 有更多候选，模型排序难度和方法优劣可能变化。

### 关于多普勒效应未显著的进一步诊断

从通信机理看，多普勒会通过相对运动引起频移和相干时间缩短，进而影响快衰落、信道估计有效期、MCS 稳定性和吞吐。但当前实验没有验证出 CCI 的显著增益，并不等于多普勒在真实系统中没有作用。更可能的原因包括：

- 当前 CCI 使用车辆绝对速度，而理论上更需要终端相对基站方向的径向速度。没有基站位置和运动方向时，绝对速度只是粗糙上界代理。
- 当前标签是同一 timestamp 的 throughput。多普勒更可能影响未来短窗口内的信道可信度，而不是同一时刻的瞬时吞吐。
- SNR 和 RSRP 已经是测量到的当前链路状态，它们可能已经吸收了快衰落、阴影、干扰和调度后的综合效果；此时再加入速度 CCI，边际信息会变小。
- LTE/蜂窝吞吐还强烈受调度、带宽、MCS、HARQ、负载、频段、小区切换和运营商策略影响，多普勒效应可能被这些因素掩盖。
- 当前 ranking group 全部是 size 2，且 chronological split 仍在同一数据集内，可能不足以暴露高速场景下的 CCI 作用。

因此，目前实验设计确实可能不适合验证“多普勒作为独立静态特征直接提升当前吞吐拟合”。更合理的下一轮设计是把 CCI 作为瞬时质量的可信度或有效期调制项，例如：

$$
\mathrm{DQI}_{t+\Delta}^j=q_{\mathrm{instant}}(\gamma_t^j,\xi_t^j,B_t^j)\cdot r_{\mathrm{coherence}}(\rho_t^j)
$$

或者显式检验交互项：

$$
\mathrm{DQI}_t^j=f(\gamma_t^j,\xi_t^j,B_t^j,\rho_t^j,\gamma_t^j\rho_t^j,\xi_t^j\rho_t^j)
$$

这样可以回答更贴近机理的问题：在 SNR/RSS 看起来相同的情况下，较低 CCI 是否意味着未来吞吐更不稳定、ranking regret 更大或 DQI 有效期更短。

## 10. Failure Case 与 Regret 分析

| 方法 | Mean regret | Median regret | P90 regret | 大 regret 数量，阈值 >=20 Mbps |
| --- | ---: | ---: | ---: | ---: |
| Weighted-DQI | 2.42 Mbps | 0.00 Mbps | 6.00 Mbps | 204 |
| Ridge-DQI | 9.72 Mbps | 0.00 Mbps | 39.30 Mbps | 800 |
| MLP-DQI | 2.99 Mbps | 0.00 Mbps | 7.60 Mbps | 268 |

Ridge-DQI 的校准较好，但决策 regret 更大。这说明只看 MAE 会误导模型选择；对于 access selection，必须同时看 ranking、Top-1 gain 和 regret。

## 11. 统计稳定性与显著性

| 指标 | 当前证据 | 稳定性状态 | 需要补充 |
| --- | --- | --- | --- |
| Spearman | 只有点估计 | 尚未证明稳定 | bootstrap confidence interval |
| ranking accuracy | 只有点估计 | 尚未证明稳定 | per-group bootstrap |
| Top-1 gain | 只有点估计 | 尚未证明稳定 | 与 random 的 paired bootstrap |
| regret | 只有点估计 | 尚未证明稳定 | percentile confidence interval |

当前只能报告点估计，尚不能证明模型间差异具有统计稳定性。

## 12. 论文论点与实验支撑映射

| 论文论点 | 支持程度 | 支撑证据 | 风险 | 需要补充的实验 |
| --- | --- | --- | --- | --- |
| DQI 可以从真实 cellular trace 训练 | 中等支持 | MLP Spearman 0.7717，Top-1 gain +25.95 Mbps | 仅 chronological split | 置信区间 |
| bandwidth $B$ 有用 | 中等支持 | remove bandwidth 伤害 gain 和 ranking | 可能是单变量主导 | bandwidth-only baseline |
| CCI 改善 DQI | 当前不支持 | remove CCI 不伤害性能 | proxy 可能较弱 | 更合理 CCI 或速度分层实验 |
| learned DQI 优于简单规则 | 弱支持 | MLP 与 Weighted-DQI 接近 | 缺少 single-feature baselines | 补 rule baselines |
| cross-device/cross-cell generalization | 当前不支持 | pc4 holdout 对 ranking 无效 | 没有有效 holdout | 重新设计候选分组 |

## 13. 论文表述建议

可以写：

- 基于 PCell 特征学习得到的 DQI 与 Berlin V2X 下行吞吐存在相关性，并能在 top-1 候选选择中优于随机选择。
- bandwidth 消融导致 ranking 和 selection gain 明显下降，支持在 throughput-oriented DQI 中保留带宽项。

必须保守写：

- absolute-speed Doppler proxy 被作为 mobility-related CCI 记录并分析，但其边际贡献在 v1 cellular 实验中较弱。

不能写：

- 当前模型已经证明跨设备泛化。
- Doppler CCI 已经被证明是显著贡献特征。
- MLP-DQI 优于所有 lightweight rules。

可用于英文论文的谨慎表达：

> Under a chronological split of Berlin V2X A3D downlink measurements, the PCell-based DQI scores are consistently correlated with measured throughput and improve top-1 candidate selection over random choice.
>
> The bandwidth ablation leads to a clear degradation in ranking accuracy and top-1 throughput gain, supporting the inclusion of the bandwidth term in throughput-oriented DQI.
>
> The current absolute-speed Doppler proxy should be interpreted conservatively, as removing the CCI feature does not degrade the Ridge-DQI baseline in this run.

## 14. 下一轮最小实验计划

| 优先级 | 下一轮实验 | 目的 | 最小改动 | Go / No-Go 标准 |
| ---: | --- | --- | --- | --- |
| 1 | 增加 bandwidth-only、max-SNR、max-RSRP baselines | 检查强单变量 | 在现有 runner 中增加 rule scores | 若 MLP/Weighted 仍优于最佳 rule，则继续主线 |
| 2 | 为 ranking 指标增加 bootstrap CI | 检查统计稳定性 | 对 timestamp groups 重采样 | 若 Top-1 gain CI 仍为正，则结果更可靠 |
| 3 | 增加 group-size-aware reporting | 避免夸大 ranking 难度 | 增加 group size 表和过滤后指标 | 若结论在 size-2 限制下仍成立，则可保守写入 |

## 15. 最终决策

- 决策：Need More Evidence
- 主要理由：cellular v1 支持 DQI ranking 和 bandwidth contribution，但不支持 cross-device generalization 或 CCI 有效性。
- 当前最强证据：MLP-DQI Spearman 0.7717、Top-1 gain +25.95 Mbps；bandwidth ablation 让 Top-1 gain 降到 +13.86 Mbps。
- 当前最大风险：ranking groups 全部是 size 2，且缺少 single-feature baselines。
- 下一步必须做的最小实验：增加 bandwidth-only、max-SNR、max-RSRP baselines。
- 不建议继续做的方向：在补齐 rule baselines 和置信区间之前，不建议直接转向 RL、ESN-DDQN replay 或 Transformer-DQI。

## 16. 简短总结

这轮实验值得继续。当前最支持的是 cellular PCell 特征可用于 throughput-DQI 排序，尤其 bandwidth 有贡献。最大误判风险是把 size-2 ranking 和 chronological split 解释成强泛化。下一步应补 single-feature baseline 和置信区间。

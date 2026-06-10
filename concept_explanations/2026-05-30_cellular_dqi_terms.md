# 2026-05-30 Cellular-DQI 术语与模型解释

本文件用于记录实验对话中反复出现的概念、术语、模型和指标解释。它面向当前 Berlin V2X trace-driven DQI 实验，不是通用通信教材。

## 数据集与字段术语

| 术语 | 在当前实验中的含义 | 注意事项 |
| --- | --- | --- |
| Berlin V2X | 当前使用的公开真实 V2X 测量数据集。 | 主实验使用 `cellular_dataframe.parquet`，sidelink 结果保留为补充证据。 |
| cellular | 蜂窝链路数据，来自车辆终端与蜂窝基站之间的通信测量。 | 当前主实验使用 cellular 下行吞吐，不再把 sidelink 作为主线。 |
| sidelink | V2V 或 UE-to-UE 直连链路数据。 | 当前只作为 V2V reliability 补充，不作为 DQI 主证据。 |
| PCell | Primary Cell，即终端当前主服务小区。 | 当前只使用 PCell，因为 PCell 的 SNR、RSRP、带宽、小区字段更完整。 |
| SCell | Secondary Cell，即载波聚合中的辅小区。 | 当前 v1 不使用 SCell，因为缺失较多，后续可用于多小区候选扩展。 |
| A3D | Berlin V2X 原始表中的 `scenario == "A3D"` 场景标签。 | 当前实验只做操作性定义：A3D + downlink + datarate。未查原始说明前，不强行解释该缩写的语义。 |
| downlink | 下行链路，即基站到车载终端方向。 | 当前标签是下行吞吐 `datarate`。 |
| datarate | 原始吞吐字段，单位为 bit/s。 | 处理后保存为 `throughput_mbps = datarate / 1e6`。 |
| pc1 到 pc4 | Berlin V2X 中 4 个测量设备或车载终端编号。 | 当前设备行数不均衡，pc4 holdout 会退化为每个 timestamp 只有 1 个候选。 |
| timestamp | 测量时间戳。 | ranking 指标按 timestamp 分组，比较同一时刻的候选。 |
| channel_id | 当前实验中由 PCell Cell ID、下行频点、下行带宽组成的候选资源标识。 | 不是随机生成，也不是 sidelink 子信道。 |

## DQI 输入特征

| 特征 | 论文符号 | 当前字段映射 | 解释 |
| --- | --- | --- | --- |
| `snr_db` | $\gamma$ | `max(PCell_SNR_1, PCell_SNR_2)` | PCell 两个 SNR 测量值取最大，作为 SNR 代理。 |
| `rss_dbm` | $\xi$ | `PCell_RSRP_max` | 使用最大 RSRP 作为 RSS 或接收信号强度代理。 |
| `bandwidth_mhz` | $B$ | `PCell_Downlink_bandwidth_MHz` | 直接使用 PCell 下行带宽，当前不使用 `Sub_channels`。 |
| `cci` | $\rho$ | 由 `speed_kmh` 构造的 Doppler 代理 | 公式为 $\rho=\operatorname{clip}(1-|speed\_kmh/3.6 \cdot 5.9\times10^9 / 3\times10^8|/f_d^{ref},0,1)$。 |

当前 CCI 是 absolute-speed proxy，不是严格的基站径向 Doppler。它可以用于速度分层分析，但当前结果不能强支撑 Doppler CCI 的显著贡献。

## 标签与 DQI 含义

当前 `target_kind = "throughput"`。

`target_value = datarate / target_datarate`，并裁剪到 `[0, 1]`。在 A3D 下，`target_datarate = 350 Mbps`。因此当前 DQI 模型学习的是一个归一化吞吐质量分数。

当前 DQI 不是人为固定公式，而是候选资源在某一时刻的质量分数：

$$
\hat{\Phi}_t^j=f(\mathrm{snr\_db}_t^j,\mathrm{rss\_dbm}_t^j,\mathrm{bandwidth\_mhz}_t^j,\mathrm{cci}_t^j),\quad \hat{\Phi}_t^j\in[0,1]
$$

对同一个 timestamp 下的多个候选分别计算分数，就得到论文中的 DQI 向量 $\Phi'_t$。

## 当前 DQI 是否用多个时间拟合一个时刻

当前模型不是“只拟合一个时刻的 DQI”，也不是时间序列模型。

当前做法是：

1. 每一行数据表示一个 timestamp 下一个设备或小区候选的测量样本。
2. 用很多 timestamp 的样本训练一个静态映射函数 $f(\mathbf{x}_t^j)$。
3. 预测时，对某个 timestamp 的每个候选分别计算 DQI。
4. 当前模型没有把历史窗口、上一时刻 DQI 或序列注意力作为输入。

因此，当前实验验证的是“DQI 特征是否能映射到当前时刻的链路质量”，而不是“用历史 DQI 预测未来 DQI”。

## 三种 DQI 模型

### Weighted-DQI

Weighted-DQI 是手工加权基线。

当前实现步骤：

1. 对训练集中的每个特征做 `StandardScaler` 标准化。
2. 对标准化后的 `snr_db`、`rss_dbm`、`bandwidth_mhz`、`cci` 使用相等正权重求和。
3. 用 sigmoid 把分数压到 `[0, 1]`。

它基本不学习 target，只从训练集学习特征均值和方差。因此它适合作为 lightweight ranking baseline，不适合作为严格校准的吞吐预测器。

### Ridge-DQI

Ridge-DQI 是线性回归基线。

当前实现步骤：

1. 对输入特征做 `StandardScaler` 标准化。
2. 使用 Ridge regression 拟合 `target_value`。
3. Ridge 使用 L2 正则，避免线性系数过大。
4. 预测结果裁剪到 `[0, 1]`。

它学习的是：

$$
\hat{\Phi}_t^j=b+w_1z_{\mathrm{snr}}+w_2z_{\mathrm{rss}}+w_3z_{\mathrm{bandwidth}}+w_4z_{\mathrm{cci}}
$$

Ridge-DQI 适合解释特征贡献和做消融分析，也更适合作为 calibrated predictor 的基线。

### MLP-DQI

MLP-DQI 是非线性神经网络基线。

当前实现步骤：

1. 对输入特征做 `StandardScaler` 标准化。
2. 使用两层 MLP，隐藏层大小为 `(32, 16)`。
3. 激活函数为 ReLU，优化器为 Adam。
4. 使用 early stopping 和 validation fraction。
5. 输出裁剪到 `[0, 1]`。

MLP-DQI 可以学习非线性关系，例如 SNR、RSRP、带宽之间的组合效应。当前结果中，它是 strongest learned baseline。

## 指标解释

| 指标 | 含义 | 当前适合支持什么 | 不适合支持什么 |
| --- | --- | --- | --- |
| MAE | 预测 DQI 与真实归一化吞吐 target 的平均绝对误差。 | 数值拟合和校准能力。 | 不能单独证明 top-cell 选择好。 |
| MSE | 均方误差，对大误差更敏感。 | 检查严重预测偏差。 | 不直接说明排序能力。 |
| Pearson | 线性相关性。 | 预测分数和真实 target 是否线性一致。 | 不能充分说明非线性排序质量。 |
| Spearman | 排名相关性。 | DQI 是否能把好链路排在前面。 | 不能说明绝对数值是否校准。 |
| ranking accuracy | 每个 timestamp 中，预测 top-1 候选是否也是真实 throughput 最高候选。 | 局部 top-cell 或 top-resource 决策准确性。 | 在 group size 小时容易被放大。 |
| Top-1 throughput gain vs random | 选择预测 top-1 的真实吞吐，相比随机选一个候选的平均提升。 | DQI 选择是否带来实际吞吐收益。 | 不等于跨场景泛化能力。 |
| oracle | 每个 timestamp 都选择真实 throughput 最高候选。 | 上界参考。 | 不是可部署方法。 |
| regret | $\mathrm{regret}=\mathrm{oracle\ throughput}-\mathrm{selected\ throughput}$。 | 错误选择的代价。 | 需要进一步按场景、速度、带宽定位原因。 |

## Ranking group 为什么少于测试样本行数

测试样本行数表示“单条候选记录”的数量；ranking group 表示“同一个 timestamp 下可以相互比较的一组候选”。两者不是同一个单位。

当前测试集有 15,435 行，但只有 10,374 个不同 timestamp。其中 5,313 个 timestamp 只有 1 条候选记录，无法判断“预测 top-1 是否选对”，所以不能参与 ranking accuracy。剩下 5,061 个 timestamp 有 2 条候选记录，因此形成 5,061 个有效 ranking group。

这意味着当前 ranking 指标实际是在做二选一决策，而不是多候选密集排序。

## Cross-device generalization 是什么

Cross-device generalization 指模型在某些设备上训练，例如 pc1、pc2、pc3，然后在未参与训练的设备 pc4 上测试仍然有效。它考察的是模型是否学到了可迁移的链路质量规律，而不是只适应某几个设备的测量偏置、天线差异、路线差异或采样分布。

当前实验不能证明 cross-device generalization，因为 pc4-only 测试集中每个 timestamp 只有一个候选，无法形成有效 ranking group。当前结果只能说明 chronological split 下的同数据集时间分离验证有效，不能说明跨设备泛化有效。

Transformer 或自注意力不一定自动改善 cross-device generalization。只有当输入包含足够的时间序列、候选交互或设备无关模式时，自注意力才可能帮助建模时序变化和候选关系。若问题主要来自设备测量偏置、分布漂移或特征代理不一致，校准、domain adaptation、device-aware split 和更合理的 baseline 往往比直接换 Transformer 更关键。

## 多普勒效应与当前 CCI 建模的风险

从理论上看，多普勒效应不一定应该被简单当作一个与 SNR、RSS、bandwidth 并列的静态加权特征。更合理的理解是：多普勒反映信道随时间变化的速度，即当前高 SNR 或高 RSS 的可信持续时间。

如果多普勒很强，即使某一时刻 RSS 或 SNR 很高，该信道也可能很快衰落，因此“当前质量高”不等于“短期内可靠”。从这个角度看，CCI 更像是对瞬时质量分数的可信度、有效期或惩罚项：

$$
\mathrm{DQI}_{future}\approx q_{\mathrm{instant}}(\gamma,\xi,B)\cdot r_{\mathrm{coherence}}(\rho)
$$

其中 $q_{\mathrm{instant}}$ 表示当前瞬时质量，$r_{\mathrm{coherence}}$ 表示信道质量在未来短窗口内保持可信的程度。

当前实验把 CCI 与 SNR、RSS、bandwidth 并列输入同一时刻 throughput 拟合，这可能低估多普勒的作用。因为当前 throughput 标签已经由同一时刻的无线链路和调度结果产生，SNR/RSRP 可能已经吸收了很多即时信道影响；而 Doppler 更可能影响未来质量稳定性，而不是同一时刻吞吐。

## 当前结果的简要解释

当前 cellular 主实验显示：

- MLP-DQI 的 Spearman 最高，适合作为 strongest learned baseline。
- Weighted-DQI 的 ranking accuracy 和 Top-1 gain 很强，但 MAE 较差，说明它更像排序打分器。
- Ridge-DQI 的 MAE 最低，适合作为校准和消融解释基线。
- bandwidth 消融明显变差，支持论文中保留 $B$。
- CCI 消融没有变差，因此不能声称当前 Doppler proxy 有显著贡献。

# Codex Prompt for V2X Trace-Driven CVN Experiments

> Copy or keep this file as the opening context for Codex inside the independent experiment project.

## Recommended Opening Prompt

你现在位于一个新的实验项目目录中。这个项目服务于一篇关于 cognitive vehicular networks (CVNs) 中 dynamic spectrum access (DSA) 的 IEEE 期刊论文修订。请先扫描当前实验项目目录，建立清晰的实验工程结构，然后围绕“公开真实 V2X/V2V 信道数据驱动的 DQI 与 QoS 验证”开展工作。

### 论文背景

原论文题目为：

**A High-Quality ESN-DDQN-Based Adaptive Access Algorithm for Cognitive Vehicular Networks**

论文研究场景是认知车联网。多个 vehicular terminals (VTs) 作为 secondary users (SUs)，在 primary users (PUs) 授权频谱上进行动态接入。系统需要在保护 PU 的同时提升 VT 的通信质量。

当前论文方法包括三个模块：

1. **DQI 信道质量评估模块**：输入 SNR、RSS、bandwidth 和 channel coherence indicator (CCI)，输出每个信道的 dynamic quality index (DQI)。
2. **Attention-LSTM 信道占用预测模块**：预测短期未来信道空闲概率。
3. **ESN-DDQN 自适应接入模块**：基于感知结果、DQI 和预测概率，选择 channel 和 overlay/underlay access mode。

当前状态向量可表示为：

$$
S_t^i = \{\delta_t^i, \Phi_t', \theta_t\}
$$

其中，$\delta_t^i$ 是 VT $i$ 的瞬时感知结果，$\Phi_t'$ 是 DQI 向量，$\theta_t$ 是预测空闲概率向量。

### 审稿意见与实验动机

审稿专家主要质疑：

- DQI 缺少明确 target、training label、loss function 和 validation。
- Transformer 用于低维信道特征可能过度设计。
- 纯仿真验证可信度不足，缺少真实 V2X/V2V 信道数据或 USRP/SDR 级别验证。
- 感知结果、DQI 和预测概率可能存在状态冗余，需要通过实验说明它们是多时间尺度互补信息。

本实验项目的目标不是立即复现完整 ESN-DDQN 主算法，而是优先补强论文中最薄弱的 DQI 和真实信道验证部分，把论文从“纯仿真”增强为：

**simulation + public real V2X trace-driven validation**

需要诚实表述：这不是作者自建 USRP testbed，而是基于公开真实 V2X/V2V 测量数据的外部验证。

### 优先数据集

请优先围绕以下公开数据集设计实验：

1. **Berlin V2X**
   - 适合 DQI、QoS 预测和 trace-driven validation。
   - 关注字段：SNR、RSSI、RSRP、RSRQ、noise power、Rx power、GPS、speed、delay、datarate、jitter、packet error rate 或 packet success proxy。

2. **BME v2xdatasets**
   - 更贴近 ITS-G5 / IEEE 802.11p 实车 V2X 报文。
   - 关注字段：Rx power、Rx noise、MCS、channel number、packet-level traces、vehicle position。

3. **SEE-V2X**
   - 可作为 C-V2X / USRP-related 证据补充。
   - 关注字段：throughput、latency、packet loss、MAC traces、USRP-captured sidelink information。

如果数据源需要人工下载或权限申请，请不要伪造数据。应先写清楚下载步骤、字段预期、缺失字段替代方案和实验降级方案。

### 第一阶段实验目标：DQI 可训练性与可验证性

优先构建 DQI 的真实 trace-driven 训练/验证流程。

输入特征建议：

$$
\mathbf{x}_t^j =
[\gamma_t^j, \xi_t^j, B_t^j, \rho_t^j]
$$

其中，$\gamma_t^j$ 表示 SNR 或由信号/噪声字段推导出的 SNR，$\xi_t^j$ 表示 RSS/RSSI/Rx power，$B_t^j$ 表示带宽或资源配置代理，$\rho_t^j$ 表示由速度、Doppler 或链路稳定性构造的 CCI。

如果真实数据中没有完整字段，可以采用可解释的替代特征，但必须记录替代原因。

候选 DQI target：

1. 归一化 throughput：

$$
y_t^j = \mathrm{Norm}(R_t^j)
$$

2. 归一化 packet success probability：

$$
y_t^j = 1 - \mathrm{PER}_t^j
$$

3. 物理启发式伪标签：

$$
y_t^j =
\mathrm{Norm}\left(B_t^j\log_2(1+\gamma_t^j)\right)\cdot \rho_t^j
$$

训练损失可先采用 MSE：

$$
\mathcal{L}_{\mathrm{DQI}}
=
\frac{1}{|\mathcal{D}|}
\sum_{(t,j)\in\mathcal{D}}
\left(\Phi_t^{\prime j}-y_t^j\right)^2
$$

如果 target 是 packet success 二分类，可采用 binary cross entropy。

### DQI Baselines

必须比较简单基线，回应“Transformer 过度设计”的审稿意见：

| 方法 | 目的 |
|---|---|
| Weighted-DQI | 检验手工加权是否足够 |
| MLP-DQI | 检验无 attention 的非线性模型是否足够 |
| Transformer-DQI | 检验跨时间/跨链路 attention 是否带来收益 |
| No-DQI / feature removed | 检验质量感知特征整体贡献 |

Weighted-DQI 可写为：

$$
\Phi_{w,t}^{j}
=
\sigma\left(
w_1\tilde\gamma_t^j
+ w_2\tilde\xi_t^j
+ w_3\tilde B_t^j
+ w_4\rho_t^j
\right)
$$

### 评价指标

请优先输出以下指标：

- DQI target prediction MSE / MAE。
- DQI 与 throughput / packet success / PER 的 Pearson 和 Spearman correlation。
- DQI ranking accuracy：预测的最佳信道是否等于真实最佳信道。
- Top-k channel selection gain：选择预测 Top-k 信道时的平均真实 throughput 或 packet success。
- Cross-dataset generalization：例如 Berlin V2X 训练，BME 测试；或反过来。
- Feature ablation：去掉 CCI、去掉 RSS、去掉 SNR 后的性能变化。

### 第二阶段实验目标：真实 trace-driven QoS 预测

在 DQI 可验证后，再做短期 QoS 预测：

- 输入过去 $T$ 个时隙的链路质量序列。
- 预测下一时刻 throughput、PER、packet success 或 link-quality class。
- 比较 persistence baseline、AR/linear model、MLP、LSTM、Attention-LSTM。

该实验用于支撑论文中的 prediction module，但不要先于 DQI 实验开展。

### 第三阶段实验目标：Trace-Driven Adaptive Access

在前两阶段稳定后，再尝试将真实 trace 转换为 DSA replay environment：

- 把不同车辆链路、不同时间窗或不同资源视为候选 channel。
- 用真实 trace 中的 RSS/SNR/throughput/PER 作为环境反馈。
- 先实现简单策略：best-DQI、best-predicted-idle、random、oracle。
- 再考虑接入 ESN-DDQN。

不要一开始就实现完整 RL。先验证 DQI 和预测模块，否则实验风险过高。

### 工程要求

请按以下目录组织项目：

- `data/raw/`：原始公开数据，不手动改动。
- `data/processed/`：清洗后的统一格式数据。
- `src/`：数据加载、特征构造、模型、评价代码。
- `configs/`：数据集路径、模型参数、实验参数。
- `notebooks/`：探索性分析。
- `results/`：实验输出、表格、指标 JSON/CSV。
- `reports/`：实验报告和论文可用图表。
- `docs/`：数据说明、字段映射、实验设计说明。

代码要求：

- 不要伪造下载不到的数据。
- 不要伪造实验结果。
- 每个数据集都要先写字段映射文档。
- 每个实验都要保存 config、random seed、metrics 和运行日志。
- 优先做最小可运行 pipeline，再扩展复杂模型。
- 所有图表必须能从脚本复现。

### 第一轮任务建议

请先完成以下任务：

1. 扫描当前项目目录，确认是否已有数据、脚本或配置。
2. 创建标准实验目录结构。
3. 写 `docs/dataset_plan.md`，列出 Berlin V2X、BME v2xdatasets、SEE-V2X 的下载方式、字段预期、可用于 DQI 的字段和风险。
4. 写 `docs/experiment_plan.md`，规划 DQI trace-driven validation 的最小实验。
5. 如果没有数据，先实现数据 schema 和 placeholder loader，不要生成假数据。
6. 给出下一步需要用户手动下载的数据链接和放置路径。

### 最重要的约束

本项目服务于论文修订，不是为了做一个泛泛的数据分析项目。所有实验都必须能回答审稿意见：

- DQI 到底学什么？
- DQI 是否和真实链路质量相关？
- Transformer-DQI 是否比简单 DQI 有必要？
- 真实 V2X trace 是否支持论文中的质量感知接入设计？
- 如果不能替代 USRP 自建实验，如何诚实地作为外部真实数据验证补充？


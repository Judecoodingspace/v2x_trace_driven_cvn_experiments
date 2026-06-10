# 2026-06-10 Berlin Cellular-DQI v11 Temporal Transformer CCI Robustness Result Analysis

## 1. 实验目标复述

- 实验编号：`berlin_cellular_dqi_downlink_v11_temporal_transformer_cci_robustness`
- 核心假设：如果 CCI 主要影响未来链路稳定性，那么使用 60 秒历史序列的 Transformer 应该比 v10 的历史统计 Ridge 更好地建模 future-DQI。
- 对应失败模式：静态 `BW+SNR+CCI` 或 CCI interaction 只能给出小幅收益，不能充分捕捉信道随时间变化。
- 对应论文论点：Transformer-DQI 只有在显著超过强时序基线时，才有资格作为主方法或重要扩展。
- baseline：`hist_target_mean_30s_fallback`、`ridge_temporal_30s`、`ridge_temporal_all`，以及静态 `ridge_snr_bw_cci_interactions`。
- 本轮改动：新增 `transformer_temporal_60s`，输入 `snr_db`、`bandwidth_mhz`、`cci`、当前吞吐、当前 target、速度和相对时间。
- 应保持不变的变量：数据集、future horizon、chronological split、timestamp-group bootstrap、CCI/time/time-block 分层和 top-channel holdout 诊断。

结论先行：v11 证明时序信息仍然有效，但没有证明 Transformer 必要。`transformer_temporal_60s` 在 3/5/10 秒 horizon 上均显著弱于 `ridge_temporal_all`，也没有超过简单的 30 秒历史均值回退基线的 Top-1 选择收益。

## 2. 实验设置一致性检查

| 检查项 | 期望设置 | 实际设置 | 是否一致 | 风险说明 |
| --- | --- | --- | --- | --- |
| 数据集 | Berlin V2X cellular downlink samples | `data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet` | 是 | 与 v10 一致 |
| future horizon | 3/5/10 秒 | 3/5/10 秒 | 是 | 主分析仍以 3 秒为核心 |
| split | timestamp-safe chronological fallback | `chronological_70_30` | 是 | `pc4` holdout 因无多候选 ranking group 继续无效 |
| future label | split 后构造，不插值 | `constructed_after_split=true`，`interpolation=none` | 是 | 可避免直接 future leakage |
| sequence policy | 只含过去和当前，不含未来 | `includes_current_timestep=true`，`excludes_future_timestep=true` | 基本一致 | 当前吞吐进入序列，模型不再是纯静态 DQI scorer |
| sequence length | 60 秒窗口，最大 60 token | `max_history_seconds=60`，`max_sequence_length=60` | 是 | 测试集历史覆盖充足 |
| Transformer 配置 | 小型 CPU Transformer | `d_model=32`，2 层，4 heads，batch 4096，8 epochs | 是 | 训练轮数偏少，但训练集主 split 未 early stop |
| baseline | 必须比较 v10 强基线 | 已含 `ridge_temporal_all`、`ridge_temporal_30s`、history fallback | 是 | baseline 充分，且强于 Transformer |
| CI | timestamp-group bootstrap | 1000 次 percentile 95% | 是 | MAE paired delta 有加权口径不一致，见第 11 节 |
| 契约文件 | `experiment_contract.md` | 未找到 | 否 | 设置审计只能依据 config、脚本和历史记录 |

## 3. 数据划分与评估有效性

### 3.1 当前划分方式

当前仍是 chronological 70/30 时间划分。原计划的 `pc4` device holdout 不可用于 ranking，因为 `pc4` 测试集中多候选 timestamp group 数为 0，低于最小要求 100。

### 3.2 可以支撑的结论

- 可以支撑同一数据集、时间分离条件下的 temporal future-DQI 预测比较。
- 可以支撑 Transformer 与 v10 强时序基线之间的相对优劣。
- 可以支撑 CCI、速度、测试时间块和 top-channel holdout 下的稳健性诊断。

### 3.3 不能支撑的结论

- 当前结果不能支撑 cross-device generalization。
- 当前结果不能支撑严格 cross-cell generalization。
- 当前结果不能证明真实同一车辆同时多小区选择，因为有效 ranking group 全部是二选一。

### 3.4 论文表述建议

应写作 temporal split evaluation 或 timestamp-safe chronological evaluation。不要写成 cross-device、cross-cell 或真实多小区同步选择验证。

## 4. Ranking Group 难度分析

| Horizon | 测试行数 | timestamp 数 | group size = 1 | group size = 2 | 有效 ranking group | group size >= 5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 s | 14,278 | 9,942 | 5,606 (56.4%) | 4,336 (43.6%) | 4,336 | 0 |
| 5 s | 13,603 | 9,643 | 5,683 (58.9%) | 3,960 (41.1%) | 3,960 | 0 |
| 10 s | 12,236 | 8,941 | 5,646 (63.1%) | 3,295 (36.9%) | 3,295 | 0 |

当前 ranking accuracy 本质是二选一准确率，不是大候选池排序能力。Top-1 gain 仍有意义，因为它直接统计被选候选的真实 future throughput，但论文中需要避免把它夸大为大规模资源池选择。

## 5. 核心指标对比

| Horizon | 方法 | MAE | Spearman | Ranking accuracy | Top-1 gain | Mean regret |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3 s | `hist_target_mean_30s_fallback` | 0.0577 | 0.8245 | 0.8900 | 28.14 Mbps | 1.79 Mbps |
| 3 s | `ridge_temporal_30s` | 0.0457 | 0.8977 | 0.9045 | 28.74 Mbps | 1.19 Mbps |
| 3 s | `ridge_temporal_all` | 0.0411 | 0.9117 | 0.9142 | 28.95 Mbps | 0.98 Mbps |
| 3 s | `transformer_temporal_60s` | 0.0554 | 0.8085 | 0.8148 | 26.18 Mbps | 3.75 Mbps |
| 5 s | `hist_target_mean_30s_fallback` | 0.0612 | 0.8048 | 0.8896 | 28.70 Mbps | 1.93 Mbps |
| 5 s | `ridge_temporal_all` | 0.0471 | 0.8854 | 0.9164 | 29.57 Mbps | 1.06 Mbps |
| 5 s | `transformer_temporal_60s` | 0.0566 | 0.8128 | 0.8472 | 27.49 Mbps | 3.15 Mbps |
| 10 s | `hist_target_mean_30s_fallback` | 0.0672 | 0.7658 | 0.8929 | 29.72 Mbps | 2.00 Mbps |
| 10 s | `ridge_temporal_all` | 0.0563 | 0.8360 | 0.9117 | 30.54 Mbps | 1.18 Mbps |
| 10 s | `transformer_temporal_60s` | 0.0655 | 0.7516 | 0.8364 | 27.77 Mbps | 3.95 Mbps |

主要读法：

- `ridge_temporal_all` 是本轮 previous best，所有主指标均优于 Transformer。
- Transformer 的 MAE 略优于 `hist_target_mean_30s_fallback`，但 Top-1 gain、ranking accuracy 和 regret 都更差。
- 如果任务目标是 top-cell 或 top-resource selection，Transformer 不能作为主方法。
- 如果任务目标只是 calibrated future-DQI regression，Transformer 也没有超过 `ridge_temporal_all`。

## 6. Paired Delta 统计结论

Transformer 相对 `ridge_temporal_all`：

| Horizon | 指标 | Delta | 95% CI | 方向判断 |
| ---: | --- | ---: | --- | --- |
| 3 s | Ranking accuracy | -0.0994 | [-0.1116, -0.0872] | 显著更差 |
| 3 s | Top-1 gain | -2.77 Mbps | [-3.08, -2.46] | 显著更差 |
| 3 s | Mean regret | +2.77 Mbps | [2.44, 3.10] | 显著更差 |
| 5 s | Ranking accuracy | -0.0692 | [-0.0806, -0.0581] | 显著更差 |
| 5 s | Top-1 gain | -2.09 Mbps | [-2.45, -1.73] | 显著更差 |
| 5 s | Mean regret | +2.09 Mbps | [1.77, 2.41] | 显著更差 |
| 10 s | Ranking accuracy | -0.0753 | [-0.0880, -0.0628] | 显著更差 |
| 10 s | Top-1 gain | -2.77 Mbps | [-3.26, -2.30] | 显著更差 |
| 10 s | Mean regret | +2.77 Mbps | [2.31, 3.23] | 显著更差 |

Transformer 相对 `hist_target_mean_30s_fallback` 的 Top-1 gain 也显著更低：3 秒 -1.96 Mbps，5 秒 -1.21 Mbps，10 秒 -1.95 Mbps，三者 CI 都不跨 0。

因此 v11 的统计结论不是“Transformer 有小幅提升”，而是“Transformer 在选择收益和 regret 上显著落后于简单历史统计模型”。

## 7. CCI 分层解释

3 秒 horizon 下，`ridge_temporal_all` 在所有 CCI 分层中都优于 Transformer：

| CCI stratum | `ridge_temporal_all` Top-1 gain | Transformer Top-1 gain | Delta | 机制解释 |
| --- | ---: | ---: | ---: | --- |
| low coherence / high Doppler | 22.73 Mbps | 18.59 Mbps | -4.13 Mbps | Transformer 在最需要鲁棒性的高 Doppler 区间反而明显变差 |
| mid coherence | 26.04 Mbps | 21.80 Mbps | -4.24 Mbps | 中等 CCI 区间也没有学到更强序列判别 |
| high coherence / low Doppler | 33.67 Mbps | 32.29 Mbps | -1.37 Mbps | 低 Doppler 区间差距较小，但仍落后 |

这说明 v11 不能支持“Transformer 更擅长处理 CCI / Doppler 造成的时间变化”。相反，最关键的 low-coherence 组中 Transformer 的 Top-1 选择收益损失最大。

## 8. 速度分层解释

3 秒 horizon 下，Transformer 相对 `ridge_temporal_all` 的 Top-1 delta：

| Speed bin | Ranking accuracy delta | Top-1 delta | Regret delta |
| --- | ---: | ---: | ---: |
| 0-5 km/h | -0.0585 | -1.37 Mbps | +1.37 Mbps |
| 5-30 km/h | -0.1390 | -3.61 Mbps | +3.61 Mbps |
| 30-60 km/h | -0.1182 | -3.78 Mbps | +3.78 Mbps |
| >60 km/h | -0.1395 | -6.93 Mbps | +6.93 Mbps |

高速组样本较少，但方向最差。当前结果不能写成 Transformer 改善高速或强 Doppler 稳定性。

## 9. 时间块稳定性

3 秒 horizon 下，Transformer 相对 `ridge_temporal_all` 在 early/mid/late test block 均落后：

| Test block | Ranking accuracy delta | Top-1 delta | Regret delta |
| --- | ---: | ---: | ---: |
| early_test | -0.0675 | -1.15 Mbps | +1.15 Mbps |
| mid_test | -0.1032 | -3.01 Mbps | +3.01 Mbps |
| late_test | -0.1058 | -3.02 Mbps | +3.02 Mbps |

这说明劣势不是由单一测试时间段造成的。

## 10. Channel Holdout 诊断

top-8 channel holdout 中，Transformer 相对 `ridge_temporal_all`：

| 指标 | 结果 |
| --- | ---: |
| channel 数 | 8 |
| Top-1 delta 为正的 channel | 3 / 8 |
| 平均 Top-1 delta | -0.75 Mbps |
| 中位 Top-1 delta | -0.09 Mbps |
| 最差 Top-1 delta | -4.53 Mbps |
| 最好 Top-1 delta | +0.12 Mbps |
| 平均 ranking accuracy delta | -0.0934 |
| 平均 MAE delta | +0.0102 |

v10 的进入门槛要求 Transformer 在 leave-channel-out 诊断上超过 `ridge_temporal_all`。v11 没有达到该门槛。尤其 `pcell:21:dl_freq2850:bw20` 上 Top-1 delta 为 -4.53 Mbps，ranking accuracy delta 为 -0.5441，是明显失败点。

## 11. 统计和实现口径风险

### 11.1 MAE paired CI 的口径不一致

`paired_delta_confidence_intervals()` 对 MAE bootstrap 使用 timestamp group 的 per-group MAE 均值，而 `point_delta_left_minus_right` 来自总体 point metrics。二者分别接近 group-unweighted 与 row-weighted 口径，因此 MAE 点估计有时不落在 CI 内。

这影响 MAE paired CI 的严格解释，但不影响 ranking accuracy、Top-1 gain 和 mean regret 的方向判断。v11 的关键结论主要依赖 Top-1 gain、ranking accuracy 和 regret。

### 11.2 Transformer 训练轮数偏少

主 split 训练 8 epochs，3 秒和 5 秒 best epoch 都是第 8 轮，10 秒 best epoch 是第 7 轮，没有触发 early stopping。后续若要确认不是训练不足，可以补做更长训练和多 seed。

但即使存在训练不足，当前 v11 结果也不能被写成正结果。最多写成“当前小型 Transformer 未能超过强时序统计基线”。

### 11.3 输入目标语义

Transformer sequence 输入包含当前 `throughput_mbps` 和当前 `target_value`，所以它是 temporal robustness predictor，不是纯 instantaneous DQI scorer。论文中必须和轻量静态 DQI 主公式区分。

## 12. 论文论点支撑映射

| 论文论点 | v11 支持程度 | 证据 | 写法建议 |
| --- | --- | --- | --- |
| 历史时序信息对 future-DQI 有效 | 强支持，但主要来自 v10 Ridge | `ridge_temporal_all` 显著优于静态 `ridge_snr_bw_cci_interactions` | 保留 temporal robustness supplement |
| Transformer 比简单时序统计更强 | 不支持 | Transformer Top-1 gain 低于 `ridge_temporal_all` 2.09-2.77 Mbps | 不应作为主方法 |
| Transformer 改善 CCI/Doppler 鲁棒性 | 不支持 | low/mid CCI 组 Top-1 delta 分别 -4.13、-4.24 Mbps | 不写该结论 |
| Transformer 改善跨信道泛化 | 不支持 | channel holdout 平均 Top-1 delta -0.75 Mbps，仅 3/8 为正 | 不写该结论 |
| CCI 应作为未来稳定性机制 | 仍可支持 | v10/v11 中 temporal baselines 在 CCI 分层均强于静态模型 | 写成机制和扩展，不写成 Transformer 证据 |

## 13. 最终决策

- 决策：No-Go for Transformer as main method。
- 主要理由：`transformer_temporal_60s` 在 3/5/10 秒 horizon 上均显著弱于 `ridge_temporal_all`，Top-1 gain 和 regret 的 paired CI 不跨 0。
- 当前最强模型：`ridge_temporal_all`。
- 当前可保留结论：历史窗口特征能显著改善 future-DQI temporal robustness。
- 当前不能保留结论：Transformer-DQI 有必要、Transformer 改善 CCI 鲁棒性、Transformer 改善跨信道泛化。
- 论文建议：主线继续采用轻量可解释的 `BW+SNR` instantaneous DQI；CCI 写成 future-stability/coherence moderator；v10 的 temporal Ridge 作为时序鲁棒性补充；v11 Transformer 作为负结果或消融，不进入主方法。

## 14. 下一步最小实验建议

1. 若还想给 Transformer 一次公平机会，只做最小补充：多 seed、16/32 epochs、较小 batch、加入 explicit history summary token，并继续以 `ridge_temporal_all` 为门槛。
2. 如果目标是论文推进，优先停止 Transformer 路线，把 v9/v10 结果整理成 CCI future-stability mechanism 表。
3. 修复 paired MAE CI 的口径：要么点估计也用 group-unweighted MAE，要么 bootstrap 也按 row-weighted MAE 聚合。
4. 对 `pcell:21:dl_freq2850:bw20` 和 low-coherence 组做 failure case 抽样，解释 Transformer 在关键鲁棒场景下失败的原因。


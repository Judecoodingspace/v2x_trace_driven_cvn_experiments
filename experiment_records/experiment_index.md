# 实验索引

| 日期 | 运行编号 | 数据集 | 标签 | 划分方式 | 主要输出 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-05-30 | `berlin_sidelink_dqi_paper_aligned_v1` | Berlin V2X sidelink | packet success | sidelink 场景/时间划分 | V2V reliability 补充证据 | 已完成，补充实验 |
| 2026-05-30 | `berlin_cellular_dqi_downlink_v1` | Berlin V2X cellular PCell A3D downlink | 归一化吞吐 | timestamp-safe chronological 70/30 回退 | cellular-DQI 主证据 | 已完成，主实验 |
| 2026-05-30 | `berlin_cellular_dqi_downlink_v2_baseline_ci` | Berlin V2X cellular PCell A3D downlink | 归一化吞吐 | timestamp-safe chronological 70/30 回退 | rule baseline、bootstrap CI、group-size 风险审计 | 已完成，主实验补强 |
| 2026-05-31 | `berlin_cellular_dqi_downlink_v3_future_stability` | Berlin V2X cellular PCell A3D downlink | 未来归一化吞吐 | timestamp-safe chronological 70/30 回退 | CCI future-stability、同带宽分层、候选语义审计 | 已完成，主实验机制补强 |
| 2026-05-31 | `berlin_cellular_candidate_pool_v4` | Berlin V2X cellular PCell A3D downlink | 观测吞吐候选标签 | timestamp-safe chronological 70/30 回退后构造 | trace-augmented same-device K=10 candidate pool | 已完成，数据扩充 |
| 2026-05-31 | `berlin_cellular_dqi_candidate_pool_v5_evidence` | Berlin V2X cellular PCell A3D downlink candidate pool | future/current candidate QoS | exact timestamp + same-device route window | candidate-pool ranking evidence、spectral efficiency 辅助分析 | 已完成，候选池主证据 |
| 2026-05-31 | `berlin_cellular_dqi_downlink_v6_feature_subset_future_stability` | Berlin V2X cellular PCell A3D downlink | 3 秒未来归一化吞吐 | timestamp-safe chronological 70/30 回退 | 单特征/特征组合 future-stability、CCI interaction/penalty | 已完成，特征子集论证 |
| 2026-05-31 | `berlin_cellular_dqi_candidate_pool_v7_baseline_ci` | Berlin V2X cellular PCell A3D downlink candidate pool | future/current candidate QoS | exact timestamp + same-device route window | current-anchor baseline、top-k、bootstrap CI、paired delta CI、same-bandwidth feature contrast | 已完成，下一步主证据 |
| 2026-05-31 | `berlin_cellular_dqi_candidate_pool_v7_feature_contribution_supplement` | Berlin V2X cellular PCell A3D downlink candidate pool | window-current candidate QoS | same-device route window K=10 | window-current 特征排列组合、paper table、gated CCI score | 已完成，论文特征贡献补充 |
| 2026-05-31 | `berlin_cellular_dqi_downlink_v3_doppler_stability_analysis` | Berlin V2X cellular PCell A3D downlink | 当前到未来吞吐稳定性 | timestamp-safe chronological 70/30 回退 | Doppler/CCI 作为稳定性条件变量、drop risk、quality interaction | 已完成，机制分析 |
| 2026-06-10 | `berlin_cellular_dqi_downlink_v8_rss_future_contribution` | Berlin V2X cellular PCell A3D downlink | 3 秒未来归一化吞吐 | timestamp-safe chronological 70/30 回退 | RSS/RSRP 对 SNR+BW future-stability 的 paired delta CI | 已完成，RSS 机制诊断 |
| 2026-06-10 | `berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics` | Berlin V2X cellular PCell A3D downlink candidate pool | window-current candidate QoS | same-device route window K=10 | RSS/RSRP 对 SNR+BW 的整体与分层 paired delta CI | 已完成，RSS 偏置诊断 |
| 2026-06-10 | `berlin_cellular_dqi_downlink_v9_cci_future_stability_audit` | Berlin V2X cellular PCell A3D downlink | 1/3/5 秒未来归一化吞吐与稳定性标签 | timestamp-safe chronological 70/30 回退，top-channel holdout 诊断 | CCI decay gap、CCI-aware scorer paired CI、跨时间/跨信道鲁棒性边界 | 已完成，CCI future-stability 机制诊断 |
| 2026-06-10 | `berlin_cellular_dqi_downlink_v10_temporal_cci_robustness` | Berlin V2X cellular PCell A3D downlink | 3/5/10 秒未来归一化吞吐 | timestamp-safe chronological 70/30 回退，top-channel holdout 诊断 | 10/30/60 秒历史窗口 temporal features、paired CI、CCI/time-block 分层 | 已完成，Transformer 前置强基线 |

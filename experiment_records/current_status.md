# 当前实验状态

最后更新日期：2026-06-10

## 当前主线

当前主线已经从 sidelink reliability validation 切换到 cellular 基站端 DQI validation。

当前最新主实验如下：

- 运行编号：`berlin_cellular_dqi_candidate_pool_v7_baseline_ci`
- 数据集：Berlin V2X cellular PCell candidate pool v4
- 场景过滤：`scenario == "A3D"`、`direction == "downlink"`、`measured_qos == "datarate"`
- 特征范围：只使用 PCell
- 主标签：candidate QoS，包括 `exact_future` 的 3 秒 future throughput 和 `window_current` 的候选观测时刻 current throughput
- 主候选池：`same_device_window`，900 秒历史窗口，每组 K=10
- 模型：Weighted/Ridge/MLP full，Ridge/MLP feature subsets
- baseline：current-anchor、min-age、recency-rank、bandwidth-only、max-SNR、max-RSRP、SNR+bandwidth rule
- 新增统计：candidate-group bootstrap 95% CI、paired delta CI、Top-3 oracle hit、NDCG@3/NDCG@5、same-bandwidth feature contrast

当前辅助机制实验：

- 运行编号：`berlin_cellular_dqi_downlink_v6_feature_subset_future_stability`
- 目的：用 3 秒 future label 检查单特征和特征组合的独立预测能力。
- 主要结论：future top-1 gain 中 bandwidth-only 仍最强；SNR+BW 改善 Spearman/MAE，但不能证明选择收益超过 bandwidth-only。
- 运行编号：`berlin_cellular_dqi_downlink_v8_rss_future_contribution`
- 目的：回到原始 v3/v6 future-stability 数据集，检查 RSS/RSRP 在当前位置预测未来 3 秒 DQI 时是否提供独立贡献。
- 主要结论：加入 RSS 使 `ridge_snr_bw` 的 MAE 略降，但使 Top-1 future gain 显著下降，说明 RSS 更像拟合信号而不是稳定排序收益信号。
- 运行编号：`berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics`
- 目的：在 v4 900 秒 K=10 candidate pool 上检查 RSS/RSRP 的排序贡献是否受带宽、设备、小区/频道和候选年龄偏置影响。
- 主要结论：在 `window_current` 多候选排序中，`BW+SNR+RSS` 相对 `BW+SNR` 的 Top-1 gain 为显著负贡献；负效应随候选年龄增大而放大。
- 运行编号：`berlin_cellular_dqi_downlink_v9_cci_future_stability_audit`
- 目的：在原始 future-stability 数据集上验证 CCI 是否更适合作为未来 DQI 稳定性因子，而不是当前吞吐拟合的普通并列特征。
- 主要结论：low CCI 在相同瞬时 DQI bin 内有更高的 future drop risk 和更低的 stable rate；CCI 交互项在 3 秒和 5 秒 future ranking 中有小幅显著收益，但 top-channel holdout 尚未稳定复现。
- 运行编号：`berlin_cellular_dqi_downlink_v10_temporal_cci_robustness`
- 目的：验证 10/30/60 秒历史窗口是否能显著提升 CCI 影响下的 future-DQI 鲁棒预测，并为 Transformer 提供强基线。
- 主要结论：temporal Ridge 显著超过静态 `BW+SNR+CCI interaction`，3 秒 Top-1 future gain 提升约 +4.67 Mbps；top-channel holdout 平均为正，但仍有部分 channel 为负。

## 当前产物

处理后的数据：

- `data/processed/berlin_v2x/dqi_cellular_downlink_samples.parquet`
- `data/processed/berlin_v2x/dqi_cellular_downlink_summary.json`
- `data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4.parquet`
- `data/processed/berlin_v2x/dqi_cellular_candidate_pool_v4_summary.json`

指标与日志：

- `results/logs/berlin_cellular_dqi_downlink_v1_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v1_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v1_predictions.csv`
- `results/logs/berlin_cellular_dqi_downlink_v3_future_stability_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v3_future_stability_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v3_future_stability_predictions.csv`
- `results/logs/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_predictions.csv`
- `results/logs/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_config.json`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_metrics.json`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_predictions.csv`
- `results/logs/berlin_cellular_dqi_downlink_v8_rss_future_contribution_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_predictions.csv`
- `results/logs/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_config.json`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_metrics.json`
- `results/metrics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_predictions.csv`
- `results/logs/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_predictions.csv`
- `results/logs/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_config.json`
- `results/metrics/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_metrics.json`
- `results/metrics/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_predictions.csv`

表格：

- `reports/tables/berlin_cellular_dqi_downlink_v1_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v1_bandwidth_bins.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v1_speed_bins.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v2_baseline_ci_group_sizes.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_group_sizes.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_bandwidth_strata.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v3_future_stability_candidate_audit.csv`
- `reports/tables/berlin_cellular_candidate_pool_v4_audit.csv`
- `reports/tables/berlin_cellular_candidate_pool_v4_group_sizes.csv`
- `reports/tables/berlin_cellular_candidate_pool_v4_candidate_age.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_metrics.csv`
- `reports/tables/berlin_cellular_dqi_downlink_v6_feature_subset_future_stability_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_metrics.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_topk_metrics.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_bootstrap_ci.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_paired_delta_ci.csv`
- `reports/tables/berlin_cellular_dqi_candidate_pool_v7_baseline_ci_same_bandwidth_feature_contrast.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_metrics.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_paired_delta_ci.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_downlink_v8_rss_future_contribution_paper_table.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_metrics.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_paired_delta_ci.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_rss_bias_summary.csv`
- `reports/tables/2026-06-10_v8_rss_diagnostics/berlin_cellular_dqi_candidate_pool_v8_rss_bias_diagnostics_paper_table.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_metrics.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_paired_delta_ci.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_stability_by_cci.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_instant_dqi_cci_interaction.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_cci_decay_gap_ci.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_channel_holdout.csv`
- `reports/tables/2026-06-10_v9_cci_future_stability/berlin_cellular_dqi_downlink_v9_cci_future_stability_audit_paper_table.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_metrics.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_paired_delta_ci.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_stratified_metrics.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_history_coverage.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_channel_holdout.csv`
- `reports/tables/2026-06-10_v10_temporal_cci_robustness/berlin_cellular_dqi_downlink_v10_temporal_cci_robustness_paper_table.csv`

图片：

- `reports/figures/cellular/model_fit/`
- `reports/figures/cellular/feature_ablation/`
- `reports/figures/cellular/stratified_analysis/`
- `reports/figures/cellular/baseline_comparison/`
- `reports/figures/cellular/evaluation_diagnostics/`
- `reports/figures/sidelink/`

## 当前实验状态

cellular v1/v2 pipeline 已实现，并通过基础校验：

- A3D/downlink/datarate 在必需字段过滤前有 65,802 行。
- PCell 完整字段过滤后有 51,450 行。
- 过滤后必需特征无缺失。
- `bandwidth_mhz` 来自 `PCell_Downlink_bandwidth_MHz`，不是 `Sub_channels`。
- `cci` 位于 `[0, 1]`。
- EPS/PDF/PNG 图片均已生成。
- v2 rule baseline、bootstrap CI、group-size 表均已生成。
- v3 future-stability、CCI 消融、CCI penalty、同带宽分层和候选语义审计均已生成。
- v4 trace-augmented same-device candidate pool 已生成：主扩充设置为 900 秒历史窗口、每组 10 个候选。
- v6 feature-subset future-stability 已生成：主 horizon 3 秒，含 1000 次 timestamp-group bootstrap CI。
- v7 candidate-pool baseline CI 已生成：含 current-anchor baseline、top-k、candidate-group bootstrap CI、paired delta CI 和 same-bandwidth feature contrast。
- v8 RSS future contribution 已生成：基于原始 v3/v6 downlink samples，含 RSS 与无 RSS 的 paired delta CI。
- v8 RSS bias diagnostics 已生成：基于 v4 `window_current` candidate pool，含带宽、设备、小区/频道和候选年龄分层的 RSS delta CI。
- v9 CCI future-stability audit 已生成：基于原始 v3/v6 downlink samples，含 1/3/5 秒 future horizon、CCI decay gap、CCI-aware scorer paired CI 和 top-channel holdout 诊断。
- v10 temporal CCI robustness 已生成：基于原始 v3/v6 downlink samples，含 10/30/60 秒历史窗口、3/5/10 秒 future horizon、temporal Ridge 强基线、CCI/time-block 分层和 top-channel holdout 诊断。

## 主要发现

- MLP-DQI 是当前 Spearman 最强的 learned baseline，Spearman 为 0.7717，95% CI 为 [0.7645, 0.7790]。
- Weighted-DQI 的 Top-1 gain 最高，点估计为 +26.14 Mbps，95% CI 为 [25.45, 26.79]，但 MAE 较差，说明它更像排序打分器而不是校准预测器。
- bandwidth-only 是很强的单变量规则 baseline，Top-1 gain 为 +24.91 Mbps，95% CI 为 [24.19, 25.70]。
- Ridge-DQI 是当前最适合做数值校准和消融解释的简单模型。
- 去掉 bandwidth 后性能明显变差，支持论文中的带宽项 $B$。
- 去掉 CCI 后性能没有变差，因此当前 absolute-speed Doppler proxy 必须保守表述。
- v3 将标签改成未来 3 秒吞吐后，MLP future full 的 Spearman 为 0.7472，remove CCI 后降到 0.7062；Top-1 future gain 从 +26.80 Mbps 降到 +21.12 Mbps。
- v3 中 Ridge remove CCI 反而略好于 Ridge full，说明 CCI 不是稳定的线性加性特征，更适合解释为非线性的未来稳定性信号。
- v3 中 bandwidth-only 仍很强，3 秒 Top-1 future gain 为 +26.37 Mbps，接近 MLP future 的 +26.80 Mbps。
- v4 数据扩充把 same-device K=10 候选组扩展到 35,515 个，其中训练集 22,010 个、测试集 13,505 个。
- v4 same-device 候选年龄中位数为 231 秒，P90 为 578 秒，最大为 900 秒。
- v6 中 3 秒 future top-1 gain 仍由 bandwidth-only 主导：+26.37 Mbps，95% CI [25.54, 27.26]；`ridge_snr_bw` 为 +23.81 Mbps。
- v7 `window_current` candidate pool 中，`ridge_snr_bw_cci` 相对 current-anchor 的 top-1 gain delta 为 +17.01 Mbps，95% CI [16.34, 17.69]；相对 bandwidth-only 为 +12.95 Mbps，95% CI [12.28, 13.61]。
- v7 `exact_future` track 中，MLP full 相对 bandwidth-only 的 top-1 gain delta 为 -0.03 Mbps，95% CI [-0.30, 0.23]，不能证明多特征模型显著超过 bandwidth-only。
- v7 same-bandwidth contrast 说明，在控制带宽后 SNR/RSS 仍有独立排序信号；CCI alone 较弱，更适合作为条件变量或稳定性修正项。
- v8 原始 future-stability 数据集上，`ridge_snr_rss_bw` 相对 `ridge_snr_bw` 的 MAE delta 为 -0.00019，但 Top-1 future gain delta 为 -3.51 Mbps，95% CI [-4.22, -2.81]。
- v8 v4 candidate pool 上，`ridge_bw_snr_rss` 相对 `ridge_bw_snr` 的 Top-1 gain delta 为 -7.58 Mbps，95% CI [-8.20, -6.98]；NDCG@5 同样下降。
- v8 分层结果显示，同带宽组内 RSS 仍是负贡献：Top-1 delta 为 -8.12 Mbps，95% CI [-9.06, -7.27]。
- v8 候选年龄分层显示，当 `ridge_bw_snr` 选中的候选年龄为 0 秒时，RSS delta 接近 0 且 CI 跨 0；候选年龄进入 300--600 秒和 600--900 秒后，RSS 负效应明显放大。
- v9 中 CCI 作为普通并列特征不稳定：`ridge_snr_bw_cci` 相对 `ridge_snr_bw` 的 3 秒 Top-1 future gain delta 为 -0.07 Mbps，95% CI [-0.17, 0.04]。
- v9 中 CCI 交互项有小幅 future-ranking 收益：`ridge_snr_bw_cci_interactions` 相对 `ridge_snr_bw` 的 3 秒 Top-1 future gain delta 为 +0.47 Mbps，95% CI [0.17, 0.80]；5 秒 delta 为 +0.56 Mbps，95% CI [0.18, 0.99]。
- v9 中同等 `SNR+BW` 瞬时 DQI bin 下，low CCI 相对 high CCI 的 3 秒 drop >20 Mbps 风险显著更高：low/mid/high instant-DQI bin 的 delta 分别为 +0.041、+0.091、+0.132。
- v9 中同等 `SNR+BW` 瞬时 DQI bin 下，low CCI 的 3 秒 stable <=10 Mbps rate 显著更低：low/mid/high instant-DQI bin 的 delta 分别为 -0.169、-0.242、-0.244。
- v10 中 3 秒测试集有充足历史覆盖：30 秒窗口 history share 为 0.979，median history count 为 30。
- v10 中 `ridge_temporal_all` 的 3 秒 Top-1 future gain 为 +28.95 Mbps，显著高于 `ridge_snr_bw_cci_interactions` 的 +24.28 Mbps；paired delta 为 +4.67 Mbps，95% CI [4.22, 5.14]。
- v10 中 `ridge_temporal_all` 相对 `ridge_snr_bw_cci_interactions` 的 5 秒 Top-1 delta 为 +4.65 Mbps，95% CI [4.12, 5.18]；10 秒 delta 为 +4.80 Mbps，95% CI [4.22, 5.41]。
- v10 CCI 分层显示 temporal model 在 low/mid/high CCI 组均有明显收益；3 秒 low-CCI 组 Top-1 gain 从 +19.49 Mbps 提升到 +22.73 Mbps。

## 当前主要风险

原计划的 `pc4` device holdout 对 ranking 无效，因为 pc4-only 测试集中每个 timestamp 只有 1 个候选。实验因此回退到 timestamp-safe chronological 70/30。

这可以支持时间分离的同数据集验证，但不能支持强 cross-device 或 cross-cell generalization 结论。

v3 candidate audit 进一步确认，同一 `timestamp + device` 的候选数最大为 1，因此当前 ranking 仍不是严格的“同一 VT 同时选择多个小区”评估。

v4 candidate pool 是 trace-augmented benchmark。它从同一设备 900 秒历史窗口中抽取真实观测过的 PCell 候选，因此不能写成同步多小区观测，但可以用于评估 DQI 在较大候选池中的排序能力。

v8 进一步说明，当前 `rss_dbm` 是基于 `PCell_RSRP_max` 的 RSRP proxy，不是完整 RSSI。论文中应写作 RSS/RSRP proxy，并避免把结论外推为所有 RSSI 设计都无效。

v9 top-channel leave-channel-out 诊断没有稳定复现 `ridge_snr_bw_cci_interactions` 的 Top-1 收益，说明当前 CCI 结论适合写成 future-stability mechanism，而不是强 cross-channel generalization。

v10 使用历史吞吐统计，因此不能再被写成纯 instantaneous DQI scorer。它应作为 temporal robustness model，与静态 `BW+SNR` DQI 主公式分开表述。

v10 top-channel leave-channel-out 平均收益为正，但 8 个 channel 中仍有 2 个为负；Transformer 后续必须在该诊断上超过 `ridge_temporal_all` 才有说服力。

## 下一轮最小实验

1. 将 v6/v7/v8/v9 结果整理为论文表格，分开呈现原始 future-stability、扩充多候选排序、RSS bias diagnostics 和 CCI future-stability mechanism。
2. 论文主表建议继续使用 `BW+SNR` 作为解释性 instantaneous DQI scorer；RSS/RSRP 不进入最终公式，CCI 写成 future-stability/coherence moderator。
3. 若继续做 Transformer，应把目标限定为 temporal robustness：输入历史序列，比较 high/low CCI、rolling time blocks 和 leave-channel-out；只有显著超过 `ridge_temporal_all`、`ridge_temporal_30s` 和 `hist_target_mean_30s_fallback` 时才进入主方法。

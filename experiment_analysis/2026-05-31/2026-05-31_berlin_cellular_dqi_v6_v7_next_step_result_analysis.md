# 2026-05-31 v6/v7 下一步实验结果分析

## 本轮回答的问题

本轮按下一步计划补了两个实验：

1. v6：判断单特征和特征组合对 future DQI 的独立预测能力。
2. v7：在 v5 candidate pool 上加入 current-anchor baseline、bootstrap CI、paired delta CI，并检查相同带宽下其他特征是否仍有影响。

## 关键结论

v6 的结论很保守：在 3 秒 future top-1 gain 上，`bandwidth_only` 仍是最强选择器，点估计为 +26.37 Mbps，95% CI 为 [25.54, 27.26]。`ridge_snr_bw` 的 Spearman/MAE 更好，但 top-1 gain 只有 +23.81 Mbps。因此 v6 不能证明多特征 future DQI 优于 bandwidth-only。

v7 的结论更有用：在 `window_current` K=10 candidate pool 中，`ridge_snr_bw_cci` 明显优于 current-anchor 和 bandwidth-only：

- 相对 current-anchor：top-1 gain delta +17.01 Mbps，95% CI [16.34, 17.69]。
- 相对 bandwidth-only：top-1 gain delta +12.95 Mbps，95% CI [12.28, 13.61]。
- 相对 SNR+BW rule：top-1 gain delta +0.39 Mbps，95% CI [0.31, 0.47]。

但 v7 的 `exact_future` track 仍然不能支持“多特征模型显著超过 bandwidth-only”。MLP full 相对 bandwidth-only 的 top-1 gain delta 为 -0.03 Mbps，95% CI [-0.30, 0.23]。

## 对前面问题的直接回答

### 1. v3/v6 为什么不能证明多特征 DQI 优于 bandwidth-only

因为在 future top-1 选择收益上，bandwidth-only 的点估计和 CI 仍然不低于多特征模型。多特征模型可以改善 Spearman 或 MAE，但论文如果主张“选择收益更高”，就必须看 top-1 gain、regret、ranking accuracy，而不是只看拟合指标。

### 2. Feature-subset 是否必要

必要。v6 证明了单特征/组合实验能区分两个问题：

- 预测校准：SNR+BW 比 bandwidth-only 更合理。
- top-1 选择收益：带宽仍然非常强。

这能避免把“拟合更好”误写成“候选选择收益更高”。

### 3. CCI 应作为特征还是变量

当前证据更支持把 CCI 作为条件变量或稳定性修正变量，而不是普通强特征。

原因：

- v6 中 CCI 作为普通特征或 penalty 没有稳定提升。
- v7 window_current 中 CCI 对 Ridge SNR+BW 有小幅稳定增益，但幅度远小于 SNR+BW 主体。
- same-bandwidth contrast 中 CCI alone 明显弱于 SNR/RSS。

### 4. 是否需要 Transformer / self-attention

不应直接跳到 Transformer 作为下一步主实验。当前最强基线不是 MLP，而是 `ridge_snr_bw_cci` 和 `snr_bandwidth_rule`。如果做 self-attention，必须定位为 listwise ranking model，并且只在 candidate pool 上验证相对排序，而不是在单样本 future-stability 上验证。

进入 Transformer 的 gate 应设为：

- 必须超过 `ridge_snr_bw_cci`。
- 必须超过 `snr_bandwidth_rule`。
- 必须报告 paired delta CI。
- 必须分 same-bandwidth / different-bandwidth。

### 5. 相同带宽下其他特征是否有影响

已有 v7 做了这个分析。相同带宽下，SNR/RSS 仍有明显排序信号：

- `window_current` same-bandwidth 下，SNR-only top-1 gain +61.54 Mbps，RSS-only +40.69 Mbps，CCI-only +16.65 Mbps。
- `exact_future` same-bandwidth 下，RSS-only top-1 gain +15.35 Mbps，SNR-only +12.94 Mbps，CCI-only +3.70 Mbps。

因此可以写：带宽是强特征，但不是唯一有效特征；当带宽被控制后，SNR/RSS 仍然能解释候选间质量差异。

## 下一步 Gate Decision

建议下一步不是继续扩大 v6，而是基于 v7 做 v8 listwise ranking：

1. 输入为一个 candidate group 的 K 个候选，而不是单候选独立打分。
2. 输出为候选相对排序分数。
3. baseline 必须包含 `current_anchor`、`bandwidth_only`、`snr_bandwidth_rule`、`ridge_snr_bw_cci`。
4. 主指标为 top-1 gain、mean regret、NDCG@5、paired delta CI。
5. 必须单独报告 same-bandwidth groups，因为这是证明非带宽特征必要性的关键场景。

如果 v8 不能显著超过 `ridge_snr_bw_cci`，论文应采用更简单、可解释的 SNR+BW(+CCI) ranking scorer，而不是引入 Transformer。

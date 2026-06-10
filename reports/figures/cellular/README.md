# Cellular Figure Organization

本目录按 cellular 实验版本和实验含义组织图片。目录名保留版本号，但同时写明该版本验证的问题。

每个实验目录下继续按“图的语义”建子文件夹。同一张图的 `eps`、`pdf`、`png` 多种格式放在同一个子文件夹中，便于论文插图引用和版本管理。

| 目录 | 对应实验 | 含义 |
| --- | --- | --- |
| `2026-05-30_v1_instant_throughput_pcell_dqi/` | `berlin_cellular_dqi_downlink_v1` | PCell 瞬时吞吐 DQI 拟合、消融和基础分层 |
| `2026-05-30_v2_rule_baselines_bootstrap_ci/` | `berlin_cellular_dqi_downlink_v2_baseline_ci` | 强 rule baseline、bootstrap CI、regret 和 group-size 审计 |
| `2026-05-31_v3_future_stability_cci/` | `berlin_cellular_dqi_downlink_v3_future_stability` | 未来 3 秒稳定性、CCI 消融、future Top-1 和分层 |
| `2026-05-31_v5_candidate_pool_k10_route_window_evidence/` | `berlin_cellular_dqi_candidate_pool_v5_evidence` | 基于 v4 candidate pool 的 K=10 route-window 排序证据 |
| `2026-05-31_v7_candidate_pool_baseline_ci/` | `berlin_cellular_dqi_candidate_pool_v7_baseline_ci` | current-anchor baseline、same-bandwidth feature contribution、v7 补充特征贡献 |

说明：v4 是 candidate pool 数据构造实验，主要产物在 `data/processed/`、`reports/tables/` 和 `Mermaid/`，当前没有独立的 cellular report figure 文件。

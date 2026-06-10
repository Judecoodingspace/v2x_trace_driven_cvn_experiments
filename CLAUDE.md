# CLAUDE.md — Experiment Directory Context

## Project Purpose

本目录服务于 IEEE 期刊论文 **"A High-Quality ESN-DDQN-Based Adaptive Access Algorithm for Cognitive Vehicular Networks"** 的修回实验验证。所有实验围绕"公开真实 V2X trace-driven 的 DQI 与 QoS 验证"展开。

## Paper Project (Source of Truth)

论文项目路径：
```
C:\Users\Administrator\Desktop\publishingpaper\Master_2ndpoint\Master_2ndpoint\D250101046-杨祖敏-A High-Quality Q-learning-Based Adaptive Access Strategy for Cognitive Vehicular Networks
```

每次修改实验代码前，**必须先阅读**以下论文桥接文件以获取最新模型定义：

| 必须读取的文件 | 用途 |
|---------------|------|
| `{paper_project}/paper_state/model_spec.md` | 论文公式→伪代码→Python 实现（信道增益、SNR、RSS、CCI/多普勒、DQI 输入特征） |
| `{paper_project}/paper_state/notation_ledger.md` | 所有数学符号的 LaTeX 定义与计算语义 |
| `{paper_project}/paper_state/berlin_v2x_field_mapping.md` | Berlin V2X 字段→论文符号的映射表 + 已知差异 |
| `{paper_project}/paper_state/figure_style_spec.md` | 论文 EPS 图格式规范 + matplotlib rcParams |

## Critical Constraints

1. CCI 必须从 GPS 速度/位置推导（`ρ = 1 − max|f_d|/f_d^ref`, `f_d = v_rel*f_c/c`），**不能**用 SNR 滚动标准差替代
2. RSS 特征优先使用 RSRP（非 RSSI），因为论文 RSS 不含噪声项
3. 所有图表最终输出 EPS + PDF 双格式
4. 使用 `src/paper_figure_style.py` 中的 `apply_paper_style()` 和 `PALETTE`
5. 每次特征构造变更必须记录在实验目录的 `docs/berlin_v2x_field_mapping.md` 中
6. 与论文定义的任何偏差必须在代码 docstring 中明确标注原因

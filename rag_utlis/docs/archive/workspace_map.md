# Workspace Map

这份地图把当前目录按用途分层，避免每次从一堆历史文件里重新找入口。

## Core Documents

| Path | 用途 |
| --- | --- |
| `README.md` | 工作区入口 |
| `requirement.md` | 比赛规则、数据、指标 |
| `lhk_progress.md` | 已尝试方法和实验记录 |
| `candidate_ranking_design.md` | 新的 template-aware candidate ranking 方案 |
| `docs/commands.md` | 常用训练/推理/融合命令 |

## Data And Models

| Path | 用途 |
| --- | --- |
| `models/Qwen/Qwen3-VL-4B-Instruct/` | source-limited 允许使用的 base model |
| `models/{animal,industry,surgery,xsports}/` | 已 merge 的 domain 模型 |
| `data/support/train*.json` | support set 的训练 JSON |
| `EgoCross_test/test.json` | hidden test metadata |
| `EgoCross_test/egocross_testbed/` | test frames |

## Main Code

| Path | 用途 |
| --- | --- |
| `egocross_candidate_ranking.py` | 题型分类、verbalizer、帧策略公共模块 |
| `scripts/train_candidate_ranking_lora.py` | candidate ranking LoRA 训练 |
| `inference/inference_candidate_ranking.py` | candidate ranking 推理 |
| `scripts/train_yesno_listwise_lora.py` | 旧 Yes/No listwise LoRA 训练 |
| `inference/inference_yesno_ranking.py` | 旧 Yes/No ranking 推理 |
| `inference/inference_tta_logprob*.py` | TTA + A/B/C/D logprob 推理 |
| `scripts/ensemble_predictions.py` | 多预测 JSON 投票融合 |

## Prediction Artifacts

| Path | 用途 |
| --- | --- |
| `sweep_predictions/` | domain-specific sweep 预测 |
| `sweep_all_predictions/` | all-domain non-CoT sweep 预测 |
| `sweep_all_cot_predictions/` | all-domain CoT sweep 预测 |
| `predictions_yesno_*.json` | Yes/No ranking 预测和 support eval |
| `hard_sample_*.json` | hard-sample 筛选结果和报告 |
| `verified_eval_10_per_domain.json` | support/verified eval 结果 |
| `high_confidence_eval_10_per_domain.json` | high-confidence eval 结果 |

## Heavy Or External Folders

| Path | 用途 |
| --- | --- |
| `EgoCross_SFT_qwen3vl4b/` | 官方 baseline 代码和旧训练输出 |
| `LlamaFactory-main/` | LLaMA-Factory 本地副本 |
| `.venv/` | 当前本地 venv，但现在未安装 torch |
| `.git/` | git 历史，很大，不要手动动 |

## Top-level Files That Look Odd But Should Stay For Now

| Path | 说明 |
| --- | --- |
| `final_perdictions.json` | 名字有 typo，但脚本会读取它补 `question_id` |
| `.codex` | Codex 相关状态文件 |

## Cleanup Policy

默认不物理移动这些路径，因为旧脚本里有硬编码或相对路径。整理方式以新增索引文档和统一入口为主。

可以安全清理的候选：

- `__pycache__/`
- `scripts/__pycache__/`
- `inference/__pycache__/`
- 明确不再需要的 `*.details.json`
- 明确失败且不再复现的 `output/*`

需要确认后再动的候选：

- `models/`
- `EgoCross_test/`
- `data/support/`
- `sweep*_predictions/`
- `EgoCross_SFT_qwen3vl4b/output/`

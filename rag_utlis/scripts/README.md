# Scripts

训练、分析、后处理工具集中在这里。

## Main Training

- `train_candidate_ranking_lora.py` / `.sh`：当前推荐主线，候选答案 avg-logprob ranking。
- `generate_question_types.py` / `.sh`：support-only 固定 schema 题型打标。
- `generate_visual_notes.py` / `.sh`：VN-TCR-LoRA 的离线视觉笔记生成。
- `train_yesno_listwise_lora.py` / `.sh`：旧 Yes/No option-conditioned ranking。
- `train_yesno_from_yaml.py`：从 LLaMA-Factory yaml 启动 Yes/No trainer。
- `train_yesno_experts_from_yaml.sh`：批量训练四个 Yes/No domain experts。

## Ensemble And Submission Utilities

- `ensemble_predictions.py`：融合多个 prediction JSON。
- `replace_predictions_by_id.py`：用 hard-sample 结果替换 base prediction。
- `fill_question_id_by_id.py`：按 id 补 `question_id`。
- `convert_predictions.py`：格式转换。

## Analysis

- `find_hard_samples.py`：从 details 中筛分歧大或低 margin 样本。
- `cv_yesno_hparams.py`：Yes/No ranking 超参交叉验证。
- `average_safetensors_models.py`：safetensors 权重平均实验。
- `cleanup_workspace.sh`：默认 dry-run 的缓存/临时文件清理脚本。

## Sweep Wrappers

- `sweep_yesno_animal_near_best.sh`
- `sweep_animal_model_average.sh`

这些是历史实验 wrapper，保留用于复现。

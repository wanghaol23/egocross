# Template-aware Candidate Ranking LoRA

这条新主线把 EgoCross 四选一任务改成候选答案排序，而不是直接生成 A/B/C/D。

当前增强版是 VN-TCR-LoRA：

```text
Visual Notes
+ Template-aware Candidate Ranking
+ LoRA
```

先离线让 Qwen3-VL 从 `frames + question` 生成中性的视觉笔记；训练和推理时把笔记作为 noisy auxiliary observations 放进 candidate-ranking prompt。笔记不包含 options、answer 或答案解释。

## 设计

核心流程：

1. 从题目文本用 regex 自动得到 `question_type`，例如 `animal_identity`、`counting`、`not_visible`、`hand_tool_interaction`。
2. 按题型把每个短选项 verbalize 成完整候选答案，例如 `The battery was NOT visible in the video segment.`。
3. 用 Qwen3-VL-4B + LoRA 分别计算四个候选答案的 `avg logP(candidate | video, question, question_type)`。
4. 训练时优化 `CE([score_A, score_B, score_C, score_D], gold)` 加 `0.5 * pairwise SimPO loss`。
5. 推理时取四个平均 logprob 最高的选项作为答案。

公共逻辑在 `egocross_candidate_ranking.py`，训练和推理共用同一套题型分类、verbalizer、帧策略。

## Visual Notes

## Question Type Cache

训练时可以只对 support 生成固定 schema 的 `question_type` cache：

```bash
CUDA_VISIBLE_DEVICES=0 QT_MODE=hybrid \
bash scripts/generate_question_types.sh \
  data/support/train.json \
  cache/question_types_support.json
```

原则：

- 只用于 support/train metadata。
- classifier 只看 question，不看 images/options/answer。
- 输出必须是固定枚举 JSON。
- test 推理默认继续用 regex；不要把 test question type cache 用进训练。

生成 notes：

```bash
CUDA_VISIBLE_DEVICES=0 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train.json \
  cache/visual_notes_train_all.json
```

生成 test notes：

```bash
CUDA_VISIBLE_DEVICES=0 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  EgoCross_test/test.json \
  cache/visual_notes_test_all.json
```

调试时先跑少量：

```bash
MAX_SAMPLES=5 CUDA_VISIBLE_DEVICES=0 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train.json \
  cache/visual_notes_train_smoke.json
```

notes prompt 只给 question，不给 A/B/C/D，也不给 label。缓存格式是按样本 id 存的 JSON dict。

## 帧策略

按题型自动选帧：

- `animal_identity`、`counting`、`not_visible`：全局均匀帧，默认 10。
- `interaction_object`、`hand_tool_interaction`、`spatial_region`：更细的交互/空间帧，默认 16。
- `temporal_first_interaction`、`timestamp_localization`：保留时间顺序均匀覆盖，默认 24。
- `next_interaction_prediction`：前 25% 少量上下文 + 后 50% 密集帧，默认总 24。

## 训练 shared LoRA

先确认已激活项目环境。当前代码需要 `torch/transformers/peft`，对应仓库里的 `environment.yml`：

```bash
conda env create -f environment.yml
conda activate Egocross
python -c "import torch, transformers, peft; print(torch.__version__)"
```

先跑 1 条 smoke 不太有意义，因为训练要加载模型；建议直接小 epoch 跑 support：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross
CUDA_VISIBLE_DEVICES=0 CANDRANK_EPOCHS=2 CANDRANK_LR=5e-6 \
QUESTION_TYPE_CACHE=cache/question_types_support.json \
VN_NOTES_CACHE=cache/visual_notes_train_all.json VN_NOTES_DROPOUT=0.3 \
bash scripts/train_candidate_ranking_lora.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train.json \
  output/candidate_ranking/shared
```

## 从 shared 初始化四个 domain LoRA

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross
for domain in animal industry surgery xsports; do
  CUDA_VISIBLE_DEVICES=0 CANDRANK_INIT_ADAPTER=output/candidate_ranking/shared \
  CANDRANK_EPOCHS=1 CANDRANK_LR=1e-6 \
  bash scripts/train_candidate_ranking_lora.sh \
    models/Qwen/Qwen3-VL-4B-Instruct \
    data/support/train_${domain}.json \
    output/candidate_ranking/experts/${domain}
done
```

## 推理

shared 单模型：

```bash
CUDA_VISIBLE_DEVICES=0 CANDRANK_SAVE_DETAILS=1 MAX_SAMPLES=5 \
VN_NOTES_CACHE=cache/visual_notes_test_all.json VN_NOTES_WEIGHT=0.7 \
bash inference/inference_candidate_ranking.sh \
  output/candidate_ranking/shared \
  EgoCross_test/test.json \
  predictions_candidate_ranking_smoke.json
```

四个 domain expert 自动路由：

```bash
CUDA_VISIBLE_DEVICES=0 CANDRANK_SAVE_DETAILS=1 \
VN_NOTES_CACHE=cache/visual_notes_test_all.json VN_NOTES_WEIGHT=0.7 \
bash inference/inference_candidate_ranking.sh \
  output/candidate_ranking/experts \
  EgoCross_test/test.json \
  predictions_candidate_ranking_experts.json
```

`CANDRANK_SAVE_DETAILS=1` 会额外保存 `.details.json`，里面有题型、verbalized candidates、每个选项平均 logprob 和最终预测。

## 常用参数

- `CANDRANK_GLOBAL_FRAMES`：全局题帧数，默认 10。
- `CANDRANK_DETAIL_FRAMES`：交互/空间题帧数，默认 16。
- `CANDRANK_TEMPORAL_FRAMES`：时间定位题帧数，默认 24。
- `CANDRANK_PREDICTION_FRAMES`：预测题帧数，默认 24。
- `CANDRANK_LORA_RANK`：默认 8。
- `CANDRANK_LORA_TARGETS`：默认 `q_proj,k_proj,v_proj,o_proj`。
- `CANDRANK_PAIRWISE_WEIGHT`：默认 0.5。
- `CANDRANK_INIT_ADAPTER`：stage2 继续训练时指向 shared adapter。
- `QUESTION_TYPE_CACHE`：support question type cache 路径；训练用，默认不设置时用 regex。
- `VN_NOTES_CACHE`：visual notes cache 路径；不设置时退化为普通 TCR。
- `VN_NOTES_DROPOUT`：训练时丢弃 notes 的概率，默认 0.3。
- `VN_NOTES_WEIGHT`：推理时 with-notes score 权重，默认 0.7；最终分数是 `0.7 * with_notes + 0.3 * without_notes`。

# Commands

所有命令默认从工作区根目录运行：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross
```

## Environment

```bash
bash scripts/setup_environment.sh
conda activate Egocross
python -c "import torch, transformers, peft; print(torch.__version__)"
```

如果 LLaMA-Factory 加载官方 domain 模型时报 `rope_scaling` 为 `None`，先修一次官方模型 config：

```bash
python scripts/fix_qwen3vl_rope_scaling.py \
  models/industry models/animal models/surgery models/xsports
```

如果需要换 PyTorch CUDA wheel：

```bash
TORCH_INDEX=cu121 ENV_NAME=Egocross-cu121 bash scripts/setup_environment.sh
```

## Candidate Ranking

生成 support question type cache。这个只对 support 做，用于训练；test 推理默认继续 regex，不把 test 打标结果用于训练：

```bash
CUDA_VISIBLE_DEVICES=4 QT_MODE=hybrid \
bash scripts/generate_question_types.sh \
  data/support/train.json \
  cache/question_types_support.json
```

生成 support visual notes：

```bash
CUDA_VISIBLE_DEVICES=4 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train.json \
  cache/visual_notes_train_all.json
```

生成 test visual notes：

```bash
CUDA_VISIBLE_DEVICES=0 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  EgoCross_test/test.json \
  cache/visual_notes_test_all.json
```

生成 support industry scene/task memory。这个只用 support，可以参与训练：

```bash
CUDA_VISIBLE_DEVICES=4 INDMEM_MAX_FRAMES=16 \
bash scripts/build_industry_memory.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train_industry.json \
  cache/industry_memory_support
```

生成 test industry scene/task memory。这个只用于推理，不用于训练：

```bash
CUDA_VISIBLE_DEVICES=4 INDMEM_MAX_FRAMES=16 \
bash scripts/build_industry_memory.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  EgoCross_test/test.json \
  cache/industry_memory_test
```

## Type-Aware Letter-Logit SFT

这条线保持官方答案形式：训练输出仍然只是 `A/B/C/D`，增强只加在输入 prompt 里。

生成 enhanced industry SFT 数据。默认生成 `raw,type,enhanced` 三种 prompt，每种做 option shuffle：

```bash
QUESTION_TYPE_CACHE=cache/question_types_support.json \
VN_NOTES_CACHE=cache/visual_notes_train_all.json \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_support/industry_memory.json \
LETTER_SFT_VARIANTS=raw,type,enhanced \
LETTER_SFT_SHUFFLE_COPIES=4 \
bash scripts/prepare_letter_sft_data.sh \
  data/support/train_industry.json \
  data/support/train_industry_letter_enhanced.json
```

LoRA 训练，基于官方 `models/industry`，但仍然训练单字母输出：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
CUDA_VISIBLE_DEVICES=4 llamafactory-cli train configs/lora_industry_letter_enhanced.yaml
```

如果有多卡可以试 Full SFT：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
FORCE_TORCHRUN=1 NNODES=1 NPROC_PER_NODE=4 \
llamafactory-cli train configs/full_sft_industry_letter_enhanced.yaml
```

Letter-logit 推理。它不会自由生成，而是比较下一 token 的 `A/B/C/D` logits，并融合 raw/type/enhanced prompt：

```bash
CUDA_VISIBLE_DEVICES=4 \
LETTER_SAVE_DETAILS=1 \
DATASET_FILTER=ENIGMA \
QUESTION_TYPE_CACHE=cache/question_types_support.json \
VN_NOTES_CACHE=cache/visual_notes_test_all.json \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_test/industry_memory.json \
LETTER_PROMPT_WEIGHTS=raw:0.5,type:0.2,enhanced:0.3 \
bash inference/inference_letter_logits.sh \
  output/letter_sft/lora_industry_enhanced \
  EgoCross_test/test.json \
  predictions_letter_logits_industry.json
```

训练 shared LoRA：

```bash
CUDA_VISIBLE_DEVICES=0 CANDRANK_EPOCHS=2 CANDRANK_LR=5e-6 \
QUESTION_TYPE_CACHE=cache/question_types_support.json \
VN_NOTES_CACHE=cache/visual_notes_train_all.json VN_NOTES_DROPOUT=0.3 \
bash scripts/train_candidate_ranking_lora.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train.json \
  output/candidate_ranking/shared
```

从 shared 初始化四个 domain expert：

```bash
for domain in animal industry surgery xsports; do
  CUDA_VISIBLE_DEVICES=0 CANDRANK_INIT_ADAPTER=output/candidate_ranking/shared \
  CANDRANK_EPOCHS=1 CANDRANK_LR=1e-6 \
  INDUSTRY_MEMORY_CACHE=cache/industry_memory_support/industry_memory.json \
  bash scripts/train_candidate_ranking_lora.sh \
    models/Qwen/Qwen3-VL-4B-Instruct \
    data/support/train_${domain}.json \
    output/candidate_ranking/experts/${domain}
done
```

推理 smoke test：

```bash
CUDA_VISIBLE_DEVICES=0 MAX_SAMPLES=5 CANDRANK_SAVE_DETAILS=1 \
VN_NOTES_CACHE=cache/visual_notes_test_all.json VN_NOTES_WEIGHT=0.7 \
bash inference/inference_candidate_ranking.sh \
  output/candidate_ranking/shared \
  EgoCross_test/test.json \
  predictions_candidate_ranking_smoke.json
```

全量 domain expert 推理：

```bash
CUDA_VISIBLE_DEVICES=0 CANDRANK_SAVE_DETAILS=1 \
VN_NOTES_CACHE=cache/visual_notes_test_all.json VN_NOTES_WEIGHT=0.7 \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_test/industry_memory.json \
INDUSTRY_COUNT_PRIOR_WEIGHT=0.03 \
bash inference/inference_candidate_ranking.sh \
  output/candidate_ranking/experts \
  EgoCross_test/test.json \
  predictions_candidate_ranking_experts.json
```

只用 base Qwen3-VL 训练 industry ranking LoRA。base 模型更适合 `verbalized` candidate，因为它还没有被官方 SFT 固化成只输出 A/B/C/D：

```bash
CUDA_VISIBLE_DEVICES=4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
QUESTION_TYPE_CACHE=cache/question_types_support.json \
VN_NOTES_CACHE=cache/visual_notes_train_all.json \
VN_NOTES_DROPOUT=0.3 \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_support/industry_memory.json \
CANDRANK_RESPONSE_MODE=verbalized \
CANDRANK_EPOCHS=2 \
CANDRANK_LR=5e-6 \
CANDRANK_LORA_RANK=8 \
CANDRANK_PAIRWISE_WEIGHT=0.5 \
CANDRANK_PAIRWISE_BETA=1.0 \
CANDRANK_PAIRWISE_MARGIN=0.2 \
bash scripts/train_candidate_ranking_lora.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train_industry.json \
  output/candidate_ranking/base_industry_vn_indmem
```

如果要先做最干净的 sanity check，就暂时不加 visual notes 和 industry memory：

```bash
CUDA_VISIBLE_DEVICES=4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
QUESTION_TYPE_CACHE=cache/question_types_support.json \
CANDRANK_RESPONSE_MODE=verbalized \
CANDRANK_EPOCHS=2 \
CANDRANK_LR=5e-6 \
CANDRANK_LORA_RANK=8 \
bash scripts/train_candidate_ranking_lora.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train_industry.json \
  output/candidate_ranking/base_industry_tcr_sanity
```

base industry 对应推理：

```bash
CUDA_VISIBLE_DEVICES=4 \
CANDRANK_SAVE_DETAILS=1 \
VN_NOTES_CACHE=cache/visual_notes_test_all.json \
VN_NOTES_WEIGHT=0.5 \
CANDRANK_RESPONSE_MODE=verbalized \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_test/industry_memory.json \
INDUSTRY_COUNT_PRIOR_WEIGHT=0.03 \
bash inference/inference_candidate_ranking.sh \
  output/candidate_ranking/base_industry_vn_indmem \
  EgoCross_test/test.json \
  predictions_base_industry_vn_indmem.json
```

## Existing TTA / YesNo Lines

Domain-routed TTA logprob：

```bash
CUDA_VISIBLE_DEVICES=0 OPTION_TTA=1 LOGPROB_SAVE_DETAILS=1 \
bash inference/inference_tta_logprob_domain.sh \
  output/sweep/epoch_10 \
  EgoCross_test/test.json \
  predictions_tta_logprob_domain_epoch10.json
```

Yes/No ranking：

```bash
CUDA_VISIBLE_DEVICES=0 YESNO_SAVE_DETAILS=1 \
bash inference/inference_yesno_ranking.sh \
  output/yesno_listwise_experts \
  EgoCross_test/test.json \
  predictions_yesno_listwise_experts.json
```

## Ensemble

默认融合历史 sweep 和当前目录下的 prediction 文件：

```bash
python scripts/ensemble_predictions.py \
  -o predictions_ensemble_default.json \
  --save-details
```

指定输入融合：

```bash
python scripts/ensemble_predictions.py \
  sweep_predictions/predictions_epoch_10.json \
  sweep_all_cot_predictions/predictions_cot_epoch_10.json \
  predictions_candidate_ranking_experts.json \
  -o predictions_ensemble_candidate.json \
  --save-details
```

## Hard Samples

筛 hard samples：

```bash
python scripts/find_hard_samples.py \
  predictions_tta_logprob_domain_epoch10.json.details.json \
  -o hard_sample_ids_domain_epoch10.json \
  --report hard_sample_report_domain_epoch10.json \
  --require-disagreement
```

替换 hard-sample 重跑结果：

```bash
python scripts/replace_predictions_by_id.py \
  --base predictions_tta_logprob_domain_epoch10.json \
  --override predictions_tta_logprob_domain_epoch10_hard_strong.json \
  -o predictions_tta_logprob_domain_epoch10_twostage.json
```

## Cleanup

先 dry-run 看看会清什么：

```bash
bash scripts/cleanup_workspace.sh
```

确认后再执行：

```bash
bash scripts/cleanup_workspace.sh --apply
```

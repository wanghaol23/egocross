# Usage

所有命令默认从工作区根目录运行：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross
conda activate Egocross
```

## 最小主流程

如果只想按当前论文相关方法重跑 industry，顺序是：

```text
1. 生成 support question type
2. 生成 support visual notes
3. 生成 support industry memory
4. 生成 train_industry_letter_enhanced.json
5. 用 LLaMA-Factory 训练 lora_industry_letter_enhanced.yaml
6. 生成 test visual notes / test industry memory
7. 用 inference_letter_logits.sh 输出预测
```

其中训练目标始终是单字母 `A/B/C/D`，不是解释文本。

## 0. 环境检查

```bash
python -c "import torch, transformers, peft; print(torch.__version__)"
```

如果 LLaMA-Factory 加载官方 domain 模型时报 `rope_scaling=None`：

```bash
python scripts/fix_qwen3vl_rope_scaling.py \
  models/industry models/animal models/surgery models/xsports
```

## 1. 生成 Question Type Cache

只对 support 做，用于训练数据增强：

```bash
CUDA_VISIBLE_DEVICES=4 QT_MODE=hybrid \
bash scripts/generate_question_types.sh \
  data/support/train.json \
  cache/question_types_support.json
```

test 推理时如果 cache 匹配不上，会自动 fallback 到 regex。

## 2. 生成 Visual Notes

### Support visual notes

```bash
CUDA_VISIBLE_DEVICES=4 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train.json \
  cache/visual_notes_train_all.json
```

### Test visual notes

```bash
CUDA_VISIBLE_DEVICES=4 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  EgoCross_test/test.json \
  cache/visual_notes_test_all.json
```

## 3. 生成 Industry Memory

### Support industry memory

用于训练增强数据：

```bash
CUDA_VISIBLE_DEVICES=4 INDMEM_MAX_FRAMES=16 \
bash scripts/build_industry_memory.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train_industry.json \
  cache/industry_memory_support
```

### Test industry memory

只用于推理，不用于训练：

```bash
CUDA_VISIBLE_DEVICES=4 INDMEM_MAX_FRAMES=16 \
bash scripts/build_industry_memory.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  EgoCross_test/test.json \
  cache/industry_memory_test
```

## 4. 生成增强 SFT 数据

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

输出：

```text
data/support/train_industry_letter_enhanced.json
data/support/train_industry_letter_enhanced.json.manifest.json
```

## 5. LoRA 训练

进入 LLaMA-Factory 配置目录：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
```

单次训练：

```bash
CUDA_VISIBLE_DEVICES=4 \
llamafactory-cli train configs/lora_industry_letter_enhanced.yaml
```

输出：

```text
/testessfs10/users/angyuan.ma/lhk/workspace_egocross/output/letter_sft/lora_industry_enhanced
```

## 6. 多 Epoch 并行 Sweep

默认：

```text
epoch 7  -> GPU 1
epoch 10 -> GPU 2
epoch 12 -> GPU 3
epoch 15 -> GPU 4
```

运行：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
bash sweep_letter_industry.sh
```

指定 epoch/GPU：

```bash
EPOCHS="7 10" GPUS="1 2" bash sweep_letter_industry.sh
```

输出：

```text
output/letter_sft/sweep_industry_enhanced/epoch_7/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_10/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_12/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_15/lora_industry_enhanced
```

## 7. Letter-Logit 推理

回到工作区根目录：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross
```

### 推理单个 LoRA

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

### 推理 sweep checkpoint

可以传到 `epoch_7` 这一层，脚本会自动进入 `lora_industry_enhanced`：

```bash
CUDA_VISIBLE_DEVICES=4 \
LETTER_SAVE_DETAILS=1 \
DATASET_FILTER=ENIGMA \
VN_NOTES_CACHE=cache/visual_notes_test_all.json \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_test/industry_memory.json \
LETTER_PROMPT_WEIGHTS=raw:0.5,type:0.2,enhanced:0.3 \
bash inference/inference_letter_logits.sh \
  output/letter_sft/sweep_industry_enhanced/epoch_7 \
  EgoCross_test/test.json \
  predictions_letter_logits_industry_epoch7.json
```

其他 epoch：

```bash
for ep in 7 10 12 15; do
  CUDA_VISIBLE_DEVICES=4 \
  LETTER_SAVE_DETAILS=1 \
  DATASET_FILTER=ENIGMA \
  VN_NOTES_CACHE=cache/visual_notes_test_all.json \
  INDUSTRY_MEMORY_CACHE=cache/industry_memory_test/industry_memory.json \
  LETTER_PROMPT_WEIGHTS=raw:0.5,type:0.2,enhanced:0.3 \
  bash inference/inference_letter_logits.sh \
    output/letter_sft/sweep_industry_enhanced/epoch_${ep} \
    EgoCross_test/test.json \
    predictions_letter_logits_industry_epoch${ep}.json
done
```

## 8. Prompt Weights

默认：

```bash
LETTER_PROMPT_WEIGHTS=raw:0.5,type:0.2,enhanced:0.3
```

如果 visual notes / memory 噪声大，试：

```bash
LETTER_PROMPT_WEIGHTS=raw:0.8,type:0.2
```

只用原始 prompt：

```bash
LETTER_PROMPT_WEIGHTS=raw:1.0
```

## 9. Full SFT

如果有多卡和足够显存：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
FORCE_TORCHRUN=1 NNODES=1 NPROC_PER_NODE=4 \
llamafactory-cli train configs/full_sft_industry_letter_enhanced.yaml
```

## 10. LoRA Merge

当前 `inference_letter_logits.py` 可以直接加载 LoRA adapter，所以不强制 merge。

如果需要给 vLLM 或只接受完整模型的脚本用，可以 export：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b

llamafactory-cli export \
  --model_name_or_path /testessfs10/users/angyuan.ma/lhk/workspace_egocross/models/industry \
  --adapter_name_or_path /testessfs10/users/angyuan.ma/lhk/workspace_egocross/output/letter_sft/lora_industry_enhanced \
  --template qwen3_vl \
  --finetuning_type lora \
  --export_dir /testessfs10/users/angyuan.ma/lhk/workspace_egocross/output/letter_sft/merged_industry_enhanced \
  --export_size 5 \
  --export_device cuda \
  --export_legacy_format false
```

## 11. 常见问题

### Qwen3-VL `rope_scaling` 报错

```bash
python scripts/fix_qwen3vl_rope_scaling.py \
  models/industry models/animal models/surgery models/xsports
```

### 找不到 visual notes 或 industry memory

脚本会 warning 并继续，但 enhanced prompt 会缺少对应证据。最好先确认：

```bash
ls cache/visual_notes_test_all.json
ls cache/industry_memory_test/industry_memory.json
```

### 传入 epoch 目录推理报错

现在 `inference_letter_logits.py` 支持自动下钻。如果仍出错，直接传 adapter 目录：

```text
output/letter_sft/sweep_industry_enhanced/epoch_7/lora_industry_enhanced
```

# Letter-Output Data Augmentation Code Map

这份文档只整理当前论文里与你的方法直接相关的关键代码。当前方法不是早期的 candidate sentence ranking，而是：

```text
ShareGPT single-letter SFT data augmentation
+ question type / visual notes / industry memory
+ option shuffle
+ A/B/C/D next-token logit inference
```

## 核心入口

### 1. 生成增强训练数据

入口：

```text
scripts/prepare_letter_sft_data.sh
scripts/prepare_letter_sft_data.py
```

作用：

- 读取原始 `data/support/train_industry.json`
- 保持 ShareGPT 格式
- 保持 assistant 输出为单字母 `A/B/C/D`
- 生成 `raw,type,enhanced` 三类 prompt
- 加入 question type、visual notes、industry memory
- 做 option shuffle，并同步重映射 gold answer
- 输出：

```text
data/support/train_industry_letter_enhanced.json
data/support/train_industry_letter_enhanced.json.manifest.json
```

推荐命令：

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

关键函数：

```text
prepare_letter_sft_data.py
- shuffled_options()
- maybe_absolute_images()
- main()
```

其中 `shuffled_options()` 是数据增强最关键的逻辑：

- `shuffle_copy=0` 保留原始选项顺序
- 其他 copy 随机打乱 A/B/C/D
- `new_label_to_old_label` 记录映射
- `answer` 跟随正确选项文本移动

## Prompt 与辅助证据

### 2. Prompt 构造与 cache 读取

核心共享文件：

```text
egocross_candidate_ranking.py
```

虽然文件名里还有 `candidate_ranking`，但这里也放了当前 letter-output 方法复用的工具函数。

与你方法直接相关的函数：

```text
build_letter_prompt()
formatted_options()
classify_question()
load_question_type_cache()
get_question_type_for_sample()
load_visual_notes_cache()
get_visual_notes_for_sample()
load_industry_memory_cache()
get_industry_memory_for_sample()
visual_notes_to_text()
industry_memory_to_text()
select_frames_by_question_type()
```

最关键的是：

```text
build_letter_prompt()
```

它构造三种 prompt variant：

- `raw`: question + options
- `type`: question type + question + options
- `enhanced`: question type + visual notes + industry memory + question + options

所有 variant 的结尾都保持：

```text
Answer with only one letter: A, B, C, or D.
```

这保证训练目标不变，仍然是官方单字母格式。

## Visual Notes / Industry Memory

### 3. Visual notes

入口：

```text
scripts/generate_visual_notes.py
scripts/generate_visual_notes.sh
```

输出：

```text
cache/visual_notes_train_all.json
cache/visual_notes_test_all.json
```

特点：

- 只输入 frames + question
- 不输入 options
- 不输入 answer
- 不生成 CoT
- 只生成视觉观察：
  - visible objects
  - main actions
  - spatial relations
  - temporal events
  - counting cues
  - uncertainty

### 4. Industry memory

入口：

```text
scripts/build_industry_memory.py
scripts/build_industry_memory.sh
```

输出：

```text
cache/industry_memory_support/industry_memory.json
cache/industry_memory_test/industry_memory.json
```

包含：

- object ontology
- scene atlas
- counting policy
- object regions
- counting inventory
- hand-object contacts
- temporal contact events
- late-frame state

训练只使用 support memory；推理可生成 test memory，但不使用 test labels。

## 训练配置

### 5. LoRA 训练

配置：

```text
EgoCross_SFT_qwen3vl4b/configs/lora_industry_letter_enhanced.yaml
```

作用：

- 使用 LLaMA-Factory 训练 LoRA
- 初始化模型是官方 industry SFT 模型：

```yaml
model_name_or_path: /testessfs10/users/angyuan.ma/lhk/workspace_egocross/models/industry
```

- 数据集是增强后的：

```yaml
dataset: egocross_industry_letter_enhanced
```

运行：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
CUDA_VISIBLE_DEVICES=4 llamafactory-cli train configs/lora_industry_letter_enhanced.yaml
```

### 6. Full SFT 训练

配置：

```text
EgoCross_SFT_qwen3vl4b/configs/full_sft_industry_letter_enhanced.yaml
```

用于多卡 full fine-tuning。显存要求更高。

### 7. 多 epoch sweep

入口：

```text
EgoCross_SFT_qwen3vl4b/sweep_letter_industry.sh
```

作用：

- 基于 `lora_industry_letter_enhanced.yaml`
- 分别训练 epoch 7/10/12/15
- 默认用 GPU 1/2/3/4 并行
- 每个 epoch 输出单独 adapter

输出：

```text
output/letter_sft/sweep_industry_enhanced/epoch_7/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_10/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_12/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_15/lora_industry_enhanced
```

运行：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
bash sweep_letter_industry.sh
```

## 推理

### 8. Letter-logit constrained inference

入口：

```text
inference/inference_letter_logits.sh
inference/inference_letter_logits.py
```

作用：

- 加载完整模型或 LoRA adapter
- 自动识别 `epoch_N/lora_industry_enhanced`
- 支持 `DATASET_FILTER=ENIGMA`
- 读取 question type / visual notes / industry memory
- 构造 raw/type/enhanced prompt
- 不调用自由生成
- 直接比较 A/B/C/D next-token log-prob

推荐命令：

```bash
CUDA_VISIBLE_DEVICES=4 \
LETTER_SAVE_DETAILS=1 \
DATASET_FILTER=ENIGMA \
QUESTION_TYPE_CACHE=cache/question_types_support.json \
VN_NOTES_CACHE=cache/visual_notes_test_all.json \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_test/industry_memory.json \
LETTER_PROMPT_WEIGHTS=raw:0.5,type:0.2,enhanced:0.3 \
bash inference/inference_letter_logits.sh \
  output/letter_sft/sweep_industry_enhanced/epoch_7 \
  EgoCross_test/test.json \
  predictions_letter_logits_industry_epoch7.json
```

关键函数：

```text
inference_letter_logits.py
- resolve_model_dir()
- parse_weights()
- letter_token_ids()
- score_letters_for_prompt()
- fuse_prompt_scores()
- score_sample()
```

其中最核心的是：

```text
score_letters_for_prompt()
```

它执行：

```text
prompt -> model forward -> last-token logits -> log_softmax -> score A/B/C/D
```

并且 `letter_token_ids()` 会同时考虑：

```text
"A", " A", "A.", " A."
```

避免 tokenizer 空格和标点差异导致字母分数不稳定。

## 与旧 Candidate Ranking 的关系

早期代码还保留了 candidate ranking 相关文件：

```text
scripts/train_candidate_ranking_lora.py
inference/inference_candidate_ranking.py
candidate_ranking_design.md
```

这些不是当前论文中重点描述的方法。

当前论文重点应对应：

```text
prepare_letter_sft_data.py
build_letter_prompt()
inference_letter_logits.py
lora_industry_letter_enhanced.yaml
sweep_letter_industry.sh
```

## 最小复现链路

```bash
# 1. 生成 support visual notes
CUDA_VISIBLE_DEVICES=4 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train.json \
  cache/visual_notes_train_all.json

# 2. 生成 support industry memory
CUDA_VISIBLE_DEVICES=4 INDMEM_MAX_FRAMES=16 \
bash scripts/build_industry_memory.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train_industry.json \
  cache/industry_memory_support

# 3. 生成增强 SFT 数据
QUESTION_TYPE_CACHE=cache/question_types_support.json \
VN_NOTES_CACHE=cache/visual_notes_train_all.json \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_support/industry_memory.json \
LETTER_SFT_VARIANTS=raw,type,enhanced \
LETTER_SFT_SHUFFLE_COPIES=4 \
bash scripts/prepare_letter_sft_data.sh \
  data/support/train_industry.json \
  data/support/train_industry_letter_enhanced.json

# 4. 训练
cd EgoCross_SFT_qwen3vl4b
CUDA_VISIBLE_DEVICES=4 llamafactory-cli train configs/lora_industry_letter_enhanced.yaml

# 5. 推理
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross
CUDA_VISIBLE_DEVICES=4 \
LETTER_SAVE_DETAILS=1 \
DATASET_FILTER=ENIGMA \
VN_NOTES_CACHE=cache/visual_notes_test_all.json \
INDUSTRY_MEMORY_CACHE=cache/industry_memory_test/industry_memory.json \
LETTER_PROMPT_WEIGHTS=raw:0.5,type:0.2,enhanced:0.3 \
bash inference/inference_letter_logits.sh \
  output/letter_sft/lora_industry_enhanced \
  EgoCross_test/test.json \
  predictions_letter_logits_industry.json
```


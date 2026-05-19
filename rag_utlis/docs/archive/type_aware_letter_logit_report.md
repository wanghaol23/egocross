# Type-Aware Letter-Logit SFT 技术报告

## 背景

EgoCross 的 industry 子任务只有 20 条 support 样本，但 test 有 245 个问题。早期尝试过 Template-aware Candidate Ranking，也就是把 A/B/C/D 四个选项 verbalize 成完整候选句，再比较 `avg_logP(candidate | frames, question)`。这个方法理论上适合 base VLM，但在官方 full-SFT domain 模型上不稳定，因为官方模型已经被训练成直接输出单字母 `A/B/C/D`。继续要求它给完整候选句打分，会把任务变成语言先验很强的句子打分，容易偏离官方 SFT 的输出分布。

因此当前路线改成：

```text
frames + enhanced prompt -> A/B/C/D
```

也就是保持官方单字母答案形式，只增强输入 prompt；推理阶段不自由生成，而是直接读取下一 token 的 A/B/C/D logits。

这条路线在代码中称为 **Type-Aware Letter-Logit SFT**。

## 核心思想

当前方法由三部分组成：

1. **Letter-output SFT 数据增强**

   训练数据仍然是 ShareGPT 格式，assistant 的 `content` 只包含一个字母，例如 `D`。输入侧加入 question type、visual notes、industry scene/task memory，并做 option shuffle。

2. **官方 SFT 输出范式对齐**

   训练目标不再是候选句排序，而是继续学习官方格式：

   ```text
   Answer with only one letter: A, B, C, or D.
   ```

3. **Letter-logit constrained inference**

   推理时不调用 `generate(max_tokens=16)` 得到自由文本，而是在 prompt 末尾直接取下一 token 的 A/B/C/D log-prob，选 logit 最大的字母。

## 相关文件

### 数据生成

- `scripts/prepare_letter_sft_data.py`
- `scripts/prepare_letter_sft_data.sh`

负责把原始 support JSON 转成 enhanced letter-output SFT 数据。

### 推理

- `inference/inference_letter_logits.py`
- `inference/inference_letter_logits.sh`

负责 letter-logit 推理、prompt ensemble、dataset filter、cache 加载和 LoRA adapter 自动定位。

### 训练配置

- `EgoCross_SFT_qwen3vl4b/configs/lora_industry_letter_enhanced.yaml`
- `EgoCross_SFT_qwen3vl4b/configs/full_sft_industry_letter_enhanced.yaml`

分别对应单卡 LoRA 和多卡 Full SFT。

### 命令记录

- `docs/commands.md`

集中记录数据生成、训练、推理命令。

## 数据生成流程

入口脚本：

```bash
bash scripts/prepare_letter_sft_data.sh \
  data/support/train_industry.json \
  data/support/train_industry_letter_enhanced.json
```

底层 Python 脚本会读取：

```bash
QUESTION_TYPE_CACHE=cache/question_types_support.json
VN_NOTES_CACHE=cache/visual_notes_train_all.json
INDUSTRY_MEMORY_CACHE=cache/industry_memory_support/industry_memory.json
LETTER_SFT_VARIANTS=raw,type,enhanced
LETTER_SFT_SHUFFLE_COPIES=4
```

### 输入

原始 industry support 样本格式类似：

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<image>...Question...\nA: ...\nB: ...\nC: ...\nD: ..."
    },
    {
      "role": "assistant",
      "content": "D"
    }
  ],
  "images": [...],
  "domain": "industry"
}
```

### 输出

输出仍然是 ShareGPT 格式，但 user prompt 被重写，assistant 仍然是单字母：

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<image>...enhanced prompt..."
    },
    {
      "role": "assistant",
      "content": "D"
    }
  ],
  "images": [...],
  "domain": "industry",
  "augmentation": {
    "source_id": 1,
    "variant": "enhanced",
    "shuffle_copy": 0,
    "original_answer": "D",
    "answer": "D",
    "new_label_to_old_label": {"A": "A", "B": "B", "C": "C", "D": "D"},
    "question_type": "counting",
    "has_visual_notes": true,
    "has_industry_memory": true
  }
}
```

同时会生成 manifest：

```text
data/support/train_industry_letter_enhanced.json.manifest.json
```

manifest 用于检查 option shuffle 后答案是否正确映射。

## Prompt Variants

`prepare_letter_sft_data.py` 支持多个 prompt variant，由 `LETTER_SFT_VARIANTS` 控制。

默认：

```bash
LETTER_SFT_VARIANTS=raw,type,enhanced
```

### raw

只保留基本任务输入：

```text
You are given chronologically ordered egocentric video frames from an industrial assembly scenario.

Question:
...

Options:
A. ...
B. ...
C. ...
D. ...

Answer with only one letter: A, B, C, or D.
```

### type

加入自动 question type：

```text
Question type: counting
```

question type 来自 `question_types_support.json`；如果 cache 没匹配，则使用 regex fallback。

### enhanced

加入 question type、visual notes、industry memory：

```text
Question type: counting

Auxiliary visual notes, which may be noisy:
- visible objects: ...
- main actions: ...
- counting cues: ...

Use the original video frames as the primary evidence. The notes are only auxiliary.

Industry scene/task memory, which may be noisy:
- scene id: ENIGMA/111
- clear count categories: ...
- object regions: ...

Use the original video frames as the primary evidence. The memory is only auxiliary.
```

这种 prompt 设计的重点是：notes 和 memory 只作为辅助，不替代图像帧。

## Option Shuffle

脚本会对每条样本做 option shuffle。假设原始样本是：

```text
A: 10
B: 11
C: 12
D: 8
gold = D
```

一次 shuffle 后可能变成：

```text
A: 12
B: 11
C: 8
D: 10
gold = C
```

这样可以降低模型记住固定字母位置的风险，尤其是 20 条 support 极小数据场景下，字母偏置很容易造成过拟合。

实现细节：

- 不原地修改原始 sample，而是 `deepcopy`。
- `new_label_to_old_label` 记录新旧字母映射。
- `answer` 会跟随正确选项文本移动。
- `shuffle_copy=0` 保持原始顺序，其余 copy 使用随机打乱。

如果 20 条样本、3 种 variant、4 个 shuffle copy，则输出：

```text
20 * 3 * 4 = 240
```

条训练样本。

## Visual Notes 与 Industry Memory

### Visual Notes

visual notes 来自：

```text
cache/visual_notes_train_all.json
cache/visual_notes_test_all.json
```

生成时只看：

```text
frames + question
```

不看选项、不看答案。它包含：

- visible objects
- main actions
- spatial relations
- temporal events
- counting cues
- uncertainty

### Industry Memory

industry memory 来自：

```text
cache/industry_memory_support/industry_memory.json
cache/industry_memory_test/industry_memory.json
```

它由 `scripts/build_industry_memory.py` 生成，包含：

- object ontology
- scene atlas
- counting policy
- sample memory
- visual evidence
- contact events
- late frame state

训练时只使用 support memory；推理时可对 test 生成无标签 memory。

## 训练配置

### LoRA 配置

文件：

```text
EgoCross_SFT_qwen3vl4b/configs/lora_industry_letter_enhanced.yaml
```

当前主要配置：

```yaml
model_name_or_path: /testessfs10/users/angyuan.ma/lhk/workspace_egocross/models/industry
stage: sft
do_train: true
finetuning_type: lora

lora_rank: 32
lora_alpha: 128
lora_dropout: 0.05
lora_target: q_proj,k_proj,v_proj,o_proj

dataset: egocross_industry_letter_enhanced
dataset_dir: /testessfs10/users/angyuan.ma/lhk/workspace_egocross/data/support
template: qwen3_vl
cutoff_len: 32768

image_max_pixels: 360000
video_max_pixels: 360000
image_min_pixels: 50176

per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 2.0e-4
num_train_epochs: 15
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
gradient_checkpointing: true

output_dir: /testessfs10/users/angyuan.ma/lhk/workspace_egocross/output/letter_sft/lora_industry_enhanced
```

训练命令：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
CUDA_VISIBLE_DEVICES=4 llamafactory-cli train configs/lora_industry_letter_enhanced.yaml
```

### Full SFT 配置

文件：

```text
EgoCross_SFT_qwen3vl4b/configs/full_sft_industry_letter_enhanced.yaml
```

主要区别：

```yaml
finetuning_type: full
learning_rate: 1.0e-5
num_train_epochs: 10
deepspeed: examples/deepspeed/ds_z2_config.json
```

用于多卡 full parameter tuning。相比 LoRA，Full SFT 更接近官方方案，但显存和训练成本更高。

## Dataset Info

训练数据名是：

```yaml
dataset: egocross_industry_letter_enhanced
```

它在 `data/support/dataset_info.json` 中注册，指向：

```text
train_industry_letter_enhanced.json
```

如果重新生成文件但训练仍读旧数据，需要检查：

```text
data/support/dataset_info.json
```

是否包含对应 dataset name。

## 推理流程

入口脚本：

```bash
bash inference/inference_letter_logits.sh \
  output/letter_sft/lora_industry_enhanced \
  EgoCross_test/test.json \
  predictions_letter_logits_industry.json
```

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
  output/letter_sft/lora_industry_enhanced \
  EgoCross_test/test.json \
  predictions_letter_logits_industry.json
```

### 模型加载

`inference_letter_logits.py` 使用 `load_vl_model()`。它可以加载：

- 完整模型目录，包含 `config.json`
- LoRA adapter 目录，包含 `adapter_config.json`

如果传入的是 sweep 目录：

```text
output/letter_sft/sweep_industry_enhanced/epoch_7
```

脚本会自动寻找唯一子目录：

```text
epoch_7/lora_industry_enhanced
```

这避免了直接传 `epoch_7` 时报 `model_type` 缺失。

### Dataset Filter

推理时可以只跑 industry：

```bash
DATASET_FILTER=ENIGMA
```

这样 `EgoCross_test/test.json` 中非 industry 的问题会被过滤掉。

### Prompt Ensemble

推理阶段支持多个 prompt variant 融合：

```bash
LETTER_PROMPT_WEIGHTS=raw:0.5,type:0.2,enhanced:0.3
```

脚本会分别构造 raw/type/enhanced prompt，得到三组 A/B/C/D logits，然后加权平均。

如果 enhanced notes 噪声大，可以降低 enhanced 权重：

```bash
LETTER_PROMPT_WEIGHTS=raw:0.7,type:0.2,enhanced:0.1
```

也可以只跑原始 prompt：

```bash
LETTER_PROMPT_WEIGHTS=raw:1.0
```

## Letter-Logit Scoring

推理阶段不生成答案文本，而是：

1. 构建 chat prompt。
2. 前向一次模型。
3. 取最后位置 logits。
4. 对 A/B/C/D 的 token id 取 log-prob。
5. 选择最大者。

代码中会同时考虑多种 token 形式：

```python
"A", " A", "A.", " A."
```

每个字母取这些候选 token 的最大 log-prob：

```python
score_A = max(logP("A"), logP(" A"), logP("A."), logP(" A."))
```

这样比自由生成更稳定，因为模型不会输出多余解释、标点或完整句子。

## Frame Selection

`inference_letter_logits.py` 调用：

```python
select_frames_by_question_type()
```

不同题型使用不同帧策略：

- `counting` / `not_visible`: 全局均匀采样。
- `spatial_region` / `interaction_object`: detail frames。
- `timestamp_localization`: temporal frames，保持时间顺序。
- `next_interaction_prediction`: 前 25% 少量上下文 + 后 50% 密集帧。

可通过环境变量控制：

```bash
LETTER_GLOBAL_FRAMES=10
LETTER_DETAIL_FRAMES=16
LETTER_TEMPORAL_FRAMES=24
LETTER_PREDICTION_FRAMES=24
```

## Sweep 训练

为保存多个 epoch 的 LoRA adapter，新增了：

```text
EgoCross_SFT_qwen3vl4b/sweep_letter_industry.sh
```

默认同时跑：

```text
epoch 7, 10, 12, 15
```

并默认使用四张卡：

```text
GPU 1 -> epoch 7
GPU 2 -> epoch 10
GPU 3 -> epoch 12
GPU 4 -> epoch 15
```

运行：

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
bash sweep_letter_industry.sh
```

输出：

```text
output/letter_sft/sweep_industry_enhanced/epoch_7/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_10/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_12/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_15/lora_industry_enhanced
```

指定 epoch 和 GPU：

```bash
EPOCHS="7 10" GPUS="1 2" bash sweep_letter_industry.sh
```

## 合并 LoRA

当前 `inference_letter_logits.py` 可以直接加载 LoRA adapter，因此不强制 merge。

需要 merge 的场景：

- vLLM 推理。
- 官方推理脚本只接受完整模型。
- 想把 base + adapter 导出成一个完整模型目录。

LoRA 训练产物：

```text
adapter_config.json
adapter_model.safetensors
```

merge 后完整模型会包含：

```text
config.json
model-*.safetensors
tokenizer files
```

## 与旧 Candidate Ranking 方案的区别

旧方案：

```text
frames + question + option candidates -> score candidate sentence
```

输出不是直接训练 `A/B/C/D`，而是比较四个 verbalized candidate 的平均 log-prob。

当前方案：

```text
frames + enhanced prompt -> one letter
```

训练和推理都保持官方 SFT 的答案范式。增强只发生在输入端，输出端仍然是单字母。

这更适合官方 domain SFT 模型，因为它已经学习过直接输出 `A/B/C/D`。

## 当前路线的优点

1. **保持官方输出格式**

   与官方 SFT 兼容，不改变 assistant 答案形式。

2. **降低自由生成不确定性**

   推理只比较字母 logits，不依赖 `generate()` 输出文本。

3. **利用题型结构**

   question type 进入 prompt，并驱动 frame selection。

4. **利用外部自动证据**

   visual notes 和 industry memory 给模型提供物体、空间、时间、计数线索。

5. **降低字母位置偏置**

   option shuffle 让正确答案在 A/B/C/D 中移动。

6. **支持 prompt ensemble**

   raw/type/enhanced 可以独立加权，方便在 notes 噪声较大时降权。

## 当前风险

1. **visual notes / memory 可能有噪声**

   如果 enhanced prompt 比 raw 差，应降低 `enhanced` 权重。

2. **support 过小**

   20 条 industry support 经 option shuffle 后样本数变多，但信息量并没有真正变多，过拟合风险仍然高。

3. **LoRA 学习率偏激进**

   当前 LoRA config 使用 `learning_rate: 2.0e-4`，更接近原官方 LoRA 配置。对 20 条数据可能过拟合。可尝试 `5e-6`、`1e-5`、`5e-5` 做对比。

4. **统一 prompt weight 可能不适合所有题型**

   counting、spatial、timestamp、next interaction、not visible 需要不同策略。后续可做 per-question-type prompt weights。

5. **timestamp 题还没有显式解析时间采样**

   当前只是按题型选 temporal frames，尚未根据 `around 4.83s` 这类时间戳取附近帧。

## 推荐实验顺序

1. **先跑 raw-only 推理**

   ```bash
   LETTER_PROMPT_WEIGHTS=raw:1.0
   ```

   确认增强 prompt 是否有收益。

2. **再跑 raw/type**

   ```bash
   LETTER_PROMPT_WEIGHTS=raw:0.8,type:0.2
   ```

3. **再加入 enhanced**

   ```bash
   LETTER_PROMPT_WEIGHTS=raw:0.6,type:0.2,enhanced:0.2
   ```

4. **比较 epoch 7/10/12/15**

   如果 epoch 15 更差，说明继续训练过拟合。

5. **做 checkpoint ensemble**

   对 epoch 7/10/12 的 logits 做平均，通常比单点 checkpoint 稳。

6. **做 option shuffle TTA**

   推理时打乱选项多次，再映射回原始选项平均 logits。这是下一步最值得加的推理增强。

## 一键流程

### 生成 support visual notes 和 memory

```bash
CUDA_VISIBLE_DEVICES=4 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train.json \
  cache/visual_notes_train_all.json
```

```bash
CUDA_VISIBLE_DEVICES=4 INDMEM_MAX_FRAMES=16 \
bash scripts/build_industry_memory.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  data/support/train_industry.json \
  cache/industry_memory_support
```

### 生成 enhanced SFT 数据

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

### 训练 LoRA

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross/EgoCross_SFT_qwen3vl4b
CUDA_VISIBLE_DEVICES=4 llamafactory-cli train configs/lora_industry_letter_enhanced.yaml
```

### 生成 test visual notes 和 memory

```bash
CUDA_VISIBLE_DEVICES=4 VN_MAX_FRAMES=12 \
bash scripts/generate_visual_notes.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  EgoCross_test/test.json \
  cache/visual_notes_test_all.json
```

```bash
CUDA_VISIBLE_DEVICES=4 INDMEM_MAX_FRAMES=16 \
bash scripts/build_industry_memory.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  EgoCross_test/test.json \
  cache/industry_memory_test
```

### Letter-logit 推理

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


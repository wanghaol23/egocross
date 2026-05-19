# Paper-Related Code

这份文档只讲当前和论文最密切相关的代码。当前论文不再把你的方法写成一个完全独立的新路线，而是突出两个核心增强：

1. **Letter-output data augmentation**
2. **Constrained A/B/C/D letter-logit inference**

## 方法总览

当前方法保持官方答案格式不变：

```text
assistant content = "A" / "B" / "C" / "D"
```

增强只发生在输入侧：

```text
frames
+ question type
+ visual notes
+ industry scene/task memory
+ option shuffle
+ question/options
-> one letter
```

推理时不自由生成，而是：

```text
prompt -> model forward -> next-token logits -> compare A/B/C/D
```

整体数据流：

```text
support ShareGPT JSON
    -> question type cache
    -> visual notes cache
    -> industry scene/task memory cache
    -> prepare_letter_sft_data.py
    -> enhanced ShareGPT JSON, assistant target is still one letter
    -> LLaMA-Factory LoRA / full SFT
    -> inference_letter_logits.py
    -> A/B/C/D predictions
```

最重要的设计约束：

```text
增强输入，不改变输出。
训练 target 仍然是 A/B/C/D，不是解释，不是 candidate sentence。
```

## 1. 数据增强：prepare_letter_sft_data.py

文件：

```text
scripts/prepare_letter_sft_data.py
scripts/prepare_letter_sft_data.sh
```

这是论文中 **letter-output data augmentation** 的核心实现。

### 输入

```text
data/support/train_industry.json
```

原始样本是 ShareGPT 格式：

```json
{
  "messages": [
    {"role": "user", "content": "<image>...Question...\nA: ...\nB: ...\nC: ...\nD: ..."},
    {"role": "assistant", "content": "D"}
  ],
  "images": [...],
  "domain": "industry"
}
```

### 输出

```text
data/support/train_industry_letter_enhanced.json
data/support/train_industry_letter_enhanced.json.manifest.json
```

输出仍然是 ShareGPT 格式。关键点：

- `messages[1].content` 仍然只是单字母
- 不把答案改成解释
- 不生成 CoT
- 不把候选句作为监督目标

### Prompt variants

由环境变量控制：

```bash
LETTER_SFT_VARIANTS=raw,type,enhanced
```

#### raw

只包含基础输入：

```text
frames + question + options
```

#### type

加入 question type：

```text
Question type: counting
```

#### enhanced

加入：

```text
Question type
Auxiliary visual notes
Industry scene/task memory
Question
Options
Answer with only one letter: A, B, C, or D.
```

`enhanced` 是论文中最应该重点写的输入侧增强。它不改变样本标签，只把原始问题改写为更结构化的用户 prompt。

### Option shuffle

由环境变量控制：

```bash
LETTER_SFT_SHUFFLE_COPIES=4
```

关键函数：

```text
shuffled_options()
```

逻辑：

```text
copy 0: 保留原始 A/B/C/D 顺序
copy 1..N: 随机打乱 options
gold answer 跟随正确 option text 移动
manifest 记录 new_label_to_old_label
```

例子：

```text
原始:
A: 10
B: 11
C: 12
D: 8
gold = D

shuffle 后:
A: 12
B: 11
C: 8
D: 10
gold = C
```

这个增强用于降低模型在 20 条 support 上学习字母位置偏置。

实现细节：

```text
copy_idx = 0:
  保留原始选项顺序，方便和官方样本对齐。

copy_idx > 0:
  打乱 A/B/C/D 对应的 option text。
  正确答案字母根据 option text 重新映射。
```

因此 option shuffle 不是新标注，也不是引入外部数据。它只是对同一条 support QA 做 label-preserving augmentation。

### Manifest

每条增强样本会保存：

```json
{
  "source_id": 1,
  "variant": "enhanced",
  "shuffle_copy": 1,
  "original_answer": "D",
  "answer": "C",
  "new_label_to_old_label": {"A": "C", "B": "B", "C": "D", "D": "A"},
  "question_type": "counting",
  "has_visual_notes": true,
  "has_industry_memory": true
}
```

这方便检查 shuffle 后答案是否正确。

### 不做什么

这个脚本刻意不做以下事情：

```text
不把 assistant content 改成长文本。
不写入答案解释。
不写入 chain-of-thought。
不把候选项 verbalize 成完整句子作为训练 target。
```

这些限制是为了让方法和官方 SFT 范式保持一致。

## 2. Prompt 构造：build_letter_prompt

文件：

```text
egocross_candidate_ranking.py
```

核心函数：

```text
build_letter_prompt()
```

虽然文件名里有 `candidate_ranking`，但当前 letter-output 方法也复用这里的 prompt 工具。

`build_letter_prompt()` 负责：

- 根据 variant 生成 raw/type/enhanced prompt
- 格式化 options
- 插入 visual notes
- 插入 industry memory
- 保持输出指令为单字母

prompt 结尾固定为：

```text
Answer with only one letter: A, B, C, or D.
```

这是论文里“保持官方单字母格式”的代码依据。

三种 prompt 的区别：

```text
raw:
  Question + Options + one-letter instruction

type:
  Question type + Question + Options + one-letter instruction

enhanced:
  Domain description
  Question type
  Auxiliary visual notes
  Industry scene/task memory
  Question + Options + one-letter instruction
```

`enhanced` prompt 中会强调：

```text
Use the original video frames as the primary evidence.
The notes/memory are auxiliary and may be noisy.
```

这样做是为了防止模型过度相信自动生成的 notes/memory。

相关函数：

```text
formatted_options()
classify_question()
visual_notes_to_text()
industry_memory_to_text()
get_visual_notes_for_sample()
get_industry_memory_for_sample()
```

cache lookup 的原则是：

```text
训练:
  support sample 只匹配 support cache。

推理:
  test sample 可以匹配 test visual notes / test industry memory。
  test cache 不能包含 test label。

question type:
  cache 匹配不上时会 fallback 到 regex classifier。
```

## 3. Visual Notes

文件：

```text
scripts/generate_visual_notes.py
scripts/generate_visual_notes.sh
```

输出：

```text
cache/visual_notes_train_all.json
cache/visual_notes_test_all.json
```

生成原则：

- 只看 frames + question
- 不看 options
- 不看 answer
- 不回答题目
- 不生成推理链

字段：

```text
visible_objects
main_actions
spatial_relations
temporal_events
counting_cues
uncertainty
```

论文中应描述为 noisy auxiliary visual evidence。

生成 prompt 的边界：

```text
输入: frames + question
不输入: options
不输入: answer
输出: concise JSON observation
```

它的作用不是帮模型“推理出正确答案”，而是把视频中可见的物体、动作、空间关系、时间线索压缩成一段可读的辅助证据。

## 4. Industry Scene/Task Memory

文件：

```text
scripts/build_industry_memory.py
scripts/build_industry_memory.sh
```

输出：

```text
cache/industry_memory_support/industry_memory.json
cache/industry_memory_test/industry_memory.json
```

字段包括：

```text
object ontology
scene atlas
counting policy
object regions
counting inventory
hand-object contacts
temporal contact events
late-frame state
```

训练只用 support memory。

推理可以生成 test memory，但不能使用 test label。

论文中应强调：

```text
memory is noisy auxiliary evidence;
original video frames remain primary evidence.
```

和 visual notes 的区别：

```text
visual notes:
  每条样本的 question-aware 视觉观察。

industry memory:
  更偏 industry 场景结构，包括 object ontology、layout、counting policy、
  contact state、late-frame state 等。
```

support memory 可以利用 support answer 做 counting calibration；test memory 只能从 test frames/question/options 生成，不能读 test answer。

## 5. 训练配置

### LoRA

文件：

```text
EgoCross_SFT_qwen3vl4b/configs/lora_industry_letter_enhanced.yaml
```

关键配置：

```yaml
model_name_or_path: /testessfs10/users/angyuan.ma/lhk/workspace_egocross/models/industry
dataset: egocross_industry_letter_enhanced
finetuning_type: lora
template: qwen3_vl
```

这说明训练从官方 industry SFT checkpoint 继续做 LoRA，目标仍然是单字母输出。

训练脚本不是自定义 PyTorch trainer，而是 LLaMA-Factory：

```bash
cd EgoCross_SFT_qwen3vl4b
CUDA_VISIBLE_DEVICES=4 llamafactory-cli train configs/lora_industry_letter_enhanced.yaml
```

LLaMA-Factory 读的是：

```text
data/support/dataset_info.json
```

其中 `egocross_industry_letter_enhanced` 指向增强后的 ShareGPT JSON。

### Full SFT

文件：

```text
EgoCross_SFT_qwen3vl4b/configs/full_sft_industry_letter_enhanced.yaml
```

用于多卡 full fine-tuning。

### Dataset mapping

文件：

```text
data/support/dataset_info.json
```

需要包含：

```text
egocross_industry_letter_enhanced
```

并指向：

```text
train_industry_letter_enhanced.json
```

## 6. Epoch Sweep

文件：

```text
EgoCross_SFT_qwen3vl4b/sweep_letter_industry.sh
```

作用：

- 训练多个 epoch budget
- 默认 epoch: 7, 10, 12, 15
- 默认 GPU: 1, 2, 3, 4
- 每个 epoch 单独保存 LoRA adapter

输出：

```text
output/letter_sft/sweep_industry_enhanced/epoch_7/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_10/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_12/lora_industry_enhanced
output/letter_sft/sweep_industry_enhanced/epoch_15/lora_industry_enhanced
```

论文中可写为 epoch budget sweep / model selection。

## 7. Constrained Letter-Logit Inference

文件：

```text
inference/inference_letter_logits.py
inference/inference_letter_logits.sh
```

这是论文中 **constrained A/B/C/D letter-logit inference** 的核心实现。

### 关键逻辑

推理时不做：

```python
model.generate(max_new_tokens=16)
```

而是：

```text
build prompt
run one forward pass
take final-position logits
compute log_softmax
read A/B/C/D token scores
argmax
```

核心函数：

```text
letter_token_ids()
score_letters_for_prompt()
fuse_prompt_scores()
score_sample()
```

### Token variants

`letter_token_ids()` 会同时考虑：

```text
"A"
" A"
"A."
" A."
```

对每个字母取最大值：

```text
score_A = max(logP("A"), logP(" A"), logP("A."), logP(" A."))
```

这样避免 tokenizer 对空格/标点的差异影响判断。

### Prompt ensemble

由环境变量控制：

```bash
LETTER_PROMPT_WEIGHTS=raw:0.5,type:0.2,enhanced:0.3
```

含义：

```text
final_score =
0.5 * raw_logits
+ 0.2 * type_logits
+ 0.3 * enhanced_logits
```

如果 notes/memory 噪声大，可以改为：

```bash
LETTER_PROMPT_WEIGHTS=raw:0.8,type:0.2
```

或：

```bash
LETTER_PROMPT_WEIGHTS=raw:1.0
```

## 8. 与旧 Candidate Ranking 的区别

旧 candidate ranking：

```text
frames + question + option candidates
-> score verbalized candidate sentence
```

当前 letter-output 方法：

```text
frames + enhanced prompt
-> single letter target
-> compare A/B/C/D next-token logits
```

差异：

- 不把候选项变成完整英文答案句作为监督
- 不改变 assistant 输出格式
- 不依赖自由生成
- 重点是输入增强和受限 letter logits

所以当前论文中可以保留 option-conditioned ranking 作为整体系统背景，但不要把本方法写成“又开了一条完全独立路线”。这里的贡献更准确地说是：

```text
在官方单字母 SFT 范式上做输入侧增强；
在推理端用受限 A/B/C/D letter logits 替代自由生成。
```

## 9. 论文中建议表述

可以写成：

```text
We keep the official ShareGPT single-letter supervision unchanged.
For industrial samples, we augment only the user-side prompt with question type,
visual notes, industry memory, and option-shuffled views.
At inference time, we replace free-form decoding with constrained next-token
letter-logit scoring over A/B/C/D.
```

避免写成：

```text
a completely separate route
candidate sentence ranking
chain-of-thought reasoning
```

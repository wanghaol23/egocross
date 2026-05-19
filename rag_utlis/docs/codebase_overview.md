# Codebase Overview

这份文档解释当前 EgoCross 工作区的整体结构。它不讲细节命令，命令集中放在 `usage.md`。

## 根目录

```text
/testessfs10/users/angyuan.ma/lhk/workspace_egocross
```

主要内容：

```text
data/                     support 训练数据
EgoCross_test/             test 数据和 test frames
models/                    base Qwen3-VL 和官方 domain SFT 模型
cache/                     自动生成的 question type、visual notes、industry memory
scripts/                   数据准备、训练辅助、缓存生成、工具脚本
inference/                 推理脚本
EgoCross_SFT_qwen3vl4b/    LLaMA-Factory 训练配置和 sweep 脚本
LlamaFactory-main/         本地 LLaMA-Factory 源码
output/                    训练输出模型、LoRA adapter、实验结果
docs/                      当前整理后的文档
```

## 数据

### Support 数据

```text
data/support/train.json
data/support/train_animal.json
data/support/train_industry.json
data/support/train_surgery.json
data/support/train_xsports.json
```

其中 `train_industry.json` 是当前 letter-output augmentation 方法的主要输入。

增强后的 industry 训练数据输出为：

```text
data/support/train_industry_letter_enhanced.json
data/support/train_industry_letter_enhanced.json.manifest.json
```

### Test 数据

```text
EgoCross_test/test.json
EgoCross_test/egocross_testbed/
```

`test.json` 里包含 test question/options/video paths，没有 ground-truth answer。

## 模型

### Base model

```text
models/Qwen/Qwen3-VL-4B-Instruct/
```

这是 Qwen3-VL-4B base/instruct 模型。

### 官方 domain SFT 模型

```text
models/animal/
models/industry/
models/surgery/
models/xsports/
```

当前 industry letter-output augmentation 训练默认从：

```text
models/industry/
```

初始化，因为它已经是官方 industry full-SFT checkpoint。

如果 LLaMA-Factory 加载这些模型时报 `rope_scaling=None`，使用：

```text
scripts/fix_qwen3vl_rope_scaling.py
```

修复 config。

## Cache

缓存目录：

```text
cache/
```

重要缓存：

```text
cache/question_types_support.json
cache/visual_notes_train_all.json
cache/visual_notes_test_all.json
cache/industry_memory_support/industry_memory.json
cache/industry_memory_test/industry_memory.json
```

这些缓存用于增强 prompt，但不是人工标注。

## Scripts

当前主线相关脚本：

```text
scripts/prepare_letter_sft_data.py       生成增强 ShareGPT SFT 数据
scripts/prepare_letter_sft_data.sh       上面脚本的 shell wrapper
scripts/generate_visual_notes.py         生成 visual notes
scripts/generate_visual_notes.sh
scripts/build_industry_memory.py         生成 industry scene/task memory
scripts/build_industry_memory.sh
scripts/generate_question_types.py       生成/缓存 question type
scripts/generate_question_types.sh
scripts/fix_qwen3vl_rope_scaling.py      修复官方 Qwen3-VL domain config
```

历史或辅助实验脚本：

```text
scripts/train_candidate_ranking_lora.py
scripts/train_yesno_listwise_lora.py
scripts/ensemble_predictions.py
scripts/find_hard_samples.py
```

这些仍然保留，但不是当前论文里最重点的代码。

## Inference

当前论文相关推理：

```text
inference/inference_letter_logits.py
inference/inference_letter_logits.sh
```

功能：

- 加载完整模型或 LoRA adapter
- 构造 raw/type/enhanced prompt
- 不自由生成
- 直接比较 A/B/C/D next-token logits
- 支持 `DATASET_FILTER=ENIGMA`
- 支持 `LETTER_PROMPT_WEIGHTS`

历史推理：

```text
inference/inference_candidate_ranking.py
inference/inference_yesno_ranking.py
inference/inference_tta_logprob.py
```

## Training Configs

LLaMA-Factory 配置位于：

```text
EgoCross_SFT_qwen3vl4b/configs/
```

当前论文相关：

```text
configs/lora_industry_letter_enhanced.yaml
configs/full_sft_industry_letter_enhanced.yaml
```

多 epoch sweep：

```text
EgoCross_SFT_qwen3vl4b/sweep_letter_industry.sh
```

默认并行训练 epoch 7/10/12/15，输出到：

```text
output/letter_sft/sweep_industry_enhanced/
```

## Output

主要输出：

```text
output/letter_sft/lora_industry_enhanced/
output/letter_sft/sweep_industry_enhanced/epoch_*/lora_industry_enhanced/
predictions_letter_logits_industry*.json
```

`output/letter_sft/...` 是当前方法的 LoRA adapter。

## Docs

当前 docs 主入口：

```text
docs/README.md
docs/codebase_overview.md
docs/paper_related_code.md
docs/usage.md
```

历史文档：

```text
docs/archive/
```

## 当前论文方法对应关系

论文中与你方法相关的关键词：

```text
letter-output data augmentation
ShareGPT single-letter target
question type
visual notes
industry scene/task memory
option shuffle
constrained A/B/C/D letter-logit inference
```

对应代码：

```text
scripts/prepare_letter_sft_data.py
egocross_candidate_ranking.py::build_letter_prompt
inference/inference_letter_logits.py
EgoCross_SFT_qwen3vl4b/configs/lora_industry_letter_enhanced.yaml
```


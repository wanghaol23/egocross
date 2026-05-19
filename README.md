# EgoCross Yes/No Training Workspace

This workspace now keeps **two parallel Yes/No training lines**:

1. `yesno_expert_training/`
   The original Yes/No listwise LoRA training line.
2. `yesno_expert_training_rag/`
   A new line that keeps the original method intact, but adds RAG-style prompt enhancement:
   `question type + visual notes + industry memory`.

The key design choice is:

- **the old version is preserved**
- **the RAG version is added as a new line**
- **old scripts are not overwritten**

## 1. What this repo is doing

The main method is an **option-conditioned Yes/No listwise ranking trainer** for EgoCross support data.

For each multiple-choice sample with options `A/B/C/D`, the model does not directly predict the final letter during training.
Instead, it evaluates each option with a Yes/No judgment:

```text
score_i = logP(Yes | video, question, option_i) - logP(No | video, question, option_i)
```

Then the trainer optimizes:

- a per-option **binary Yes/No loss**
- a grouped **4-way ranking loss**
- optional **base-model KL regularization**

This is the common core of both versions.

## 2. Two Versions

### 2.1 Original version

Directory:

```text
yesno_expert_training/
```

This is the original training line. It uses the standard Yes/No prompt without RAG prompt augmentation.

Main entrypoints:

- `yesno_expert_training/train_yesno_expert.sh`
- `yesno_expert_training/train_yesno_mixed.sh`

Main configs:

- `yesno_expert_training/configs/animal.yaml`
- `yesno_expert_training/configs/industry.yaml`
- `yesno_expert_training/configs/surgery.yaml`
- `yesno_expert_training/configs/xsports.yaml`
- `yesno_expert_training/configs/mixed_all.yaml`

Main shared scripts:

- `scripts/train_yesno_listwise_lora.py`
- `scripts/train_yesno_from_yaml.py`
- `inference/inference_yesno_ranking.py`

### 2.2 Mixed backbone and vertical SFT in the original version

In the original line, `train_yesno_mixed.sh` is the joint-training stage for the
shared `mixed_all` Yes/No model.

But for **specialized domain improvement**, the more important path is:

1. train/export the mixed model
2. merge it to `output/yesno_experts_merged/mixed_all`
3. run domain-specific original-SFT adaptation on top of that merged model

Main scripts for this vertical improvement path:

- `yesno_expert_training/train_sft_xsports_from_mixed.sh`
- `yesno_expert_training/train_sft_industry_from_mixed.sh`

These scripts use the original LLaMA-Factory SFT loss, not the Yes/No listwise
loss, and are meant to turn the mixed shared model into a stronger
domain-specialized checkpoint.

So in this repo, `mixed_all` is not only a final mixed model. Its main use is
also to serve as the starting point for vertical/domain-specific uplift.

### 2.3 RAG-enhanced version

Directory:

```text
yesno_expert_training_rag/
```

This line keeps the same Yes/No loss formulation, but changes the input prompt by injecting:

- question type
- visual notes
- industry scene/task memory

Main entrypoints:

- `yesno_expert_training_rag/train_yesno_expert_rag.sh`
- `yesno_expert_training_rag/train_yesno_mixed_rag.sh`

Main configs:

- `yesno_expert_training_rag/configs/animal_rag.yaml`
- `yesno_expert_training_rag/configs/industry_rag.yaml`
- `yesno_expert_training_rag/configs/surgery_rag.yaml`
- `yesno_expert_training_rag/configs/xsports_rag.yaml`
- `yesno_expert_training_rag/configs/mixed_all_rag.yaml`

New shared scripts:

- `scripts/yesno_rag_utils.py`
- `scripts/train_yesno_listwise_lora_rag.py`
- `scripts/train_yesno_from_yaml_rag.py`
- `inference/inference_yesno_ranking_rag.py`

## 3. Relation to `rag_utlis/`

This workspace also contains a trimmed RAG utility directory:

```text
rag_utlis/
```

This directory was renamed from the older nested `workspace_egocross/` copy and
keeps the RAG-related utilities and caches without the redundant nested models,
outputs, test frames, or duplicate LLaMA-Factory checkout.

Key reused files:

- `rag_utlis/egocross_candidate_ranking.py`
- `rag_utlis/cache/question_types_support.json`
- `rag_utlis/cache/visual_notes_train_all.json`
- `rag_utlis/cache/visual_notes_test_all.json`
- `rag_utlis/cache/industry_memory_support/industry_memory.json`
- `rag_utlis/cache/industry_memory_test/industry_memory.json`

The new `yesno_expert_training_rag/` line **reuses** those components, but does not overwrite the old Yes/No line.

## 4. Data

Support data:

```text
data/support/train.json
data/support/train_animal.json
data/support/train_industry.json
data/support/train_surgery.json
data/support/train_xsports.json
```

The dataset mapping is defined in:

```text
data/support/dataset_info.json
```

Important entries:

- `egocross -> train.json`
- `egocross_animal -> train_animal.json`
- `egocross_industry -> train_industry.json`
- `egocross_surgery -> train_surgery.json`
- `egocross_xsports -> train_xsports.json`

Test data:

```text
EgoCross_test/egocross_testbed/test.json
```

## 5. Training objective

For one grouped sample:

1. sample frames from the video
2. build four prompts, one per option
3. compute one Yes/No score per option
4. optimize:

```text
loss = yesno_weight * binary_yesno_loss
     + listwise_weight * ranking_loss
     + base_kl_weight * base_kl_loss
```

Where:

- `binary_yesno_loss`: supervise gold option as `Yes`, negatives as `No`
- `ranking_loss`: either `listwise_ce` or `pairwise_margin`
- `base_kl_loss`: optional KL toward frozen base-model option scores

## 6. Prompt difference between old and RAG versions

### Old version

The original line uses a plain Yes/No prompt:

```text
video frames
+ question
+ candidate answer
-> Yes or No
```

### RAG version

The new line can inject:

```text
video frames
+ question type
+ visual notes
+ industry memory
+ question
+ candidate answer
-> Yes or No
```

The active mode is controlled by:

```text
prompt_mode = raw | type | notes | memory | enhanced
```

The default in the new configs is:

```text
prompt_mode: enhanced
```

## 7. Frame selection

### Old version

The original line mainly uses:

```text
max_frames
```

and uniform frame sampling.

### RAG version

The new line can additionally use type-aware frame budgets:

- `global_frames`
- `detail_frames`
- `temporal_frames`
- `prediction_frames`

These are used through:

```text
scripts/yesno_rag_utils.py
```

and the type-aware selection utilities reused from `rag_utlis/`.

## 8. Outputs

### Original version outputs

- LoRA adapters:
  `output/yesno_experts_lora/<domain>`
- merged full models:
  `output/yesno_experts_merged/<domain>`
- support eval:
  `output/yesno_experts_support_eval/<domain>_support_predictions.json`
- test eval:
  `output/yesno_experts_test_eval/<domain>_predictions.json`
- XSports vertical SFT outputs from mixed:
  `output/sft_xsports_from_mixed/`
- Industry vertical SFT outputs from mixed:
  `output/sft_industry_from_mixed/`

### RAG version outputs

- LoRA adapters:
  `output/yesno_experts_lora_rag/<domain>`
- merged full models:
  `output/yesno_experts_merged_rag/<domain>`
- support eval:
  `output/yesno_experts_support_eval_rag/<domain>_support_predictions.json`
- test eval:
  `output/yesno_experts_test_eval_rag/<domain>_predictions.json`

## 9. Mixed inference and expert routing

The file:

```text
inference/inference_yesno_ranking.py
```

does **not** always run a single checkpoint.

If `models_dir` contains the four subdirectories:

```text
animal/
industry/
surgery/
xsports/
```

then the script will:

- call `build_domain_model_dirs()`
- map each sample with `dataset_to_domain()`
- select `selected_model_dir = domain_model_dirs[domain]`

So the common mixed prediction file:

```text
predictions_yesno_listwise_experts.json
```

is usually an **expert-routed mixed prediction file**, not necessarily the
output of one monolithic model.

This routing behavior is also why:

- `yesno_expert_training/train_sft_xsports_from_mixed.sh`
- `yesno_expert_training/train_sft_industry_from_mixed.sh`

can use `predictions_yesno_listwise_experts.json` as fallback predictions and
replace only the target-domain rows after vertical SFT inference.

## 10. Quick start

All commands assume:

```bash
cd /share/home/group5/workspace_egocross
conda activate Egocross
```

### 10.1 Original mixed training

```bash
bash yesno_expert_training/train_yesno_mixed.sh --dry-run
bash yesno_expert_training/train_yesno_mixed.sh
```

### 10.2 Original single-domain training

```bash
bash yesno_expert_training/train_yesno_expert.sh \
  yesno_expert_training/configs/industry.yaml --dry-run
```

### 10.3 Original mixed expert-routed inference

This is the standard old-version inference entrypoint. If the model directory
contains `animal/`, `industry/`, `surgery/`, and `xsports/`, it will route each
test sample to the matched expert automatically.

```bash
bash inference/inference_yesno_ranking.sh
```

### 10.4 Original vertical SFT from mixed

This is the main path for specialized uplift in the old version:

```bash
bash yesno_expert_training/train_sft_xsports_from_mixed.sh --dry-run
bash yesno_expert_training/train_sft_industry_from_mixed.sh --dry-run
```

### 10.5 RAG mixed training

```bash
bash yesno_expert_training_rag/train_yesno_mixed_rag.sh --dry-run
bash yesno_expert_training_rag/train_yesno_mixed_rag.sh
```

### 10.6 RAG mixed test inference

```bash
bash yesno_expert_training_rag/inference/run_mixed_all_inference_rag.sh --dry-run
bash yesno_expert_training_rag/inference/run_mixed_all_inference_rag.sh
```

## 11. CUDA device note

If you run:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 bash ...
```

then inside PyTorch and the stack trace:

- logical `GPU 0` means physical `GPU 4`
- logical `GPU 1` means physical `GPU 5`
- logical `GPU 2` means physical `GPU 6`
- logical `GPU 3` means physical `GPU 7`

So an OOM on `GPU 0` in the traceback does **not** necessarily mean physical GPU 0 on the machine.

## 12. Recommended reading order

If you want the old method only:

1. `yesno_expert_training/README.md`
2. `scripts/train_yesno_listwise_lora.py`
3. `inference/inference_yesno_ranking.py`
4. `yesno_expert_training/train_sft_xsports_from_mixed.sh`
5. `yesno_expert_training/train_sft_industry_from_mixed.sh`

If you want the RAG-enhanced line:

1. `yesno_expert_training_rag/README.md`
2. `scripts/yesno_rag_utils.py`
3. `scripts/train_yesno_listwise_lora_rag.py`
4. `inference/inference_yesno_ranking_rag.py`

If you want the RAG utility subproject itself:

1. `rag_utlis/docs/README.md`
2. `rag_utlis/docs/codebase_overview.md`
3. `rag_utlis/docs/usage.md`

# Yes/No Expert Training With RAG

This directory keeps the original `yesno_expert_training/` line untouched and
adds a parallel `*_rag` entry line for:

- Yes/No listwise loss
- mixed-domain or per-domain training
- question type / visual notes / industry memory enhanced prompts

The new line uses these new root-level scripts:

- `scripts/yesno_rag_utils.py`
- `scripts/train_yesno_listwise_lora_rag.py`
- `scripts/train_yesno_from_yaml_rag.py`
- `inference/inference_yesno_ranking_rag.py`

Current implementation prefers a root-level `egocross_candidate_ranking.py` if
it exists later, and otherwise falls back to
`rag_utlis/egocross_candidate_ranking.py`.

The old nested `workspace_egocross/` copy has been simplified and renamed to
`rag_utlis/`, which now keeps only the RAG-related utilities, caches, docs, and
lightweight configs that this line actually reuses.

## Layout

- `train_yesno_expert_rag.sh`: train one RAG-enhanced expert from one config.
- `train_yesno_mixed_rag.sh`: shortcut for the mixed-all config.
- `configs/*.yaml`: mixed and per-domain RAG configs.
- `inference/run_mixed_all_inference_rag.sh`: full-test inference for the mixed RAG model.

## Usage

Train the mixed-all RAG model:

```bash
conda activate Egocross
CUDA_VISIBLE_DEVICES=0 bash yesno_expert_training_rag/train_yesno_mixed_rag.sh
```

Dry-run:

```bash
bash yesno_expert_training_rag/train_yesno_mixed_rag.sh --dry-run
```

Full-test inference:

```bash
CUDA_VISIBLE_DEVICES=0 bash yesno_expert_training_rag/inference/run_mixed_all_inference_rag.sh
```

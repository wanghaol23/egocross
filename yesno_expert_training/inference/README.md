# Industry Yes/No Expert Inference

This folder runs evaluation/inference only on the industry subset of the
EgoCross test set.

It keeps the original Yes/No scoring implementation in
`inference/inference_yesno_ranking.py`. The only extra step is filtering the
full test JSON to industry samples before inference.

## Usage

```bash
conda activate Egocross
CUDA_VISIBLE_DEVICES=0 bash yesno_expert_training/inference/run_industry_inference.sh
```

Dry-run without loading the model:

```bash
bash yesno_expert_training/inference/run_industry_inference.sh --dry-run
```

Edit `configs/industry.yaml` if your industry model or output path is
different.

Default outputs:

- Filtered input: `yesno_expert_training/inference/generated/industry_test.json`
- Predictions: `output/yesno_experts_test_eval/industry_predictions.json`
- Score details: `output/yesno_experts_test_eval/industry_predictions.json.details.json`
- Logs: `EgoCross_SFT_qwen3vl4b/logs/yesno_expert_inference`

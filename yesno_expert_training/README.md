# Yes/No Expert Training

This folder contains a small, per-domain launcher for the existing Yes/No
listwise LoRA trainer.

## Layout

- `train_yesno_expert.sh`: train one expert from one config.
- `configs/animal.yaml`: animal support-set expert.
- `configs/xsports.yaml`: xsports support-set expert.
- `configs/surgery.yaml`: surgery support-set expert.
- `configs/industry.yaml`: industry support-set expert.

## Usage

Train one domain:

```bash
conda activate Egocross
CUDA_VISIBLE_DEVICES=0 bash yesno_expert_training/train_yesno_expert.sh \
  yesno_expert_training/configs/animal.yaml
```

Dry-run the resolved command:

```bash
bash yesno_expert_training/train_yesno_expert.sh \
  yesno_expert_training/configs/animal.yaml --dry-run
```

The launcher prefers `python` and `llamafactory-cli` from the active conda
environment. If they are not on `PATH`, it falls back to
`/share/home/group5/miniconda3/envs/Egocross/bin`.

Each config controls its own base model, dataset, output directories, and
Yes/No training hyperparameters. Edit the target domain YAML before launching
another run.

For faster Yes/No training, a config can set:

```yaml
use_batched_trainer: true
option_batch_size: 4
```

This keeps each option prompt independent, but scores up to four options in
one model forward pass. If this runs out of memory, reduce
`option_batch_size` to `2` or `1`.

Outputs are written by default under:

- LoRA adapters: `output/yesno_experts_lora/<domain>`
- merged full models: `output/yesno_experts_merged/<domain>`
- support predictions: `output/yesno_experts_support_eval/<domain>_support_predictions.json`
- logs: `EgoCross_SFT_qwen3vl4b/logs/yesno_expert_training`

Set `skip_eval: true` or `merge_after_train: false` in a config if you only
want the LoRA adapter.

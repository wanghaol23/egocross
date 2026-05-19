---
license: cc-by-nc-4.0
task_categories:
  - visual-question-answering
  - video-text-to-text
language:
  - en
tags:
  - egocentric
  - video-understanding
  - vlm
  - multi-choice
size_categories:
  - n<1K
---

# EgoCross Training Data

Training data for fine-tuning Vision-Language Models on egocentric video understanding tasks.

## Dataset Description

This dataset contains 80 multi-choice QA samples across 4 egocentric domains:

| Domain | Source | Samples | Frames | Description |
|--------|--------|---------|--------|-------------|
| Animal | EgoPet | 20 | 175 | Pet-mounted camera footage |
| Industry | ENIGMA | 20 | 317 | Industrial assembly operations |
| XSports | ExtremeSportFPV | 20 | 200 | First-person extreme sports |
| Surgery | CholecTrack20 | 20 | 567 | Laparoscopic surgery videos |

## Files

- `train.json` - All 80 samples
- `train_animal.json` - 20 animal domain samples
- `train_industry.json` - 20 industry domain samples
- `train_xsports.json` - 20 extreme sports samples
- `train_surgery.json` - 20 surgery domain samples
- `dataset_info.json` - LLaMA-Factory configuration
- `frames/` - Video frames (1259 images)

## Data Format

ShareGPT format for multi-modal training:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<image><image>...<image>Question?\nA) Option A\nB) Option B\nC) Option C\nD) Option D"
    },
    {
      "role": "assistant",
      "content": "A"
    }
  ],
  "images": ["frames/Domain/VideoID/frames/qid/frame_XXX.jpg", ...],
  "domain": "animal"
}
```

## Usage

### Download

```bash
huggingface-cli download YOUR_USERNAME/egocross-data --local-dir ./data
```

### Prepare (convert to absolute paths)

```python
import json
import os

DATA_ROOT = os.path.abspath("./data")

with open(f"{DATA_ROOT}/train.json") as f:
    data = json.load(f)

for sample in data:
    sample["images"] = [f"{DATA_ROOT}/{img}" for img in sample["images"]]

with open(f"{DATA_ROOT}/train.json", "w") as f:
    json.dump(data, f, indent=2)
```

### Train with LLaMA-Factory

```bash
FORCE_TORCHRUN=1 NNODES=1 NPROC_PER_NODE=4 \
    llamafactory-cli train \
    --model_name_or_path Qwen/Qwen3-VL-4B-Instruct \
    --dataset egocross \
    --dataset_dir ./data \
    --template qwen3_vl \
    --finetuning_type full \
    --deepspeed examples/deepspeed/ds_z2_config.json \
    --image_max_pixels 360000 \
    --output_dir ./output
```

## Citation

```bibtex
@article{li2025egocross,
  title={Egocross: Benchmarking multimodal large language models for cross-domain egocentric video question answering},
  author={Li, Yanjun and Fu, Yuqian and Qian, Tianwen and Xu, Qi'ao and Dai, Silong and Paudel, Danda Pani and Van Gool, Luc and Wang, Xiaoling},
  journal={arXiv preprint arXiv:2508.10729},
  year={2025}
}
```

## License

CC-BY-NC-4.0. For research purposes only.

## Acknowledgments

Original datasets: EgoPet, ENIGMA, ExtremeSportFPV, CholecTrack20

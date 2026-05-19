# Environment Setup

`environment.yml` 已经改成干净的最小 conda 环境，只负责 Python 和基础构建工具。深度学习相关包通过 pip 安装，避免旧文件里 CUDA 12/13 混装、`transformers` 5.x 过激升级、反导出依赖过多的问题。

## Recommended Fresh Setup

```bash
cd /testessfs10/users/angyuan.ma/lhk/workspace_egocross
bash scripts/setup_environment.sh
conda activate Egocross
```

如果 `Egocross` 环境已经存在但只是空环境，可以直接补装依赖：

```bash
REUSE_EXISTING=1 bash scripts/setup_environment.sh
conda activate Egocross
```

默认安装：

- Python 3.11
- PyTorch 2.6.0 CUDA 12.4 wheels
- local editable `LlamaFactory-main`
- `LlamaFactory-main/requirements/metrics.txt`
- `transformers>=4.57.1,<5.0.0`
- `qwen-vl-utils`
- `peft`、`accelerate`、`datasets`、`deepspeed` 等训练/推理依赖

如果机器驱动不支持 CUDA 12.4，可以换 CUDA 12.1 wheels：

```bash
TORCH_INDEX=cu121 ENV_NAME=Egocross-cu121 bash scripts/setup_environment.sh
conda activate Egocross-cu121
```

如果只想做数据处理/语法检查，没有 GPU：

```bash
TORCH_INDEX=cpu ENV_NAME=Egocross-cpu bash scripts/setup_environment.sh
conda activate Egocross-cpu
```

## Why Not Use The Old Export

旧 `environment.yml` 像是从已有环境完整导出的 lock 文件，问题包括：

- 混有 `nvidia-*-cu12` 和 `nvidia-*-cu13` 两套 CUDA runtime。
- 固定了非常多与当前任务无关的包。
- `transformers==5.2.0` 风险偏高，且 baseline README 需要的是 Qwen3-VL 支持，不需要直接跳到 5.x。
- README 里的 `pip install transformers>=4.57.0 qwen-vl-utils` 如果不加引号，shell 可能把 `>` 当重定向。

现在的安装逻辑更接近官方 baseline：

```bash
python -m pip install -e LlamaFactory-main
python -m pip install -r LlamaFactory-main/requirements/metrics.txt
python -m pip install "transformers>=4.57.1,<5.0.0" qwen-vl-utils
```

本地 `LlamaFactory-main/pyproject.toml` 没有定义 README 里的 `[torch,metrics,qwen]` extras，所以安装脚本改成显式安装对应依赖，避免 pip 只给 warning 但没装全。

## Verify

```bash
python - <<'PY'
import torch, transformers, peft
import qwen_vl_utils
import llamafactory
print(torch.__version__, torch.cuda.is_available())
print(transformers.__version__)
print(peft.__version__)
PY
```

当前交互节点的 `nvidia-smi` 报告无法连接 NVIDIA driver；这通常是登录/CPU 节点现象。训练和推理要到有 GPU driver 的节点上跑。

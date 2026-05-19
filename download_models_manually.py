import os
from pathlib import Path
from huggingface_hub import snapshot_download

# 必须在导入或执行下载逻辑前设置环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
LOCAL_DIR = Path("/share/home/group5/workspace_egocross/models/Qwen/Qwen3-VL-4B-Instruct")

# 确保目录存在
LOCAL_DIR.mkdir(parents=True, exist_ok=True)

print(f"正在从镜像站下载至: {LOCAL_DIR}...")

try:
    snapshot_download(
        repo_id=MODEL_ID,
        repo_type="model",
        local_dir=str(LOCAL_DIR),
        local_dir_use_symlinks=False, # 重点：在服务器集群上建议设为 False，避免软连接失效
        resume_download=True,         # 断点续传，防止大文件下载中断
        token=None,                   
        max_workers=8                 # 保持你的 8 线程加速
    )
    print(f"\n下载成功！模型已存至: {LOCAL_DIR}")
except Exception as e:
    print(f"\n下载失败，错误详情:\n{e}")
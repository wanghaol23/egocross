# RAG Utilities

这个目录原来是嵌套的 `workspace_egocross/` 子工作区，现在已经整理并重命名为
`rag_utlis/`。

它只保留当前主仓库里 RAG 相关会复用的轻量内容：

- `egocross_candidate_ranking.py`
- `cache/`
- `docs/`
- `scripts/`
- `inference/`
- `data/support/` 里的 RAG 相关 JSON
- `EgoCross_SFT_qwen3vl4b/` 里的轻量配置和 sweep 脚本

已经移除的冗余内容包括：

- 重复的 `models/`
- 重复的 `output/`
- 重复的 `EgoCross_test/`
- 重复的 `LlamaFactory-main/`
- 历史结果目录和大体积帧图像

当前根仓库里的 `yesno_expert_training_rag/` 会从这里读取：

- `cache/question_types_support.json`
- `cache/visual_notes_train_all.json`
- `cache/visual_notes_test_all.json`
- `cache/industry_memory_support/industry_memory.json`
- `cache/industry_memory_test/industry_memory.json`
- `egocross_candidate_ranking.py`

如果你要先读文档，建议顺序是：

1. `docs/README.md`
2. `docs/codebase_overview.md`
3. `docs/usage.md`

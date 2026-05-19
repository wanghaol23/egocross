# EgoCross Workspace Docs

这个目录现在只保留三个主入口，旧文档都放在 `archive/` 里。

## 推荐阅读顺序

1. `codebase_overview.md`
   - 整体代码结构
   - 数据、模型、缓存、输出目录分别是什么
   - 哪些代码是当前主线，哪些是历史实验

2. `paper_related_code.md`
   - 当前和论文最密切相关的代码
   - 重点解释 letter-output data augmentation 和 constrained letter-logit inference
   - 对应论文中应描述的模块

3. `usage.md`
   - 从生成缓存、生成增强训练数据、训练、推理到 sweep 的命令
   - 默认从工作区根目录运行

## Archive

`archive/` 保存历史文档：

- candidate ranking 设计
- 早期 commands
- environment 配置记录
- industry memory 单独说明
- 旧 progress
- type-aware letter-logit 长报告
- 旧 workspace map

这些文件没有删除，只是不作为当前主入口。

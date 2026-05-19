# Industry Scene Memory

这个模块针对 ENIGMA/industry 场景做弱增强，不替代原始帧，也不使用 test 标签。

## 设计

`scripts/build_industry_memory.py` 会把 industry 样本解析成结构化缓存：

- `industry_object_ontology.json`: 从 support 问题和选项抽出的对象词表与合并规则。
- `industry_scene_atlas.json`: 按 `ENIGMA/<scene_id>` 聚合的稳定对象和典型区域。
- `industry_counting_memory.json`: counting 样本的可见类别、可能类别、support gold count 校准。
- `industry_contact_memory.json`: spatial/timestamp/next-interaction 相关的手-物体接触证据。
- `industry_memory.json`: 训练和推理实际读取的合并缓存。

模型生成 memory 时只看 `frames + question`，不看选项，不生成答案解释。support 的 gold answer 只用于 counting 样本的规则校准。

## 训练

训练时设置：

```bash
INDUSTRY_MEMORY_CACHE=cache/industry_memory_support/industry_memory.json
```

只有 `dataset=ENIGMA` 或 `industry` 的样本会使用 memory。prompt 会额外加入：

```text
Industry scene/task memory, which may be noisy and support-derived:
...
Use this memory only as weak auxiliary evidence.
Prefer the current video frames when there is a conflict.
```

ranking loss 不变，仍然是 candidate average-logprob 的 listwise CE + pairwise loss。

## 推理

推理时可以给 test 生成无标签 memory：

```bash
CUDA_VISIBLE_DEVICES=4 INDMEM_MAX_FRAMES=16 \
bash scripts/build_industry_memory.sh \
  models/Qwen/Qwen3-VL-4B-Instruct \
  EgoCross_test/test.json \
  cache/industry_memory_test
```

然后推理时读取：

```bash
INDUSTRY_MEMORY_CACHE=cache/industry_memory_test/industry_memory.json
```

counting 弱 prior 默认关闭。需要开启时设置：

```bash
INDUSTRY_COUNT_PRIOR_WEIGHT=0.03
```

这个 prior 只对 `question_type=counting` 生效，根据 memory 里的 clear/possible categories 估一个 count，对离 estimated count 更远的数字选项扣很小的分。

## 推荐顺序

1. 先只生成 support memory，并训练 industry LoRA。
2. 推理时生成 test memory，但不要把 test memory 放进训练。
3. 先用 `INDUSTRY_COUNT_PRIOR_WEIGHT=0` 跑一版。
4. 再试 `0.02`、`0.03`、`0.05`，只看 industry details 是否改善 counting 题。

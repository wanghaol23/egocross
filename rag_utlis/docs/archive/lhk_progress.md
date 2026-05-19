## TTA frame sampling and voting inference

### 方法原理

EgoCross 的测试样本是一段第一视角视频抽帧加四选一问题。原来的推理脚本对每题只做一次均匀采样，所以答案会受采样位置影响：如果关键证据刚好没被采到，模型容易误判。

新增的 TTA 方法不改变训练数据、不引入外部模型，也不人工查看 hidden-test 答案；它只在同一个测试样本内部用多种自动帧采样策略重复推理，然后对 A/B/C/D 做投票。默认策略包括：

- `uniform`：覆盖全视频的均匀采样。
- `early`：偏向前 70% 时间段，适合证据出现在开头的题。
- `late`：偏向后 70% 时间段，适合动作结果、预测类题。
- `first_middle_last`：只看首帧、中帧、末帧，提供低成本的全局时序视角。

可选 `TTA_WINDOWS=N` 会额外把视频切成 N 个时间窗口，每个窗口各自均匀采样并推理。最后用 majority vote 选答案；如果票数打平，按策略执行顺序选择第一个并列答案，因此默认会优先保留 `uniform` 结果。

### 代码功能

新增文件：

- `inference/inference_tta_vote.py`：核心 TTA 推理逻辑。负责加载 Qwen3-VL/LoRA 模型、修正测试图片路径、构造多组帧采样、逐组推理、抽取 A/B/C/D、投票并保存提交格式 JSON。
- `inference/inference_tta_vote.sh`：shell wrapper，保持和现有 `inference_baselora.sh` 类似的调用方式。

输出文件仍是比赛提交需要的 list JSON，每条包含：

```json
{
  "id": 1,
  "question_id": "...",
  "dataset": "CholecTrack20",
  "answer": "A"
}
```

如果设置 `TTA_SAVE_DETAILS=1`，会额外生成 `输出文件名.details.json`，记录每个策略的原始输出、单票答案和错误信息，方便分析稳定性。

### 用法

默认使用 `output/sweep_all_cot/epoch_10` 模型、官方 `EgoCross_test/test.json`，输出到 `predictions_tta_vote.json`：

```bash
bash inference/inference_tta_vote.sh
```

指定模型和输出：

```bash
bash inference/inference_tta_vote.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/sweep_all_cot_predictions/predictions_cot_epoch_10_tta.json
```

快速 smoke test，只跑前 5 条并保存投票细节：

```bash
MAX_SAMPLES=5 TTA_SAVE_DETAILS=1 bash inference/inference_tta_vote.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_smoke.json
```

更强但更慢的 sliding window TTA：

```bash
TTA_WINDOWS=3 TTA_STRATEGIES="uniform,early,late,middle,first_middle_last" bash inference/inference_tta_vote.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_windows3.json
```

常用参数：

- `MAX_FRAMES`：每个采样策略最多送入模型的帧数，默认 24。
- `MAX_NEW_TOKENS`：每次生成长度，默认 1024，CoT 模型可保留较大值；只输出字母的模型可设为 8 或 16。
- `MAX_SAMPLES`：调试时限制样本数，默认 0 表示全部 957 条。
- `TTA_STRATEGIES`：逗号分隔的采样策略。
- `TTA_WINDOWS`：额外滑窗数量，默认 0。
- `TTA_SAVE_DETAILS`：设为 1 时保存每个策略的明细。

## Temporal TTA + logprob fusion main line

### 方法原理

`inference_tta_vote.py` 是第一版，仍然依赖模型生成文本后抽取 A/B/C/D。新增的主线版本 `inference/inference_tta_logprob.py` 不再只看生成结果，而是直接读取模型在下一 token 上对 A/B/C/D 的 logprob，再把多路视频证据做加权融合。

该版本保持 Source-limited 友好：只使用官方帧、官方问题、同一个 Qwen3-VL 模型，不引入 YOLO/DETR/光流网络等外部视觉模型。Temporal grounding 用传统帧差实现：

- `global` route：全局均匀采样，保留整体上下文。
- `motion` route：计算相邻帧灰度差，选变化最大的时间窗口密集采样。
- `type` route：根据 `primary_category` 路由；Prediction 偏后段，Localization/Counting 保留更完整时间上下文。
- `crop` route：对细节敏感题或 surgery/industry 自动加中心 crop，让模型更关注器械、小零件、局部空间关系。

每个 route 单独得到四个分数：

```text
logP(A), logP(B), logP(C), logP(D)
```

然后按题型权重融合。默认权重：

- Identification: global 0.40, motion 0.15, type 0.25, crop 0.20
- Localization: global 0.25, motion 0.15, type 0.35, crop 0.25
- Prediction: global 0.25, motion 0.25, type 0.40, crop 0.10
- Counting: global 0.20, motion 0.25, type 0.35, crop 0.20

此外新增 option-order TTA：同一组选项会用多个显示顺序重复打分，例如 `ABCD,BADC,CDAB,DCBA`。模型看到的是重排后的 A/B/C/D，但脚本会把分数映射回原始选项标签再平均。这样可以减少模型偏好某个选项位置（例如总偏 A 或 C）带来的误差。

### 代码功能

新增文件：

- `inference/inference_tta_logprob.py`：主线推理。功能包括路径修正、问题类型识别、帧差 motion window、题型 prompt、center crop route、A/B/C/D next-token logprob、route 加权融合、断点续跑。
- `inference/inference_tta_logprob.sh`：shell wrapper，调用方式和旧推理脚本一致。

`EgoCross_test/test.json` 本身不带最终提交用的 `question_id`，脚本会优先从 `final_perdictions.json` / `predictions.json` 中按 `id` 补齐，避免输出只有数字 id 的半成品提交。

### 用法

快速 smoke test：

```bash
MAX_SAMPLES=5 LOGPROB_SAVE_DETAILS=1 bash inference/inference_tta_logprob.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_smoke.json
```

全量推理：

```bash
bash inference/inference_tta_logprob.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_epoch10.json
```

关闭 crop 以节省算力：

```bash
CROP_MODE=off bash inference/inference_tta_logprob.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_nocrop.json
```

开启选项顺序重排 TTA：

```bash
OPTION_TTA=1 LOGPROB_SAVE_DETAILS=1 bash inference/inference_tta_logprob.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_option_tta.json
```

自定义重排顺序：

```bash
OPTION_TTA_PERMS="ABCD,BADC,CDAB,DCBA" bash inference/inference_tta_logprob.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_option_tta_custom.json
```

自定义 route 权重：

```bash
ROUTE_WEIGHTS_JSON='{"prediction":{"global":0.20,"motion":0.30,"type":0.45,"crop":0.05}}' \
bash inference/inference_tta_logprob.sh \
  /share/home/group5/workspace_egocross/output/sweep_all_cot/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_pred_weight.json
```

常用参数：

- `GLOBAL_FRAMES`：全局均匀采样帧数，默认 32。
- `TYPE_FRAMES`：题型 route 帧数，默认 24。
- `MOTION_FRAMES`：每个 motion window 的密集采样帧数，默认 16。
- `MOTION_WINDOWS`：帧差选出的高变化窗口数，默认 2。
- `CROP_FRAMES`：crop route 帧数，默认 8。
- `CROP_MODE`：`auto`、`off`、`center`，默认 `auto`。
- `OPTION_TTA`：设为 1 时启用默认选项重排 TTA。
- `OPTION_TTA_PERMS`：逗号分隔的选项旧标签显示顺序，默认关闭时为 `ABCD`，开启时为 `ABCD,BADC,CDAB,DCBA`。
- `LOGPROB_SAVE_DETAILS`：设为 1 时保存每个 route 的分数和预测。
- `ROUTE_WEIGHTS_JSON`：JSON 字符串，用于覆盖默认融合权重。

### 为什么暂时不做 contrastive reranker

Contrastive reranker 的思路是合法且有研究价值的，但当前阶段不是最优先：

- 需要从 Qwen3-VL hidden states 做 pooling，并额外训练 projection head / temperature，工程复杂度明显高于 TTA。
- 官方 support 只有 80 条，每域 20 条，projection head 和 LoRA 都容易在 leave-one-out 之外过拟合。
- Counting、Localization、Prediction 很多题依赖视觉计数、空间关系和时间顺序，双塔 cosine similarity 不一定比生成式 logprob 更可靠。

因此当前最稳方案是：

```text
Qwen3-VL logprob
+ temporal / motion / category / crop TTA
+ option-order TTA
+ sweep prediction ensemble
```

Contrastive reranker 可以作为后续实验分支；如果要做，建议先冻结 Qwen3-VL，只训练小 projection head，并用 support leave-one-domain-out 证明有效后再接入最终融合。

## Domain-routed non-CoT TTA/logprob inference

### 使用场景

如果暂时不想用 CoT 模型，而是想用四个非 CoT domain-specific merged models，可以使用新增的 domain-routing 版本。它仍然使用最新推理方式：

```text
temporal / motion / category / crop TTA
+ option-order TTA
+ A/B/C/D logprob fusion
```

区别是模型按 `dataset` 自动切换：

- `EgoPet` -> `animal`
- `ENIGMA` -> `industry`
- `ExtrameSportFPV` -> `xsports`
- `CholecTrack20` / `EgoSurgery` -> `surgery`

默认模型根目录：

```text
/share/home/group5/workspace_egocross/output/sweep/epoch_10
```

该目录下必须有：

```text
animal/
industry/
surgery/
xsports/
```

### 新增代码

- `inference/inference_tta_logprob_domain.py`
- `inference/inference_tta_logprob_domain.sh`

### 推荐命令

先跑 smoke test：

```bash
CUDA_VISIBLE_DEVICES=5 MAX_SAMPLES=5 OPTION_TTA=1 LOGPROB_SAVE_DETAILS=1 \
bash inference/inference_tta_logprob_domain.sh \
  /share/home/group5/workspace_egocross/output/sweep/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_domain_epoch10_smoke.json
```

全量推理：

```bash
CUDA_VISIBLE_DEVICES=5 OPTION_TTA=1 LOGPROB_SAVE_DETAILS=1 \
bash inference/inference_tta_logprob_domain.sh \
  /share/home/group5/workspace_egocross/output/sweep/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_domain_epoch10.json
```

换 epoch 只需要改第一个参数：

```bash
/share/home/group5/workspace_egocross/output/sweep/epoch_7
/share/home/group5/workspace_egocross/output/sweep/epoch_15
```

注意：这个脚本一次只加载当前 domain 的模型，遇到下一个 domain 时会释放旧模型再加载新模型。如果 test.json 是按 dataset 分块排列，切换次数很少；如果样本交错很多，推理会慢一些。

## Prediction ensemble enhancement line

### 方法原理

已有的 `sweep_predictions/`、`sweep_all_predictions/`、`sweep_all_cot_predictions/` 里保存了不同 epoch、不同训练方式的预测。它们对很多题并不一致，因此可以把它们当作多个合法的同源模型视角，用 majority vote 或 weighted vote 融合。

该增强线是纯后处理：不读取 hidden label，不训练新模型，不引入外部数据，只融合已有预测 JSON。

### 代码功能

新增文件：

- `scripts/ensemble_predictions.py`：读取多个预测 JSON，过滤空答案，按 `id` 对 A/B/C/D 投票，按官方 test 顺序输出提交 JSON。支持文件权重和明细保存。

融合脚本同样会优先从 `final_perdictions.json` 补真实 `question_id`，然后再从输入预测文件中兜底读取。

### 用法

默认融合所有 sweep 预测和 `predictions_tta*.json`：

```bash
python scripts/ensemble_predictions.py \
  -o /share/home/group5/workspace_egocross/predictions_ensemble_default.json
```

只融合指定文件：

```bash
python scripts/ensemble_predictions.py \
  sweep_predictions/predictions_epoch_10.json \
  sweep_all_cot_predictions/predictions_cot_epoch_10.json \
  predictions_tta_logprob_epoch10.json \
  -o predictions_ensemble_selected.json \
  --save-details
```

给 CoT 和 TTA 结果更高权重：

```bash
ENSEMBLE_WEIGHTS_JSON='{"sweep_all_cot":1.2,"predictions_tta_logprob":1.5}' \
python scripts/ensemble_predictions.py \
  -o predictions_ensemble_weighted.json \
  --save-details
```

推荐实验顺序：

1. 用 `MAX_SAMPLES=5` 跑通 `inference_tta_logprob.sh`。
2. 对 `epoch_10` 或当前最好的模型跑全量 logprob TTA。
3. 用 `ensemble_predictions.py` 融合已有 sweep 结果和新的 logprob TTA 结果。
4. 如果时间足够，再分别测试 `CROP_MODE=off/auto`、`MOTION_WINDOWS=1/2/3`、不同 `ROUTE_WEIGHTS_JSON`。

## 后续优化方向

下面是当前方案之上的增量优化列表，按推荐优先级排列。原则：优先做不需要重新训练大模型、能直接复用现有预测文件或现有 TTA 结果的方向。

### 1. Category / dataset-specific ensemble

目标：让不同预测文件在不同 domain / question category 上使用不同权重，而不是全局一个权重。

原因：`sweep_predictions`、`sweep_all_predictions`、`sweep_all_cot_predictions` 的强项可能不同。例如 domain-specific 模型可能更适合 surgery / industry，CoT 模型可能更适合 prediction / localization。

建议改动：

- 扩展 `scripts/ensemble_predictions.py`。
- 读取 `EgoCross_test/test.json` 中的 `dataset`、`primary_category`。
- 支持类似下面的权重配置：

```json
{
  "sweep_all_cot": {
    "default": 1.2,
    "Prediction": 1.4,
    "Localization": 1.2
  },
  "sweep_predictions": {
    "default": 1.0,
    "CholecTrack20": 1.3,
    "EgoSurgery": 1.3
  },
  "predictions_tta_logprob": {
    "default": 1.5
  }
}
```

预期收益：低成本，直接改善 ensemble 的细粒度投票质量。

### 2. Hard-sample two-stage inference

目标：先用轻量配置跑全量，再只对不稳定样本开更重配置。

hard sample 判定标准：

- route 之间答案不一致。
- option-order TTA 多个排列答案不一致。
- final score 的 top1-top2 margin 很小。
- ensemble 投票打平或分歧大。

已新增工具：

- `scripts/find_hard_samples.py`：从 `*.details.json` 中筛出 hard sample id。
- `scripts/replace_predictions_by_id.py`：用 hard-sample 重跑结果替换 base prediction 中对应 id。
- `inference_tta_logprob.py` / `inference_tta_logprob_domain.py` 已支持 `ID_LIST=/path/to/hard_sample_ids.json`，只跑指定 id。

推荐流程：

Stage 1：先用轻量/普通配置得到 base prediction 和 details：

```bash
CUDA_VISIBLE_DEVICES=5 OPTION_TTA=1 LOGPROB_SAVE_DETAILS=1 \
bash inference/inference_tta_logprob_domain.sh \
  /share/home/group5/workspace_egocross/output/sweep/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_domain_epoch10.json
```

Stage 2：从 details 中找 hard samples：

```bash
python scripts/find_hard_samples.py \
  predictions_tta_logprob_domain_epoch10.json.details.json \
  -o hard_sample_ids_domain_epoch10.json \
  --report hard_sample_report_domain_epoch10.json \
  --margin-threshold 0.10
```

如果当前 details 里的 `final_scores` 出现四个选项几乎相等，`--margin-threshold` 会把大量样本都判成 hard。此时可先只看 route 分歧：

```bash
python scripts/find_hard_samples.py \
  predictions_tta_logprob_domain_epoch10.json.details.json \
  -o hard_sample_ids_domain_epoch10_disagree.json \
  --report hard_sample_report_domain_epoch10_disagree.json \
  --require-disagreement
```

默认不把 option-order TTA 的排列分歧单独作为 hard 条件；如果要启用，加 `--use-option-tta-disagreement`。

Stage 3：只对 hard samples 使用更强配置：

```bash
CUDA_VISIBLE_DEVICES=5 ID_LIST=hard_sample_ids_domain_epoch10.json \
MOTION_WINDOWS=3 GLOBAL_FRAMES=48 TYPE_FRAMES=32 CROP_MODE=center OPTION_TTA=1 LOGPROB_SAVE_DETAILS=1 \
bash inference/inference_tta_logprob_domain.sh \
  /share/home/group5/workspace_egocross/output/sweep/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_tta_logprob_domain_epoch10_hard_strong.json
```

Stage 4：把 hard-sample 强配置结果替换回 base prediction：

```bash
python scripts/replace_predictions_by_id.py \
  --base predictions_tta_logprob_domain_epoch10.json \
  --override predictions_tta_logprob_domain_epoch10_hard_strong.json \
  -o predictions_tta_logprob_domain_epoch10_twostage.json
```

之后可以把 `predictions_tta_logprob_domain_epoch10_twostage.json` 加入 `ensemble_predictions.py` 做最终融合。

预期收益：把 GPU 花在最可能出错的题上，避免全量重配置成本过高；如果普通配置几乎等于 `global_uniform`，二阶段流程比盲目全量 TTA 更有意义。

### 3. Support set route-weight calibration

目标：把当前经验权重变成 support set 上校准出来的权重。

推荐验证方式：

- leave-one-domain-out：用 3 个 domain 校准，在剩下 1 个 domain 上验证。
- 不看训练集 100% accuracy，避免误判过拟合。

建议搜索：

- `ROUTE_WEIGHTS_JSON`
- `MOTION_WINDOWS` in `{1, 2, 3}`
- `GLOBAL_FRAMES` in `{16, 32, 48}`
- `TYPE_FRAMES` in `{16, 24, 32}`
- `CROP_MODE` in `{off, auto, center}`
- `OPTION_TTA_PERMS` in `{ABCD, ABCD/BADC/CDAB/DCBA}`

建议改动：

- 新建 `scripts/calibrate_tta_weights.py`。
- 输入 support set `data/support/train.json`。
- 调用或复用 `inference_tta_logprob.py` 的打分逻辑。
- 输出最佳 `ROUTE_WEIGHTS_JSON` 和推荐采样参数。

预期收益：中等，但需要较多小规模实验。

### 4. Prompt style ablation

目标：不同题型使用不同 prompt 风格，进一步改善 logprob 质量。

建议新增参数：

- `PROMPT_STYLE=strict`
- `PROMPT_STYLE=temporal`
- `PROMPT_STYLE=spatial`
- `PROMPT_STYLE=counting`

可测试策略：

- Counting：强调 visible occurrences、avoid double-counting。
- Localization：强调 left/right/front/back/near/far。
- Prediction：强调 later frames、most likely next。
- Identification：强调 main objects/actions/scene context。

建议改动：

- 修改 `inference_tta_logprob.py` 的 `build_prompt()`。
- 允许 `PROMPT_STYLE=auto` 按 `primary_category` 自动选择。

预期收益：中低，但实现简单，适合和 support 校准一起做。

### 5. Prediction disagreement analysis

目标：在没有 hidden label 的情况下，分析哪些样本最不稳定，指导 TTA 和 ensemble。

建议新建：

- `scripts/analyze_prediction_disagreement.py`

功能：

- 统计多个 prediction JSON 在每个 id 上的分歧。
- 按 dataset / primary_category 汇总分歧率。
- 输出最不稳定的样本列表。
- 标记空答案、非法答案、ensemble 打平样本。

预期收益：不直接提分，但能让后续实验更有方向。

### 6. Lightweight support calibration layer

目标：不训练 Qwen3-VL，只用 support set 训练一个很小的校准层或做 grid search。

可用特征：

- 每个 route 的 A/B/C/D score。
- final score margin。
- route vote count。
- dataset one-hot。
- category one-hot。

可选方法：

- grid search route 权重。
- multinomial logistic regression。
- temperature scaling。

注意：support 只有 80 条，必须做 leave-one-domain-out 或 leave-k-out，不要用训练集 accuracy 判断效果。

预期收益：中等，风险低于 contrastive reranker。

### 7. Contrastive reranker as later branch

目标：作为后续研究分支，用 video+question embedding 和 option embedding 做 rerank。

当前不作为主线，原因：

- 需要训练 projection head / temperature。
- 80 条 support 太少，容易过拟合。
- Counting / Localization / Prediction 不一定适合双塔 cosine。

如果后续要做，建议最小版本：

- 冻结 Qwen3-VL。
- 只训练 projection head。
- 不开 LoRA。
- 用 leave-one-domain-out 验证有效后，再融合到最终 score。

融合形式：

```text
final_score(option)
= lambda * generative_logprob(option)
+ (1 - lambda) * contrastive_similarity(option)
```

建议 `lambda` 按题型设置：

- Identification: 0.65 - 0.75
- Prediction: 0.75 - 0.85
- Localization: 0.80 - 0.90
- Counting: 0.85 - 0.95

## Option-conditioned Yes/No ranking

### 当前已落地：inference-only 验证版

新增文件：

- `inference/inference_yesno_ranking.py`
- `inference/inference_yesno_ranking.sh`

这个版本先不训练 LoRA，而是验证 Yes/No ranking 的打分方式是否有用。每道题不再让模型直接输出 A/B/C/D，而是逐个选项判断：

```text
video + question + option A -> Yes / No
video + question + option B -> Yes / No
video + question + option C -> Yes / No
video + question + option D -> Yes / No
```

每个选项的 video score：

```text
score(option) = logP(Yes) - logP(No)
```

为了减少纯文本猜题偏置，默认加入 text-only prior correction：

```text
final_score(option) = video_score(option) - alpha * text_only_score(option)
```

默认 `alpha=0.5`。最终答案取四个 `final_score` 最大的选项。

### 为什么先做这个版本

这一步不需要重新训练，风险最低。它可以先验证：

- Yes/No token sequence logprob 是否稳定。
- text-only prior correction 是否能减少语言先验。
- 哪些题从 A/B/C/D 生成式答案切换到 option-conditioned ranking 后发生变化。

如果这个 inference-only 版本在 support 上没有信号，就不应该急着训练 Listwise LoRA，而应该先修 prompt、候选 token 或帧采样。

### Support smoke test

先用 non-CoT all-domain 模型跑 support 前 5 条：

```bash
CUDA_VISIBLE_DEVICES=0 MAX_SAMPLES=5 YESNO_SAVE_DETAILS=1 \
bash inference/inference_yesno_ranking.sh \
  /share/home/group5/workspace_egocross/output/sweep_all/epoch_10 \
  /share/home/group5/workspace_egocross/data/support/train.json \
  /share/home/group5/workspace_egocross/predictions_yesno_support_smoke.json
```

跑完整 support：

```bash
CUDA_VISIBLE_DEVICES=0 YESNO_SAVE_DETAILS=1 \
bash inference/inference_yesno_ranking.sh \
  /share/home/group5/workspace_egocross/output/sweep_all/epoch_10 \
  /share/home/group5/workspace_egocross/data/support/train.json \
  /share/home/group5/workspace_egocross/predictions_yesno_support_epoch10_alpha05.json
```

对比不同 alpha：

```bash
for a in 0.0 0.3 0.5 0.7; do
  CUDA_VISIBLE_DEVICES=0 YESNO_ALPHA=$a YESNO_SAVE_DETAILS=1 \
  bash inference/inference_yesno_ranking.sh \
    /share/home/group5/workspace_egocross/output/sweep_all/epoch_10 \
    /share/home/group5/workspace_egocross/data/support/train.json \
    /share/home/group5/workspace_egocross/predictions_yesno_support_epoch10_alpha${a}.json
done
```

### Test 推理

确认 support 上有信号后，再跑 test：

```bash
CUDA_VISIBLE_DEVICES=0 YESNO_ALPHA=0.5 YESNO_SAVE_DETAILS=1 \
bash inference/inference_yesno_ranking.sh \
  /share/home/group5/workspace_egocross/output/sweep_all/epoch_10 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_yesno_ranking_epoch10_alpha05.json
```

常用参数：

- `YESNO_MAX_FRAMES`：每题均匀抽帧数量，默认 16。
- `YESNO_ALPHA`：text-only prior correction 权重，默认 0.5。
- `YESNO_TEXT_PRIOR=0`：关闭 text-only correction。
- `YESNO_SAVE_DETAILS=1`：保存每个选项的 video/text/final 分数。
- `MAX_SAMPLES`：调试时限制样本数。
- `ID_LIST`：只跑 hard sample 列表。

### 下一步：Listwise LoRA

训练版已经新增为独立脚本：

- `scripts/train_yesno_listwise_lora.py`
- `scripts/train_yesno_listwise_lora.sh`

它不使用 LLaMA-Factory 的 SFT 入口，而是自定义 grouped loss。每条原始题保持四个选项为一组，同时优化：

```text
Loss = L_yesno + L_listwise
```

其中：

- `L_yesno`：每个 option 单独做 Yes/No 二分类。
- `L_listwise`：四个 `logP(Yes)-logP(No)` 分数做 cross entropy，让正确选项最高。

默认训练配置：

- shared LoRA，不先分 domain。
- rank=4。
- alpha=8。
- dropout=0.1。
- target_modules=q_proj,v_proj。
- learning_rate=1e-5。
- epochs=3。
- max_frames=8 or 16。

训练命令：

```bash
CUDA_VISIBLE_DEVICES=0 \
bash scripts/train_yesno_listwise_lora.sh \
  /share/home/group5/workspace_egocross/models/Qwen/Qwen3-VL-4B-Instruct \
  /share/home/group5/workspace_egocross/data/support/train.json \
  /share/home/group5/workspace_egocross/output/yesno_listwise_lora/epoch_3
```

更保守的 8 帧、3 epoch 默认版：

```bash
CUDA_VISIBLE_DEVICES=0 YESNO_MAX_FRAMES=8 YESNO_EPOCHS=3 YESNO_LR=1e-5 \
YESNO_LORA_RANK=4 YESNO_LORA_ALPHA=8 YESNO_LORA_DROPOUT=0.1 \
bash scripts/train_yesno_listwise_lora.sh
```

训练后用新 adapter 推理：

```bash
CUDA_VISIBLE_DEVICES=0 YESNO_ALPHA=0.5 YESNO_SAVE_DETAILS=1 \
bash inference/inference_yesno_ranking.sh \
  /share/home/group5/workspace_egocross/output/yesno_listwise_lora/epoch_3 \
  /share/home/group5/workspace_egocross/EgoCross_test/test.json \
  /share/home/group5/workspace_egocross/predictions_yesno_listwise_epoch3_alpha05.json
```

注意：这个训练脚本每题四个选项都要计算 Yes/No sequence logprob，速度会比普通 SFT 慢。建议先用 inference-only 和 support smoke test 确认分数方向没问题，再正式训练。

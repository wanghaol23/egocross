# Inference

推理入口集中在这里。默认输出都是比赛提交格式：

```json
{
  "id": 1,
  "question_id": "...",
  "dataset": "CholecTrack20",
  "answer": "A"
}
```

## Recommended

- `inference_candidate_ranking.py` / `.sh`：当前推荐主线，按题型 verbalize 四个候选答案并用平均 logprob 排序。

## Existing Strong Baselines

- `inference_tta_logprob_domain.py` / `.sh`：domain-routed TTA + next-token A/B/C/D logprob。
- `inference_tta_logprob.py` / `.sh`：single model TTA + A/B/C/D logprob。
- `inference_yesno_ranking.py` / `.sh`：逐选项 Yes/No ranking。

## Historical / Simple

- `inference_tta_vote.py` / `.sh`：多采样生成投票。
- `inference_simple_generate.py` / `.sh`：普通生成。
- `inference_baselora.sh`、`inference_sweep*.sh`：旧 baseline / sweep wrapper。

优先看 `.sh` 文件的顶部注释，里面列了可用环境变量。

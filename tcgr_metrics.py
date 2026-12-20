"""统一离线排名评估：Recall@K / NDCG@K / HR@K。

与训练/推理解耦，只接受 (score_matrix, target_index) 或者 (rank) 两种输入，
保证全库检索与采样候选两种口径用同一套实现。
"""
import json
from pathlib import Path

import numpy as np


def rank_of_target(scores: np.ndarray, target_col: np.ndarray, tie_break: bool = True) -> np.ndarray:
    """返回目标在候选中的 1-based 排名。

    scores: [N, C] 越大越相关；target_col: [N] 目标所在列。
    tie_break=True 时按“乐观”口径：同分时目标排最前（rank = 1 + #{score > target_score}）。
    """
    n = scores.shape[0]
    ranks = np.empty(n, dtype=np.int64)
    rows = np.arange(n)
    tgt = scores[rows, target_col]
    ranks = 1 + (scores > tgt[:, None]).sum(axis=1)
    if not tie_break:
        ranks += (scores == tgt[:, None]).sum(axis=1) - 1
    return ranks


def recall_at_k(scores, target_col, k):
    ranks = rank_of_target(scores, target_col)
    return float((ranks <= k).mean())


def ndcg_at_k(scores, target_col, k):
    ranks = rank_of_target(scores, target_col)
    gains = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
    return float(gains.mean())


def hr_at_k(scores, target_col, k):
    """单目标命中率，与 Recall@K 在本任务口径下等价（保留以便和旧日志 hr_at_10 对齐）。"""
    return recall_at_k(scores, target_col, k)


def evaluate_scores(scores, target_col, ks=(10, 50)) -> dict:
    out = {}
    ranks = rank_of_target(scores, target_col)
    out["n"] = int(len(ranks))
    out["median_rank"] = float(np.median(ranks))
    out["mrr"] = float((1.0 / ranks).mean())
    for k in ks:
        out[f"Recall@{k}"] = float((ranks <= k).mean())
        out[f"NDCG@{k}"] = float(np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
    out["HR@10"] = out.get("Recall@10", None)
    return out


def evaluate_sampled(scores, target_col, ks=(10, 50)) -> dict:
    """采样候选口径（1 正 + N 负）。scores 的列数即候选数。"""
    d = evaluate_scores(scores, target_col, ks)
    d["candidate_scope"] = f"sampled:{scores.shape[1]}"
    return d


def evaluate_full(scores, target_col, ks=(10, 50)) -> dict:
    d = evaluate_scores(scores, target_col, ks)
    d["candidate_scope"] = f"full:{scores.shape[1]}"
    return d


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
    return str(path)

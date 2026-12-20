"""统一离线排名评估与推理公共逻辑：全库精确检索 + 采样候选，均按 chunk 流式计算。

说明：
1. 本机所有 conda 环境都没有 faiss，原版 infer.py 依赖的外部二进制
   /workspace/faiss-based-ann/faiss_demo 也不存在 —— 因此改为进程内精确检索，
   归一化向量内积即余弦相似度，结果可复现、无近似误差。
2. 评估全部按 chunk 处理（默认 32 条用户/批），避免一次性编码
   N_users×1024 个负样把 3080Ti 仅剩的显存打爆。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import tcgr_config as C
from dataset import Corpus
from model import BaselineModel


def args_from_config(cfg: dict) -> argparse.Namespace:
    ns = argparse.Namespace()
    for k, v in C.BASELINE.items():
        setattr(ns, k, v)
    for k, v in cfg.items():
        setattr(ns, k, v)
    return ns


def build_model_from_args(corpus, args):
    model = BaselineModel(corpus.usernum, corpus.itemnum, corpus.feat_statistics,
                          corpus.feature_types, args)
    model.set_feature_tables(corpus.item_feature_tables())
    return model.to(args.device)


def load_checkpoint(ckpt_dir, data_dir, device="cuda"):
    ckpt_dir = Path(ckpt_dir)
    wt_path = ckpt_dir / "model.pt"
    if not wt_path.exists():
        pts = sorted(ckpt_dir.glob("*.pt"))
        if not pts:
            raise FileNotFoundError(f"{ckpt_dir} 下没有 *.pt")
        wt_path = pts[0]
    cfg_path = ckpt_dir / "config.json"
    cfg = C.load_config(cfg_path) if cfg_path.exists() else {}
    args = args_from_config(cfg)
    args.device = device
    corpus = Corpus(Path(data_dir), args)
    model = build_model_from_args(corpus, args)
    state = torch.load(wt_path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"权重与配置不匹配 missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")
    model.eval()
    return corpus, args, cfg, wt_path, model


def encode_queries(model, ds, device, batch_size=128):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=ds.collate_fn)
    q, tgt, keys = [], [], []
    model.eval()
    with torch.no_grad():
        for hist_ids, hist_types, hist_feats, target_ids, _, user_keys in loader:
            e = model.encode_history(hist_ids.to(device), hist_types.to(device), hist_feats)
            q.append(e.cpu().numpy().astype(np.float32))
            tgt.append(target_ids.numpy())
            keys.extend(user_keys)
    return np.concatenate(q, axis=0), np.concatenate(tgt, axis=0), keys


def score_all(q, item_emb, chunk=256):
    out = np.empty((q.shape[0], item_emb.shape[0]), dtype=np.float32)
    for s in range(0, q.shape[0], chunk):
        out[s:s + chunk] = q[s:s + chunk] @ item_emb.T
    return out


def ranks_from_scores(scores, target_col):
    rows = np.arange(scores.shape[0])
    tgt = scores[rows, target_col]
    return 1 + (scores > tgt[:, None]).sum(axis=1)


def metrics_from_ranks(ranks, scope, ks=(10, 50)):
    ranks = np.asarray(ranks)
    out = {"candidate_scope": scope, "n": int(len(ranks)),
           "median_rank": float(np.median(ranks)), "mrr": float((1.0 / ranks).mean())}
    for k in ks:
        out[f"Recall@{k}"] = float((ranks <= k).mean())
        out[f"NDCG@{k}"] = float(np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
    out["HR@10"] = out["Recall@10"]
    return out


@torch.no_grad()
def sampled_ranks(model, corpus, ds, num_neg, rng, device, chunk=32):
    """1 正 + num_neg 随机负（与训练同分布），返回每条用户的 1-based 排名。"""
    q, tgt, _ = encode_queries(model, ds, device, chunk)
    n = len(tgt)
    ranks = np.empty(n, dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sl = slice(s, e)
        idx = range(s, e)
        hist = np.stack([ds.samples[i]["hist_ids"] for i in idx])
        types = np.stack([ds.samples[i]["hist_types"] for i in idx])
        tt = tgt[sl]
        neg = corpus.sample_negatives(hist, types, tt, num_neg, rng)
        qe = torch.from_numpy(q[sl]).to(device)
        pos = F.normalize(model.encode_item_ids(torch.from_numpy(tt).to(device)), p=2, dim=-1)
        neg_e = model.encode_item_ids(torch.from_numpy(neg.reshape(-1)).to(device))
        neg_e = F.normalize(neg_e, p=2, dim=-1).view(len(tt), num_neg, -1)
        ps = (pos * qe).sum(-1, keepdim=True)
        ns = torch.bmm(neg_e, qe.unsqueeze(-1)).squeeze(-1)
        ranks[sl] = (1 + (ns > ps).sum(1)).cpu().numpy()
    return ranks


@torch.no_grad()
def full_ranks(model, corpus, ds, device, chunk=64, item_chunk=8192):
    """全库精确检索排名。返回 (ranks, n_items)。"""
    q, tgt, keys = encode_queries(model, ds, device, chunk)
    item_ids = torch.from_numpy(corpus.all_item_ids()).to(device)
    parts = []
    for s in range(0, len(item_ids), item_chunk):
        parts.append(F.normalize(model.encode_item_ids(item_ids[s:s + item_chunk]), p=2, dim=-1).cpu().numpy())
    item_emb = np.concatenate(parts, axis=0)
    n = q.shape[0]
    target_col = (tgt - 1).astype(np.int64)
    ranks = np.empty(n, dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sc = q[s:e] @ item_emb.T
        rows = np.arange(e - s)
        tt = sc[rows, target_col[s:e]]
        ranks[s:e] = 1 + (sc > tt[:, None]).sum(axis=1)
    return ranks, item_emb.shape[0]


def topk_ids(scores, k=10):
    idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    part = np.take_along_axis(scores, idx, axis=1)
    order = np.argsort(-part, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(part, order, axis=1)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
    return str(path)

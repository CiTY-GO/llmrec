"""统一离线排名评估入口。

用法：
  python eval_offline.py --ckpt-dir <run 目录或含 model.pt 的目录> [--split test] [--full 1]

口径说明：
- full   ：全部 item（默认 58734）作为候选，精确检索，Recall/NDCG@10/50
- sampled：1 正 + N 随机负（默认 1024），与训练负采样同分布
两种口径都写出，避免“只报采样口径”造成的虚高。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import tcgr_config as C
import tcgr_eval as E
import tcgr_metrics as M
from dataset import Corpus, MyDataset
from tcgr_paths import PathConfig


def main():
    ap = argparse.ArgumentParser(description="统一离线排名评估")
    ap.add_argument("--ckpt-dir", required=True, help="含 model.pt 与 config.json 的目录")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--split", default="test", choices=["valid", "test", "train"])
    ap.add_argument("--full", default=1, type=int, help="1=做全库检索评估")
    ap.add_argument("--num-negatives", default=None, type=int, help="采样口径负样本数")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="指标 json 输出路径")
    ap.add_argument("--topk", default=100, type=int, help="导出 top-K 预测的 K")
    args = ap.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"
    paths = PathConfig()
    data_dir = Path(args.data_dir) if args.data_dir else paths.train_data

    corpus, cfg_args, cfg, wt_path, model = E.load_checkpoint(args.ckpt_dir, data_dir, args.device)
    print(f"权重: {wt_path}")
    print("模型签名:", json.dumps(C.model_signature(cfg), ensure_ascii=False))

    ds = MyDataset(corpus, args.split)
    print(f"评估集 {args.split}: {len(ds)} 个用户")
    out = {
        "checkpoint": str(wt_path),
        "split": args.split,
        "num_users": int(len(ds)),
        "model_signature": C.model_signature(cfg),
        "split_report": corpus.leak_check,
        "candidate_scope": {},
    }

    ranks_full, n_items = E.full_ranks(model, corpus, ds, args.device, chunk=64)
    out["full"] = E.metrics_from_ranks(ranks_full, f"full:{n_items}")
    out["candidate_scope"]["full"] = n_items

    n_neg = args.num_negatives if args.num_negatives else cfg_args.num_negatives
    rng = np.random.default_rng(int(getattr(cfg_args, "seed", 2026)) + 99991)
    ranks_s = E.sampled_ranks(model, corpus, ds, n_neg, rng, args.device, chunk=32)
    out["sampled"] = E.metrics_from_ranks(ranks_s, f"sampled:{n_neg + 1}")
    out["candidate_scope"]["sampled"] = n_neg + 1

    # 导出 top-K 预测，方便人工抽查/对接下游
    q, tgt, keys = E.encode_queries(model, ds, args.device, cfg_args.batch_size)
    item_ids = torch.from_numpy(corpus.all_item_ids()).to(args.device)
    with torch.no_grad():
        item_emb = model.encode_all_items(item_ids).cpu().numpy()
    scores = E.score_all(q, item_emb)
    topk_idx, topk_score = E.topk_ids(scores, args.topk)
    out_path = Path(args.out) if args.out else Path(args.ckpt_dir) / f"eval_{args.split}.json"
    pred_path = Path(args.ckpt_dir) / f"predictions_{args.split}_top{args.topk}.jsonl"
    with open(pred_path, "w", encoding="utf-8") as f:
        for i, key in enumerate(keys):
            ids = [int(x) + 1 for x in topk_idx[i]]
            f.write(json.dumps({
                "user_key": key,
                "target_item_id": int(tgt[i]),
                "hit_at_10": bool(tgt[i] in ids[:10]),
                "topk_item_ids": ids,
                "topk_scores": [round(float(v), 6) for v in topk_score[i]],
                "target_rank": int(ranks_full[i]),
            }, ensure_ascii=False) + "\n")
    out["predictions_file"] = str(pred_path)
    M.save_json(out, out_path)
    print(json.dumps({k: out[k] for k in ("full", "sampled")}, ensure_ascii=False, indent=2))
    print(f"指标已写出: {out_path}")
    print(f"预测明细: {pred_path}")


if __name__ == "__main__":
    main()

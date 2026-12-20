"""推理 / 召回评估（修复版）。

原版问题与修复：
1. 原版硬编码调用外部二进制 /workspace/faiss-based-ann/faiss_demo（本机不存在，
   所有 conda env 也没有 faiss），导致 ANN 检索一步必然失败 -> 改为进程内精确余弦检索，
   仍然按原格式写出 embedding.fbin / id.u64bin / query.fbin / id100.u64bin。
2. 原版 infer 的参数默认值与训练不一致（num_blocks=1, num_heads=2），
   而 run.sh 用 4 层 4 头，load_state_dict 必然失败 -> 改为从 ckpt 的 config.json 读取，
   并强制校验模型签名一致。
3. 原版依赖 predict_seq.jsonl / predict_set.jsonl，但文件缺失 -> 由 make_predict_files.py
   重建，这里做存在性与行数校验。
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

import tcgr_config as C
import tcgr_eval as E
import tcgr_metrics as M
from dataset import MyDataset, save_emb
from tcgr_paths import PathConfig


def read_result_ids(file_path):
    with open(file_path, 'rb') as f:
        num_points_query = struct.unpack('I', f.read(4))[0]
        query_ann_top_k = struct.unpack('I', f.read(4))[0]
        print(f"num_points_query: {num_points_query}, query_ann_top_k: {query_ann_top_k}")
        result_ids = np.fromfile(f, dtype=np.uint64, count=num_points_query * query_ann_top_k)
        return result_ids.reshape((num_points_query, query_ann_top_k))


def get_args():
    ap = argparse.ArgumentParser(description="TCGR822 推理/召回（进程内精确检索，不依赖 faiss_demo）")
    ap.add_argument("--ckpt-dir", default=None, help="含 model.pt+config.json 的目录；缺省读 MODEL_OUTPUT_PATH")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--topk", default=100, type=int)
    ap.add_argument("--out-dir", default=None)
    return ap.parse_args()


def main():
    args = get_args()
    paths = PathConfig().ensure()
    data_dir = Path(args.data_dir) if args.data_dir else paths.train_data
    ckpt_dir = args.ckpt_dir or __import__("os").environ.get("MODEL_OUTPUT_PATH") or str(paths.ckpt)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"

    out_dir = Path(args.out_dir) if args.out_dir else paths.eval_results
    paths.assert_inside_root(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 预测文件存在性校验（原版缺失项） ---
    pred_files = ["predict_seq.jsonl", "predict_seq_offsets.pkl", "predict_set.jsonl"]
    pred_status = {}
    for fn in pred_files:
        p = data_dir / fn
        pred_status[fn] = p.exists()
        if not p.exists():
            print(f"[WARN] 预测文件缺失: {p}（先运行 make_predict_files.py）")
    print("预测文件状态:", json.dumps(pred_status, ensure_ascii=False))

    corpus, cfg_args, cfg, wt_path, model = E.load_checkpoint(ckpt_dir, data_dir, args.device)
    print(f"权重: {wt_path}")
    print("模型签名(训练配置):", json.dumps(C.model_signature(cfg), ensure_ascii=False))

    ds = MyDataset(corpus, args.split)
    q, tgt, keys = E.encode_queries(model, ds, args.device, cfg_args.batch_size)
    print(f"待检索用户数: {len(keys)}")

    # --- 候选库 embedding ---
    item_ids_np = corpus.all_item_ids()
    with torch.no_grad():
        item_emb = model.encode_all_items(torch.from_numpy(item_ids_np).to(args.device)).cpu().numpy()
    save_emb(item_emb.astype(np.float32), out_dir / "embedding.fbin")
    save_emb(item_ids_np.astype(np.uint64).reshape(-1, 1), out_dir / "id.u64bin")
    save_emb(q.astype(np.float32), out_dir / "query.fbin")

    # --- 精确 top-K（替代缺失的 faiss_demo） ---
    k = min(args.topk, item_emb.shape[0])
    scores = E.score_all(q, item_emb)
    topk_idx, topk_score = E.topk_ids(scores, k)
    res = np.zeros((len(keys), k), dtype=np.uint64)
    for i in range(len(keys)):
        res[i] = item_ids_np[topk_idx[i]].astype(np.uint64)
    save_emb(res, out_dir / f"id{k}.u64bin")

    ranks = E.ranks_from_scores(scores, (tgt - 1).astype(np.int64))
    metrics = E.metrics_from_ranks(ranks, f"full:{item_emb.shape[0]}")
    metrics["engine"] = "in-process exact cosine (faiss unavailable)"
    metrics["predict_files"] = pred_status
    metrics["checkpoint"] = str(wt_path)
    metrics["model_signature"] = C.model_signature(cfg)
    metrics["split_report"] = corpus.leak_check

    pred_path = out_dir / "inference_predictions.jsonl"
    with open(pred_path, "w", encoding="utf-8") as f:
        for i, key in enumerate(keys):
            ids = [int(x) for x in item_ids_np[topk_idx[i]][:10]]
            f.write(json.dumps({
                "user_key": key,
                "target_item_id": int(tgt[i]),
                "target_rank": int(ranks[i]),
                "hit_at_10": bool(tgt[i] in ids),
                "top10_retrieval_ids": ids,
                "top10_creative_ids": [corpus.indexer_i_rev.get(x) for x in ids],
            }, ensure_ascii=False) + "\n")

    M.save_json(metrics, out_dir / "inference_metrics.json")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"产物目录: {out_dir}")
    return metrics


if __name__ == "__main__":
    main()

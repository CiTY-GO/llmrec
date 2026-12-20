"""补齐缺失的预测文件。

原版 infer.py 依赖 predict_seq.jsonl / predict_seq_offsets.pkl / predict_set.jsonl，
但副本与原目录里都不存在（EVAL_RESULT_PATH 也是空的），所以推理链路根本跑不通。
本脚本用与训练完全一致的时间划分，从测试集重建这三个文件，并额外产出标注真值文件。

产出（默认写入 data-dir）：
- predict_seq.jsonl            每个待预测用户的历史记录（与 seq.jsonl 同格式）
- predict_seq_offsets.pkl      行偏移，供快速随机读取
- predict_set.jsonl            候选集合（creative_id / retrieval_id / features）
- predict_ground_truth.jsonl   每个用户的真实下一个 item（评测用）
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import tcgr_config as C
from dataset import Corpus
from tcgr_paths import PathConfig


def main():
    ap = argparse.ArgumentParser(description="重建 infer.py 所需的预测文件")
    C.add_common_args(ap)
    ap.add_argument("--out-dir", default=None, help="默认写到 data-dir")
    args = ap.parse_args()

    paths = PathConfig()
    data_dir = paths.train_data
    out_dir = Path(args.out_dir) if args.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = Corpus(data_dir, args)
    test = corpus.samples["test"]
    print(f"测试用户数: {len(test)}")
    print("时间划分:", json.dumps(corpus.leak_check, ensure_ascii=False))

    # ---- predict_seq.jsonl（历史记录，不含目标） ----
    seq_path = out_dir / "predict_seq.jsonl"
    offsets = []
    n_rec = 0
    with open(seq_path, "wb") as f:
        for s in test:
            key = s["user_key"]
            rec = corpus.records[key]
            items = [it for it in rec["items"] if it[3] < s["target_ts"]]
            user_token = rec["user_token"]
            user_id = user_token[0] if user_token else 0
            user_feat = user_token[1] if user_token else None
            rows = [[user_id, None, user_feat, None, None, items[0][3] if items else s["target_ts"]]]
            for it in items:
                rows.append([None, it[0], None, it[1], it[2], it[3]])
            line = (json.dumps(rows, ensure_ascii=False) + "\n").encode("utf-8")
            offsets.append(f.tell())
            f.write(line)
            n_rec += 1
    with open(out_dir / "predict_seq_offsets.pkl", "wb") as f:
        pickle.dump(offsets, f)
    print(f"写出 {seq_path} 行数={n_rec}")

    # ---- predict_set.jsonl（候选全集：所有 item re-id） ----
    set_path = out_dir / "predict_set.jsonl"
    n_cand = 0
    with open(set_path, "w", encoding="utf-8") as f:
        for reid in range(1, corpus.itemnum + 1):
            cid = corpus.indexer_i_rev.get(reid)
            feats = corpus.item_feat_dict.get(str(reid), {})
            f.write(json.dumps({"creative_id": cid, "retrieval_id": reid, "features": feats},
                               ensure_ascii=False) + "\n")
            n_cand += 1
    print(f"写出 {set_path} 候选数={n_cand}")

    # ---- 真值 ----
    gt_path = out_dir / "predict_ground_truth.jsonl"
    with open(gt_path, "w", encoding="utf-8") as f:
        for s in test:
            cid = corpus.indexer_i_rev.get(s["target_id"])
            f.write(json.dumps({"user_key": s["user_key"], "target_item_id": s["target_id"],
                                "target_creative_id": cid}, ensure_ascii=False) + "\n")
    print(f"写出 {gt_path} 行数={len(test)}")

    meta = {
        "n_users": len(test),
        "n_candidates": n_cand,
        "files": [str(seq_path), str(out_dir / "predict_seq_offsets.pkl"),
                  str(set_path), str(gt_path)],
        "split_report": corpus.leak_check,
    }
    with open(out_dir / "predict_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

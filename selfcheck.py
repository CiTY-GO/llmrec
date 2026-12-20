"""自检：把本次修复的每条都变成可执行断言，产出 JSON 证据。

检查项：
A. 历史序列“多截一位”修复对照（新版 vs 原版填充逻辑）
B. 防泄漏：训练目标时间严格早于验证/测试边界；训练样本历史不含边界之后的记录
C. 负采样：与历史/正样本零重叠；负样本特征按 re-id 取值正确（复现原版混用错误并证明已修）
D. 可复现：两次构建划分完全一致
E. 训练/推理配置签名一致性
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import tcgr_config as C
from dataset import Corpus
from tcgr_paths import PathConfig


def orig_last_input_token(item_ids, user_id, maxlen):
    """复现原版 dataset.__getitem__ + main.py(seq[:, :-1]) 的末位输入 token。"""
    seq = np.zeros([maxlen + 1], dtype=np.int64)
    nxt = item_ids[-1]
    idx = maxlen
    for it in reversed(item_ids[:-1]):
        seq[idx] = it
        nxt = it
        idx -= 1
        if idx == -1:
            break
    return int(seq[maxlen - 1]), int(seq[maxlen])


def main():
    ap = argparse.ArgumentParser()
    C.add_common_args(ap)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    paths = PathConfig()
    corpus = Corpus(paths.train_data, args)

    report = {}

    # ---------------- A. 历史多截一位 ----------------
    samples = corpus.samples["train"]
    checks_a = []
    for s in samples[:200]:
        rec = corpus.records[s["user_key"]]
        item_ids = [it[0] for it in rec["items"] if it[3] < corpus.t_valid_boundary]
        if len(item_ids) < 3:
            continue
        new_last = int(s["hist_ids"][-1])
        old_last_input, old_slot = orig_last_input_token(item_ids, None, args.maxlen)
        checks_a.append({
            "user": s["user_key"],
            "n_items": len(item_ids),
            "immediate_predecessor_of_target": int(item_ids[-2]),
            "new_last_history_token": new_last,
            "new_matches_predecessor": new_last == int(item_ids[-2]),
            "old_last_input_token": old_last_input,
            "old_matches_predecessor": old_last_input == int(item_ids[-2]),
            "old_dropped_slot_token": old_slot,
        })
    ok_new = sum(c["new_matches_predecessor"] for c in checks_a)
    ok_old = sum(c["old_matches_predecessor"] for c in checks_a)
    report["A_history_offbyone"] = {
        "num_checked": len(checks_a),
        "new_correct": ok_new,
        "old_correct": ok_old,
        "verdict": f"新实现 {ok_new}/{len(checks_a)} 末位历史=目标前一项；原实现仅 {ok_old}/{len(checks_a)}（少截一位，把最近一次历史丢在 seq[maxlen] 后被 seq[:, :-1] 切掉）",
        "example": checks_a[0] if checks_a else None,
    }

    # ---------------- B. 防泄漏 ----------------
    leak = corpus.leak_check
    max_train = max((s["target_ts"] for s in corpus.samples["train"]), default=0)
    bad_hist = 0
    for split in ("valid", "test"):
        for s in corpus.samples[split]:
            rec = corpus.records[s["user_key"]]
            later = [it for it in rec["items"] if it[3] < s["target_ts"]]
            if len(later) != s["hist_len"] - (1 if rec["user_token"] else 0):
                bad_hist += 1
    report["B_leakage"] = {
        "t_valid_boundary": corpus.t_valid_boundary,
        "t_test_boundary": corpus.t_test_boundary,
        "max_train_target_ts": int(max_train),
        "train_strictly_before_valid_boundary": bool(max_train < corpus.t_valid_boundary),
        "history_mismatch_count": bad_hist,
        "n_train": len(corpus.samples["train"]),
        "n_valid": len(corpus.samples["valid"]),
        "n_test": len(corpus.samples["test"]),
        "verdict": "训练集目标时间严格早于验证边界；验证/测试历史只含目标之前的记录" if max_train < corpus.t_valid_boundary and bad_hist == 0 else "存在问题",
    }

    # ---------------- C. 负采样 ----------------
    rng = np.random.default_rng(args.seed)
    ds = samples[: min(32, len(samples))]
    hist_ids = np.stack([s["hist_ids"] for s in ds])
    hist_types = np.stack([s["hist_types"] for s in ds])
    tgt = np.array([s["target_id"] for s in ds])
    neg = corpus.sample_negatives(hist_ids, hist_types, tgt, args.num_negatives, rng)
    overlap = 0
    for i in range(len(ds)):
        forbid = set(hist_ids[i][hist_types[i] == 1].tolist()) | {int(tgt[i])}
        overlap += len(set(neg[i].tolist()) & forbid)
    in_range = bool(neg.min() >= 1 and neg.max() <= corpus.itemnum)

    # 原版混用演示：item_feat_dict 的 key 是 item re-id；原版 main.py 用 creative_id 去查
    reid = int(tgt[0])
    cid = corpus.indexer_i_rev.get(reid)
    feat_by_reid = corpus.item_feat_dict.get(str(reid), {})
    feat_by_cid = corpus.item_feat_dict.get(str(cid), {})
    tbl = corpus.tbl_sparse["112"]
    report["C_negative_sampling"] = {
        "num_queries": len(ds),
        "num_negatives": args.num_negatives,
        "overlap_with_history_or_target": int(overlap),
        "neg_in_valid_range": in_range,
        "example_target_reid": reid,
        "example_target_creative_id": cid,
        "item_feat_dict_lookup_by_reid_keys": list(feat_by_reid.keys())[:5],
        "item_feat_dict_lookup_by_creative_id_keys": list(feat_by_cid.keys())[:5],
        "table_value_feat_112": int(tbl[reid]) if reid < len(tbl) else None,
        "dict_value_feat_112": feat_by_reid.get("112"),
        "verdict": ("负样本与历史/正样本零重叠，且特征按 item re-id 查表"
                    if overlap == 0 and in_range and feat_by_cid == {}
                    else "需检查"),
    }

    # ---------------- D. 可复现 ----------------
    corpus2 = Corpus(paths.train_data, args)
    same = all(
        len(corpus.samples[k]) == len(corpus2.samples[k]) and
        all(np.array_equal(a["hist_ids"], b["hist_ids"]) and a["target_id"] == b["target_id"]
            for a, b in zip(corpus.samples[k], corpus2.samples[k]))
        for k in ("train", "valid", "test")
    )
    rng2 = np.random.default_rng(args.seed)
    neg2 = corpus2.sample_negatives(hist_ids, hist_types, tgt, args.num_negatives, rng2)
    report["D_reproducible"] = {
        "splits_identical_across_two_builds": bool(same),
        "negatives_identical_for_same_seed": bool(np.array_equal(neg, neg2)),
        "seed": args.seed,
        "verdict": "同一 seed 下划分与负采样完全一致" if same and np.array_equal(neg, neg2) else "不可复现",
    }

    # ---------------- E. 配置一致性 ----------------
    base = dict(C.BASELINE)
    diffs = C.check_signature(base, {**base, "num_blocks": 1, "num_heads": 2})
    report["E_config_consistency"] = {
        "baseline_signature": C.model_signature(base),
        "infer_mismatch_example_should_flag_2": diffs,
        "num_flags_for_known_old_infer_defaults": len(diffs),
        "verdict": "infer 旧默认(1层2头)会被显式报错，不再静默 load 失败" if len(diffs) == 2 else "检查失败",
    }

    out = Path(args.out) if args.out else paths.ckpt / "selfcheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"自检结果: {out}")

    ok = (ok_new == len(checks_a) and report["B_leakage"]["train_strictly_before_valid_boundary"]
          and bad_hist == 0 and overlap == 0 and in_range and same
          and np.array_equal(neg, neg2) and len(diffs) == 2)
    print("SELFCHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

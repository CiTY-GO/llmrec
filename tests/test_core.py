"""与数据无关的核心逻辑单元测试（不依赖数据集/权重，CI 里可直接跑）。

    python -m unittest discover -s tests -v

需要数据的端到端自检在仓库根目录的 selfcheck.py 里（历史截断、防泄漏、负采样、可复现）。
"""
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

import tcgr_config as C
import tcgr_eval as E
import tcgr_metrics as M
from tcgr_paths import PathConfig


class TestRankingMetrics(unittest.TestCase):
    def test_rank_of_target(self):
        # 3 个用户，候选 4 个；目标是第 0 列
        scores = np.array([
            [0.9, 0.1, 0.2, 0.3],   # 目标最高 -> rank 1
            [0.1, 0.9, 0.2, 0.3],   # 目标最低 -> rank 4
            [0.5, 0.5, 0.5, 0.5],   # 全并列 -> 同分按“乐观”口径 -> rank 1
        ], dtype=np.float32)
        ranks = M.rank_of_target(scores, np.zeros(3, dtype=np.int64))
        np.testing.assert_array_equal(ranks, [1, 4, 1])

    def test_recall_and_ndcg(self):
        scores = np.array([
            [0.9, 0.1, 0.2, 0.3],   # rank 1
            [0.1, 0.9, 0.2, 0.3],   # rank 4
        ], dtype=np.float32)
        col = np.zeros(2, dtype=np.int64)
        self.assertAlmostEqual(M.recall_at_k(scores, col, 1), 0.5)
        self.assertAlmostEqual(M.recall_at_k(scores, col, 5), 1.0)
        # 命中位置 1 的增益是 1/log2(2)=1；位置 4 超出 top1 记 0
        self.assertAlmostEqual(M.ndcg_at_k(scores, col, 1), 0.5)
        d = M.evaluate_scores(scores, col, ks=(1, 5))
        self.assertEqual(d["n"], 2)
        self.assertIn("HR@10", d)

    def test_metrics_from_ranks_monotonic(self):
        ranks = np.array([1, 2, 3, 50, 1000], dtype=np.int64)
        d10 = E.metrics_from_ranks(ranks, "synthetic", ks=(10, 50))
        # 命中 rank<=10 的是 1,2,3 三个 -> 3/5
        self.assertAlmostEqual(d10["Recall@10"], 3 / 5)
        # 命中 rank<=50 的再加一个 50 -> 4/5
        self.assertAlmostEqual(d10["Recall@50"], 4 / 5)
        # 候选集放大，Recall 不会变小
        self.assertLessEqual(d10["Recall@10"], d10["Recall@50"])
        self.assertAlmostEqual(d10["mrr"], float(np.mean(1.0 / ranks)))

    def test_topk_ids_sorted(self):
        rng = np.random.default_rng(0)
        scores = rng.random((4, 20)).astype(np.float32)
        idx, val = E.topk_ids(scores, k=5)
        self.assertEqual(idx.shape, (4, 5))
        for i in range(4):
            self.assertTrue(np.all(np.diff(val[i]) <= 1e-6))          # 分数降序
            np.testing.assert_allclose(scores[i, idx[i]], val[i])      # 下标与分数对得上


class TestConfigConsistency(unittest.TestCase):
    def test_baseline_is_4x4(self):
        self.assertEqual(C.BASELINE["num_blocks"], 4)
        self.assertEqual(C.BASELINE["num_heads"], 4)
        # hidden 必须能被 heads 整除
        self.assertEqual(C.BASELINE["hidden_units"] % C.BASELINE["num_heads"], 0)
        self.assertEqual(C.BASELINE["temperature"], 0.07)
        self.assertEqual(C.BASELINE["num_negatives"], 1024)
        self.assertEqual(C.BASELINE["use_rqvae"], 0)

    def test_check_signature_catches_old_infer_defaults(self):
        train = dict(C.BASELINE)
        wrong = dict(C.BASELINE, num_blocks=1, num_heads=2)   # 旧版 infer.py 的默认值
        diffs = C.check_signature(train, wrong)
        self.assertEqual(len(diffs), 2)
        self.assertTrue(any("num_blocks" in d for d in diffs))
        self.assertTrue(any("num_heads" in d for d in diffs))
        self.assertEqual(C.check_signature(train, dict(C.BASELINE)), [])

    def test_cli_defaults_match_baseline(self):
        import argparse
        ap = argparse.ArgumentParser()
        C.add_common_args(ap)
        ns = ap.parse_args([])
        for k in C.MODEL_KEYS:
            self.assertEqual(getattr(ns, k), C.BASELINE[k], f"CLI 默认值与 BASELINE 不一致: {k}")

    def test_dump_and_load_roundtrip(self):
        import argparse
        ap = argparse.ArgumentParser()
        C.add_common_args(ap)
        ns = ap.parse_args([])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            cfg = C.dump_config(ns, p)
            back = C.load_config(p)
            self.assertEqual(back["schema_version"], C.SCHEMA_VERSION)
            self.assertEqual(C.check_signature(cfg, back), [])


class TestPaths(unittest.TestCase):
    def test_inside_root(self):
        with tempfile.TemporaryDirectory() as d:
            pc = PathConfig(root=d)
            ok = Path(d) / "output" / "checkpoints"
            self.assertTrue(str(pc.assert_inside_root(ok)).startswith(str(Path(d).resolve())))

    def test_outside_root_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            pc = PathConfig(root=d)
            with self.assertRaises(RuntimeError):
                pc.assert_inside_root(Path(d).parent / "somewhere_else")

    def test_env_override(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            os.environ["TRAIN_DATA_PATH"] = d
            try:
                pc = PathConfig(root=d)
                self.assertEqual(str(pc.train_data), str(Path(d).resolve()))
            finally:
                os.environ.pop("TRAIN_DATA_PATH", None)


class TestMmEmbLoader(unittest.TestCase):
    """复现并守住一个真实踩过的坑：emb_81 的 pkl 里 key 是 JSON 字符串、value 是空数组。"""

    def test_parse_embedding_hidden_in_json_key(self):
        from dataset import load_mm_emb, SHAPE_DICT
        dim = SHAPE_DICT["81"]
        vec = [0.031 * i for i in range(dim)]
        with tempfile.TemporaryDirectory() as d:
            raw = {json.dumps({"anonymous_cid": 20001234567, "emb": vec}): np.array([], dtype=np.float32)}
            with open(Path(d) / f"emb_81_{dim}.pkl", "wb") as f:
                pickle.dump(raw, f)
            mm = load_mm_emb(Path(d), ["81"])
            table = mm["81"]
            self.assertIn(20001234567, table)
            self.assertIn("20001234567", table)          # int / str 两种 key 都能查到
            np.testing.assert_allclose(table[20001234567], np.array(vec, dtype=np.float32))

    def test_parse_normal_dict(self):
        from dataset import load_mm_emb, SHAPE_DICT
        dim = SHAPE_DICT["81"]
        with tempfile.TemporaryDirectory() as d:
            raw = {123: np.zeros(dim, dtype=np.float32)}
            with open(Path(d) / f"emb_81_{dim}.pkl", "wb") as f:
                pickle.dump(raw, f)
            mm = load_mm_emb(Path(d), ["81"])
            self.assertIn(123, mm["81"])
            self.assertEqual(mm["81"][123].shape, (dim,))

    def test_coerce_emb(self):
        from dataset import _coerce_emb
        self.assertEqual(_coerce_emb([1, 2, 3]).dtype, np.float32)
        self.assertIsNone(_coerce_emb("not-an-emb"))
        self.assertIsNone(_coerce_emb(3))
        arr = _coerce_emb(np.zeros(32, dtype=np.float64))
        self.assertEqual(arr.shape, (32,))
        self.assertEqual(arr.dtype, np.float32)


if __name__ == "__main__":
    unittest.main(verbosity=2)

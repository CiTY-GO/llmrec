"""数据管线（修复版）。

相对原版的关键修复：
1. 历史序列不再“多截一位”：模型输入的最后一位就是目标前一个真实交互。
2. 负采样/re-id 空间统一：item_feat_dict 的 key 是 item re-id（见 TencentGR_1k/README.md），
   所有 item 特征查询一律走 re-id，不再混用原始 creative_id。
3. 负采样排除用户自身历史与正样本，避免假负例。
4. 时间划分可复现、无随机：训练集严格早于验证/测试时间边界，杜绝未来信息泄漏。
5. 候选 item 特征改为向量化查表（build_feature_tables），既快又不会串号。
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
ITEM_SPARSE_IDS = ["100", "117", "111", "118", "101", "102", "119", "120",
                   "114", "112", "121", "115", "122", "116"]
USER_SPARSE_IDS = ["103", "104", "105", "109"]
USER_ARRAY_IDS = ["106", "107", "108", "110"]
ITEM_ARRAY_IDS = []
USER_CONTINUAL_IDS = []
ITEM_CONTINUAL_IDS = []


def save_emb(emb, save_path):
    """把矩阵存成 .fbin/.u64bin 格式（4 字节行数 + 4 字节列数 + 原始数据）。"""
    import struct
    num_points = emb.shape[0]
    num_dimensions = emb.shape[1]
    print(f'saving {save_path}')
    with open(Path(save_path), 'wb') as f:
        f.write(struct.pack('II', num_points, num_dimensions))
        emb.tofile(f)


def _coerce_emb(v):
    if isinstance(v, np.ndarray):
        return v.astype(np.float32, copy=False)
    if isinstance(v, list):
        return np.array(v, dtype=np.float32)
    return None


def _put(emb_dict, cid, arr):
    """同时登记 int / str 两种 key，避免后续按类型查不到。"""
    emb_dict[cid] = arr
    emb_dict[str(cid)] = arr


def load_mm_emb(mm_path, feat_ids):
    """加载多模态 emb。

    修复点：emb_81_32.pkl 的实际结构是 {json字符串: 空数组}，真实向量藏在 key 的 JSON 里
    （{"anonymous_cid": ..., "emb": [...]}）。原版直接 pickle.load 后按 creative_id 查，
    永远查不到 —— 也就是说原来的 --mm_emb_id 81 其实是“死特征”，只给模型加了一个常数偏置。
    这里兼容三种存法：正常 dict、json 文件行、key 内嵌 JSON。
    """
    mm_emb_dict = {}
    for feat_id in tqdm(feat_ids, desc='Loading mm_emb'):
        shape = SHAPE_DICT[feat_id]
        emb_dict = {}
        n_direct = n_from_key = n_skip = 0
        if feat_id != '81':
            try:
                base_path = Path(mm_path, f'emb_{feat_id}_{shape}')
                for json_file in base_path.glob('*.json'):
                    with open(json_file, 'r', encoding='utf-8') as file:
                        for line in file:
                            d = json.loads(line.strip())
                            arr = _coerce_emb(d['emb'])
                            if arr is not None and arr.shape[0] == shape:
                                _put(emb_dict, d['anonymous_cid'], arr)
                                n_direct += 1
            except Exception as e:
                print(f"transfer error: {e}")
        else:
            with open(Path(mm_path, f'emb_{feat_id}_{shape}.pkl'), 'rb') as f:
                raw = pickle.load(f)
            for k, v in raw.items():
                arr = _coerce_emb(v)
                if arr is not None and arr.shape[0] == shape:
                    _put(emb_dict, k, arr)
                    n_direct += 1
                    continue
                if isinstance(k, str) and k.lstrip().startswith('{'):
                    try:
                        rec = json.loads(k)
                        a = _coerce_emb(rec.get('emb'))
                        cid = rec.get('anonymous_cid')
                        if cid is not None and a is not None and a.shape[0] == shape:
                            _put(emb_dict, cid, a)
                            n_from_key += 1
                            continue
                    except Exception:
                        pass
                n_skip += 1
        mm_emb_dict[feat_id] = emb_dict
        n_items = len(set(k for k in emb_dict if isinstance(k, int)))
        print(f'Loaded #{feat_id} mm_emb: items={n_items} '
              f'(直读={n_direct}, 从key解析={n_from_key}, 跳过={n_skip})')
    return mm_emb_dict


class Corpus:
    """一次性加载数据 + 特征，供 train/valid/test 三个视图共享。"""

    def __init__(self, data_dir, args):
        self.data_dir = Path(data_dir)
        self.args = args
        self.maxlen = args.maxlen
        self.mm_emb_ids = list(args.mm_emb_id)
        self.use_rqvae = int(getattr(args, "use_rqvae", 0))
        self.zero_mm_emb = int(getattr(args, "zero_mm_emb", 0))

        with open(self.data_dir / 'indexer.pkl', 'rb') as ff:
            self.indexer = pickle.load(ff)
        self.itemnum = len(self.indexer['i'])
        self.usernum = len(self.indexer['u'])
        self.indexer_i_rev = {v: k for k, v in self.indexer['i'].items()}
        self.indexer_u_rev = {v: k for k, v in self.indexer['u'].items()}

        # item_feat_dict 的 key 是 item re-id 的字符串形式（README 明确说明）
        with open(self.data_dir / 'item_feat_dict.json', 'r') as f:
            self.item_feat_dict = json.load(f)
        self.mm_emb_dict = load_mm_emb(self.data_dir / 'creative_emb', self.mm_emb_ids)

        self.rqvae_table = None
        self._init_feat_info()
        if self.use_rqvae:
            self._inject_rqvae_features()

        self.records = self._load_records()
        self.feature_stats_report = self._build_feature_tables()
        self._build_splits()

    # ---------------------------------------------------------------- 特征定义
    def _init_feat_info(self):
        self.feature_types = {
            'user_sparse': list(USER_SPARSE_IDS),
            'item_sparse': list(ITEM_SPARSE_IDS),
            'item_array': list(ITEM_ARRAY_IDS),
            'user_array': list(USER_ARRAY_IDS),
            'item_emb': list(self.mm_emb_ids),
            'user_continual': list(USER_CONTINUAL_IDS),
            'item_continual': list(ITEM_CONTINUAL_IDS),
        }
        dv, fs = {}, {}
        for fid in self.feature_types['user_sparse'] + self.feature_types['item_sparse']:
            dv[fid] = 0
            fs[fid] = len(self.indexer['f'][fid])
        for fid in self.feature_types['item_array'] + self.feature_types['user_array']:
            dv[fid] = [0]
            fs[fid] = len(self.indexer['f'][fid])
        for fid in self.feature_types['user_continual'] + self.feature_types['item_continual']:
            dv[fid] = 0
        for fid in self.feature_types['item_emb']:
            dv[fid] = np.zeros(SHAPE_DICT[fid], dtype=np.float32)
        self.feature_default_value = dv
        self.feat_statistics = fs

    def _inject_rqvae_features(self):
        """可选：把 RQ-VAE 语义 ID 作为 item 稀疏特征接入（默认关闭）。"""
        from rqvae_semantic_id import load_semantic_ids, FEATURE_PREFIX
        self.rqvae_prefix = FEATURE_PREFIX
        sid_map, meta = load_semantic_ids(self.data_dir.parent / "rqvae", self.indexer_i_rev)
        n_cb = int(self.args.rqvae_codebooks)
        self.rqvae_table = np.zeros((self.itemnum + 1, n_cb), dtype=np.int64)
        cov = 0
        for reid, sids in sid_map.items():
            if 1 <= reid <= self.itemnum:
                self.rqvae_table[reid] = [s + 1 for s in sids[:n_cb]]
                cov += 1
        for j in range(n_cb):
            fid = f"{FEATURE_PREFIX}{j}"
            self.feature_types['item_sparse'].append(fid)
            self.feature_default_value[fid] = 0
            self.feat_statistics[fid] = int(self.args.rqvae_codebook_size) + 1
        print(f"[RQ-VAE] 已接入 {n_cb} 个语义 ID 特征, 覆盖 item={cov}/{self.itemnum}, meta={meta}")

    # ---------------------------------------------------------------- 原始序列
    def _load_records(self):
        """读取 seq.jsonl -> 每个用户 (user_token, item_tokens)。"""
        records = {}
        with open(self.data_dir / "seq.jsonl", "r") as f:
            for row, line in enumerate(tqdm(f, desc="Loading seq.jsonl")):
                seq = json.loads(line)
                user_token = None
                items = []
                for rec in seq:
                    u, i, user_feat, item_feat, action_type, ts = rec
                    if u and user_feat:
                        # 取时间上最靠后的 user profile（原版 insert(0) 多份只留最后一份）
                        user_token = (u, user_feat, 2)
                    if i and item_feat:
                        items.append((i, item_feat, action_type, ts))
                if not items:
                    continue
                key = f"u{row:05d}"
                records[key] = dict(user_token=user_token, items=items, raw_user=seq[0][0])
        return records

    def _build_feature_tables(self):
        """item -> 特征查表，彻底去掉按 creative_id 误查 item_feat_dict 的路径。"""
        n = self.itemnum + 1
        self.tbl_sparse = {k: np.zeros(n, dtype=np.int64) for k in self.feature_types['item_sparse']}
        self.tbl_array = {k: np.zeros((n, 1), dtype=np.int64) for k in self.feature_types['item_array']}
        self.tbl_continual = {k: np.zeros((n, 1), dtype=np.float32) for k in self.feature_types['item_continual']}
        self.tbl_emb = {k: np.zeros((n, SHAPE_DICT[k]), dtype=np.float32) for k in self.feature_types['item_emb']}

        out_of_range = {k: 0 for k in self.tbl_sparse}
        for reid_str, feats in self.item_feat_dict.items():
            reid = int(reid_str)
            if not (1 <= reid <= self.itemnum):
                continue
            for k in self.tbl_sparse:
                v = feats.get(k, 0)
                if isinstance(v, list):
                    v = v[0] if v else 0
                v = int(v) if v is not None else 0
                cap = self.feat_statistics[k]
                if v < 0 or v > cap:
                    out_of_range[k] += 1
                    v = 0
                self.tbl_sparse[k][reid] = v
            for k in self.tbl_array:
                v = feats.get(k, [0])
                if not isinstance(v, list):
                    v = [v]
                self.tbl_array[k][reid, 0] = int(v[0]) if v else 0
            for k in self.tbl_continual:
                v = feats.get(k, 0.0)
                self.tbl_continual[k][reid, 0] = float(v)
            for k in self.tbl_emb:
                emb = self._mm_lookup(k, reid)
                if emb is not None:
                    arr = np.asarray(emb, dtype=np.float32)
                    if arr.shape[0] == SHAPE_DICT[k]:
                        self.tbl_emb[k][reid] = arr
        if self.rqvae_table is not None:
            for j in range(self.rqvae_table.shape[1]):
                fid = f"{getattr(self, 'rqvae_prefix', '9')}{j}"
                self.tbl_sparse[fid] = self.rqvae_table[:, j].copy()
        cov = int((self.tbl_emb["81"].any(axis=1)).sum()) if "81" in self.tbl_emb else 0
        return {
            "items": self.itemnum,
            "users": self.usernum,
            "feature_rows": len(self.item_feat_dict),
            "mm_emb_81_covered_items": cov,
            "sparse_out_of_range": out_of_range,
        }

    # ---------------------------------------------------------------- 时间划分
    def _build_splits(self):
        args = self.args
        all_ts = np.array([it[3] for r in self.records.values() for it in r["items"]], dtype=np.int64)
        self.t_valid_boundary = int(np.quantile(all_ts, args.valid_time_quantile))
        self.t_test_boundary = int(np.quantile(all_ts, args.test_time_quantile))

        self.samples = {"train": [], "valid": [], "test": []}
        self.user_item_tokens = {}

        for key, rec in self.records.items():
            items = rec["items"]
            user_token = rec["user_token"]
            self.user_item_tokens[key] = [(it[0], it[1], 1) for it in items]

            train_items = [it for it in items if it[3] < self.t_valid_boundary]
            if len(train_items) >= 2:
                self.samples["train"].append(
                    self._make_sample(key, user_token, train_items[:-1], train_items[-1])
                )

            val_cand = [it for it in items if self.t_valid_boundary <= it[3] < self.t_test_boundary]
            if val_cand:
                hist = [it for it in items if it[3] < val_cand[0][3]]
                if hist:
                    self.samples["valid"].append(
                        self._make_sample(key, user_token, hist, val_cand[0], boundary="valid")
                    )

            test_cand = [it for it in items if it[3] >= self.t_test_boundary]
            if test_cand:
                hist = [it for it in items if it[3] < test_cand[0][3]]
                if hist:
                    self.samples["test"].append(
                        self._make_sample(key, user_token, hist, test_cand[0], boundary="test")
                    )

        # 防泄漏自检：训练样本时间必须严格早于验证/测试边界
        max_train_ts = max((s["target_ts"] for s in self.samples["train"]), default=0)
        min_val_ts = min((s["target_ts"] for s in self.samples["valid"]), default=10**18)
        min_test_ts = min((s["target_ts"] for s in self.samples["test"]), default=10**18)
        assert max_train_ts < self.t_valid_boundary, "训练样本越过验证时间边界"
        if self.samples["valid"]:
            assert min_val_ts >= self.t_valid_boundary
        if self.samples["test"]:
            assert min_test_ts >= self.t_test_boundary
        self.leak_check = {
            "valid_time_quantile": args.valid_time_quantile,
            "test_time_quantile": args.test_time_quantile,
            "t_valid_boundary": self.t_valid_boundary,
            "t_test_boundary": self.t_test_boundary,
            "max_train_target_ts": int(max_train_ts),
            "min_valid_target_ts": int(min_val_ts) if self.samples["valid"] else None,
            "min_test_target_ts": int(min_test_ts) if self.samples["test"] else None,
            "n_train": len(self.samples["train"]),
            "n_valid": len(self.samples["valid"]),
            "n_test": len(self.samples["test"]),
            "history_mode": "strictly_before_target",
        }

    def _make_sample(self, key, user_token, hist_items, target_item, boundary="train"):
        maxlen = self.maxlen
        toks = [(it[0], it[1], 1) for it in hist_items[-maxlen:]]
        if user_token is not None and len(toks) < maxlen:
            toks = [user_token] + toks
        pad = maxlen - len(toks)
        ids = np.zeros(maxlen, dtype=np.int64)
        types = np.zeros(maxlen, dtype=np.int64)
        feats = np.empty(maxlen, dtype=object)
        for j in range(pad):
            feats[j] = None
        for j, (tid, feat, typ) in enumerate(toks):
            pos = pad + j
            ids[pos] = tid
            types[pos] = typ
            feats[pos] = feat
        target_id = int(target_item[0])
        target_feat = target_item[1]
        return dict(
            user_key=key,
            hist_ids=ids,
            hist_types=types,
            hist_feats=feats,
            hist_len=int(len(toks)),
            target_id=target_id,
            target_feat=target_feat,
            target_ts=int(target_item[3]),
            boundary=boundary,
            _hist_filled=None,
            _target_filled=None,
        )

    # ---------------------------------------------------------------- 特征填充
    def _all_feat_ids(self):
        if not hasattr(self, "_all_ids_cache"):
            ids = []
            for v in self.feature_types.values():
                ids.extend(v)
            self._all_ids_cache = tuple(sorted(set(ids)))
        return self._all_ids_cache

    def fill_missing_feat(self, feat, item_id):
        if feat is None:
            feat = {}
        filled = dict(feat)
        all_ids = self._all_feat_ids()
        missing = [fid for fid in all_ids if fid not in filled]
        for fid in missing:
            filled[fid] = self.feature_default_value[fid]
        for fid in self.feature_types['item_emb']:
            if item_id != 0:
                emb = self._mm_lookup(fid, item_id)
                if isinstance(emb, np.ndarray):
                    filled[fid] = emb
        return filled

    def _mm_lookup(self, feat_id, item_reid):
        """多模态 emb 的 key 是原始 creative_id；兼容 int / str 两种存法。"""
        if self.zero_mm_emb:
            return None
        cid = self.indexer_i_rev.get(item_reid)
        if cid is None:
            return None
        table = self.mm_emb_dict[feat_id]
        if cid in table:
            return table[cid]
        s = str(cid)
        if s in table:
            return table[s]
        return None

    def target_feat(self, sample):
        if sample.get("_target_filled") is None:
            sample["_target_filled"] = self.fill_missing_feat(sample["target_feat"], sample["target_id"])
        return sample["_target_filled"]

    def hist_feat_list(self, sample):
        """历史 token 的特征字典；user token 用 item_id=0 走到同一套缺省填充。"""
        if sample.get("_hist_filled") is None:
            out = []
            for j in range(len(sample["hist_ids"])):
                if sample["hist_types"][j] == 2:
                    out.append(self.fill_missing_feat(sample["hist_feats"][j], 0))
                else:
                    out.append(self.fill_missing_feat(sample["hist_feats"][j], int(sample["hist_ids"][j])))
            sample["_hist_filled"] = out
        return sample["_hist_filled"]

    # ---------------------------------------------------------------- 负采样
    def sample_negatives(self, hist_ids_batch, hist_types_batch, target_ids, num_neg, rng):
        """在 re-id 空间[1, itemnum]均匀采样，排除用户自身 item 历史与正样本。"""
        hist_ids_batch = np.asarray(hist_ids_batch, dtype=np.int64)
        hist_types_batch = np.asarray(hist_types_batch, dtype=np.int64)
        target_ids = np.asarray(target_ids, dtype=np.int64)
        b = hist_ids_batch.shape[0]
        forbid = np.zeros((b, self.itemnum + 1), dtype=bool)
        rows = np.arange(b)[:, None]
        item_mask = (hist_types_batch == 1) & (hist_ids_batch > 0) & (hist_ids_batch <= self.itemnum)
        forbid[rows, np.where(item_mask, hist_ids_batch, 0)] = True
        forbid[np.arange(b), np.clip(target_ids, 1, self.itemnum)] = True
        forbid[:, 0] = True
        neg = rng.integers(1, self.itemnum + 1, size=(b, num_neg), dtype=np.int64)
        for _ in range(64):
            bad = forbid[rows, neg]
            n_bad = int(bad.sum())
            if n_bad == 0:
                break
            neg[bad] = rng.integers(1, self.itemnum + 1, size=n_bad, dtype=np.int64)
        else:
            raise RuntimeError("负采样排除失败，请检查 itemnum 与历史长度")
        return neg

    def item_feature_tables(self):
        return {
            "sparse": self.tbl_sparse,
            "array": self.tbl_array,
            "continual": self.tbl_continual,
            "emb": self.tbl_emb,
        }

    def all_item_ids(self):
        return np.arange(1, self.itemnum + 1, dtype=np.int64)


class MyDataset(torch.utils.data.Dataset):
    """统一数据集视图：split in {train, valid, test}。"""

    def __init__(self, corpus: Corpus, split: str):
        assert split in ("train", "valid", "test")
        self.corpus = corpus
        self.split = split
        self.samples = corpus.samples[split]
        self.maxlen = corpus.maxlen
        self.feature_types = corpus.feature_types
        self.feature_default_value = corpus.feature_default_value
        self.feat_statistics = corpus.feat_statistics
        self.itemnum = corpus.itemnum
        self.usernum = corpus.usernum
        self.indexer = corpus.indexer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (
            s["hist_ids"].astype(np.int64),
            s["hist_types"].astype(np.int64),
            self.corpus.hist_feat_list(s),
            np.int64(s["target_id"]),
            self.corpus.target_feat(s),
            s["user_key"],
        )

    @staticmethod
    def collate_fn(batch):
        hist_ids, hist_types, hist_feats, target_ids, target_feats, user_keys = zip(*batch)
        return (
            torch.from_numpy(np.stack(hist_ids)),
            torch.from_numpy(np.stack(hist_types)),
            list(hist_feats),
            torch.from_numpy(np.stack(target_ids)),
            list(target_feats),
            list(user_keys),
        )

# 04 · 基线代码走读：从 parquet 到排名

这一章跟着一条样本走完全程：它从哪来、怎么变成张量、在模型里被算了什么、
最后凭什么变成"第 2,192 名"这样的数字。读完你应该能画出这条链路而不翻代码。

先说明一件容易混的事：**仓库里有两套代码**。

| | 自研实现（本仓库 `main.py` / `model.py`） | 官方 `baseline_2025`（笔记里的实跑对象） |
|---|---|---|
| 物品编码 | `encode_item_ids()` 直接查定长表 | `feat2emb()` 逐样本查 dict（`model.py:227`） |
| 训练目标 | InfoNCE，1024 负样本，T=0.07 | 官方 BCEWithLogits + 官方负采样 |
| 评测指标 | Recall@K / NDCG@K（sampled + full） | HR@10 / NDCG@10 / Score，660,000 候选 |
| 数据 | TencentGR_1k | TencentGR-1M |

链路形状基本相同，差别在于"特征怎么查"。本章把两条都标出来，因为 `feat2emb` 的性能坑正好出在这个差别上。

## 1. 完整链路

```mermaid
graph TD
  A["seq.jsonl / parquet<br/>item_feat · indexer · creative_emb"] --> B["dataset.py: Corpus<br/>读原始记录 → 建特征查表 → 切分 → 造样本"]
  B --> C["MyDataset.__getitem__<br/>hist_ids · hist_types · hist_feats · target"]
  C --> D["特征 → 张量<br/>feat2emb（官方 model.py:227）<br/>或 表驱动 encode_item_ids（本仓库）"]
  D --> E["log2feats()<br/>item_emb 缩放 + 位置编码 + 因果掩码"]
  E --> F["N 层 Transformer<br/>取末位隐状态"]
  F --> G["L2 归一化 → 用户意图向量 q"]
  G --> H["打分：候选矩阵 V = encode_all_items()<br/>scores = q · V^T"]
  H --> I["排名：1 + #(score 高于目标)"]
  I --> J["eval_offline.py<br/>metrics.json + predictions_top100.jsonl"]
  C --> K["负采样：re-id 空间均匀取<br/>排除历史 + 正样本"]
  K --> L["InfoNCE：1 正 + 1024 负，T = 0.07"]
  D --> L
  L --> M["反传 → 最佳轮按 valid NDCG@10 选"]
  M --> H
```

对应到具体函数：

| 环节 | 函数 | 位置 |
|---|---|---|
| 读序列、建特征表 | `Corpus._load_records` / `_build_feature_tables` | `dataset.py:185` / `dataset.py:206` |
| 切分与防泄漏断言 | `Corpus._build_splits` | `dataset.py:257` |
| 造一条样本 | `Corpus._make_sample` | `dataset.py:316` |
| 负采样 | `Corpus.sample_negatives` | `dataset.py:405` |
| 物品向量（查表） | `BaselineModel.encode_item_ids` | `model.py:169` |
| 物品向量（dict，官方） | `BaselineModel.feat2emb` | `model.py:209` |
| 序列编码 | `log2feats` / `encode_history` | `model.py:266` / `model.py:294` |
| 打分与排名 | `encode_queries` / `full_ranks` | `tcgr_eval.py:62` / `tcgr_eval.py:125` |
| 指标 | `metrics_from_ranks` | `tcgr_eval.py:89` |
| 入口 | `main()` | `eval_offline.py:25` |

## 2. 样本是怎么造出来的

`_make_sample()`（`dataset.py:316`）只做三件事：截历史、左填充、留目标。

```python
toks = [(it[0], it[1], 1) for it in hist_items[-maxlen:]]   # 最近 maxlen 条
if user_token is not None and len(toks) < maxlen:
    toks = [user_token] + toks                              # 拼上用户画像 token
pad = maxlen - len(toks)
```

三个含义：

- `maxlen = 101`（`configs/baseline.json`），历史取"目标之前的最近 101 条"；
- 左填充（`pad` 在前面），所以**最后一位恒为真实的最新行为**——这是 `encode_history` 敢直接取 `[:, -1, :]` 的原因；
- 用户画像 token 的类型标记是 `2`，物品是 `1`，`feat2emb(include_user=True)` 靠这个 mask 把两者分开走 user/item 塔。

> 这里曾经有一个 off-by-one：原实现把目标前两项放在 `seq[maxlen]` 槽位，而训练用 `seq[:, :-1]`，
> 正好把最新一条切掉了。修法与证据见第 07 章第一个坑。

## 3. `feat2emb` 为什么慢：每步 440 万次 dict 取值

官方实现里，特征是按样本、按特征 ID 逐个从 Python dict 里取的。
`feat2tensor()`（`model.py:186`）对每个特征键都要遍历整个 batch：

```python
def feat2tensor(self, seq_feature, k):
    batch_size = len(seq_feature)
    ...
    for i in range(batch_size):
        seq_data = [item[k] for item in seq_feature[i]]
        batch_data[i] = seq_data
```

`seq_feature` 是 `list[list[dict]]`，也就是 B × L 个 Python 字典。
当 B=2048、L=102 时，一次前向要做

$$
2048 \times 102 \times 22 \approx 4.4 \times 10^{6}
$$

次 dict 取值——**全部在 Python 解释器里逐条执行**，GPU 只能干等。

`cProfile` 跑 4 步冒烟（总 181s）的结论（`docs/NOTES_official_1m.md` §3）：

| 调用 | 次数 | 累计 | 折算 |
|---|---|---|---|
| `feat2emb`（`model.py:227`） | 5 | 18.9s | **≈3.8 s/step（占 68%）** |
| `feat2tensor` | 8,628 | 16.7s | 同上 |
| `forward + backward + Adam` | — | ≈1.5 s/step | |
| `module.to(cuda)` | 1 | 119s | 一次性启动成本 |
| `_is_null` | **85,466,683** | 26.8s | 一次性建表成本 |

同一份笔记的原话是："瓶颈不在 GPU，在 [B=2048, L=102] × 22 个特征的 Python 双层 for 循环"。
A100 上 GPU 利用率长期 0–1%，也是同一个原因：模型太小、数据太慢。

### 改法：定长表 + 一次 gather

把"按 `item_id` / `user_id` 逐个查 dict"整体预计算成**定长 numpy 表**，
推理时用一次整数索引（gather）把所有特征取出来。下面这段是示意，改写自
`docs/NOTES_official_1m.md` §3.1 记录的那次等价性改造（对应本仓库的
`dataset.py:_build_feature_tables` 与 `model.py:encode_item_ids`）：

```python
# ① 离线：把 dict 拍平成定长表，行号 = item re-id（0 行留给缺省值）
n = itemnum + 1
tbl_sparse = {fid: np.zeros(n, dtype=np.int64) for fid in ITEM_SPARSE_FEAT}
tbl_emb    = {fid: np.zeros((n, SHAPE_DICT[fid]), dtype=np.float32) for fid in ITEM_EMB_FEAT}
for reid_str, feats in item_feat_dict.items():
    reid = int(reid_str)
    for fid in tbl_sparse:
        tbl_sparse[fid][reid] = feats.get(fid, 0)          # 缺省即 0，不再补字典
    for fid in tbl_emb:
        tbl_emb[fid][reid] = mm_emb.get(indexer_i_rev[reid], np.zeros(SHAPE_DICT[fid]))

# ② 在线：一次 gather，不再有 Python 双层循环
parts = [item_emb(ids)]                                     # [B, hidden]
for fid in ITEM_SPARSE_FEAT:
    parts.append(sparse_emb[fid](tbl_sparse[fid][ids]))     # gather + embedding
for fid in ITEM_EMB_FEAT:
    parts.append(emb_transform[fid](tbl_emb[fid][ids]))     # [B, hidden]
x = torch.cat(parts, dim=-1)
item_vector = torch.relu(itemdnn(x))
```

真实的实现就在 `model.py:169-183`，特征拼接顺序、embedding 表、itemdnn/userdnn、array 的 `.sum(2)`
全部照官方写法对齐——**顺序错一个，数值就全错**。

效果（`docs/NOTES_official_1m.md` §3.1）：

| 指标 | 结果 |
|---|---|
| 单算子 | 2065 ms → 2 ms，**1332×** |
| 2048 个真实 index 的逐元素一致性 | **max\|diff\| = 0.000e+00** |
| 整体 | 5.61 → 2.29 s/step |

### 等价性才是重点

换成 2 ms 不难，难的是证明"换完之后数值一模一样"。笔记的做法是：
同一批 2048 个真实 index，分别走官方 `feat2emb` 和新表驱动实现，逐元素比 `max|diff|`。

第一次跑出 **7.16e-2**，说明"看起来等价"是假象。追下去才挖出 §3.2 那条官方隐性行为：
`mm_emb` 的 dict key 是 `str(anonymous_cid)`，判断时用整数 → 永远 `False` → 官方那条分支一直喂零向量。
**这次选择"复刻"而不是修**，因为修了就等于改口径（详见第 07 章的"其他已修问题"表）。

这也是笔记第 10 节那句总结的出处：**"能跑"和"学到了"之间隔着一次等价性验证。**

## 4. 打分与排名

评测阶段没有任何花活，就是矩阵乘 + 计数：

```python
# tcgr_eval.py:138-141
sc = q[s:e] @ item_emb.T
rows = np.arange(e - s)
tt = sc[rows, target_col[s:e]]
ranks[s:e] = 1 + (sc > tt[:, None]).sum(axis=1)
```

`q` 和 `item_emb` 都已 L2 归一化，所以内积就是余弦。排名定义是
"1 + 有多少候选的分数严格高于目标分"——并列时目标算靠前（乐观口径）。
这句"并列"后面会变成一个大坑（第 06 章 §2），这里先记住实现。

`eval_offline.py` 最后会把全库排名写成 `metrics.json`，并把 top-100 明细写成
`predictions_<split>_top100.jsonl`，方便人工抽查某个用户到底排了什么（`eval_offline.py:76-87`）。

## 验收

- [ ] 能从 `parquet` / `seq.jsonl` 一路讲到 `eval_offline.py` 输出排名，中间不缺环节
- [ ] 能解释 `feat2emb` 为什么慢：每步约 440 万次 Python dict 取值
- [ ] 能说明「定长表 + 一次 gather」的等价性是用什么证明的（2048 个真实 index 的 `max|diff|`）
- [ ] 能说出 left-padding 与"取末位隐状态"之间的关系

**来源**：`README.md` §3.1、§4.7；`dataset.py:316`、`_build_feature_tables`；`model.py:169-183`、
`model.py:186`、`model.py:209`、`model.py:266`、`model.py:294`；`tcgr_eval.py:125-142`；
`eval_offline.py:76-87`；`docs/NOTES_official_1m.md` §3、§3.1、§3.2、§5.4。
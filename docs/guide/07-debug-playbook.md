# 07 · 排查手册：五个坑

这一页把仓库里踩过的坑做成统一格式的卡片：**症状 → 怎么发现的 → 根因 → 修法 → 验收**。
五个坑的共同点是：**它们都不会报错**，只让指标"看起来还行，但其实什么都没学到"。

用法：先看你手上症状最像哪一条，再照"怎么发现的"复现一次。
排查的顺序永远是"先证明评测是对的，再怀疑模型"。

---

## 坑 1 · 历史序列多截了一位

| 项 | 内容 |
|---|---|
| **症状** | 模型在训练，loss 在降，但 valid 指标像随机。离线看起来"能跑"，只是比目标永远落后两步。 |
| **怎么发现的** | 用 `selfcheck.py` 抽查：修复前 **0/200** 命中"历史末位 = 目标前一项"，修复后 **200/200**。脚本会打印一个具体用户的前后对照。 |
| **根因** | 样本构造把第 `n-2` 个物品放在 `seq[maxlen]` 槽位，而训练循环用 `seq[:, :-1]` 当输入，正好把这个槽位切掉。 |
| **修法** | 重写样本构造：历史取"目标之前的最近 `maxlen` 条"，左填充，**末位锚定在目标前一项**（`dataset.py:_make_sample`）。 |
| **验收** | `python selfcheck.py --device cpu` → 抽查 200 条全部命中，末行 `SELFCHECK PASS`。 |

```text
历史 = [i1, i2, ..., i_{t-1}]        ← 末位必须是 i_{t-1}
目标 =  i_t
左填充保证末位永远是真实行为，而不是 padding
```

## 坑 2 · 负采样把两种 ID 空间混用了

| 项 | 内容 |
|---|---|
| **症状** | 负样本的特征全是缺省值，负样本塔只看到 ID，看不到画像/多模态信息。指标上表现为"怎么调都不动"。 |
| **怎么发现的** | 抽样对比：目标 re-id 能查到十几个特征键，对应的 `creative_id` 查出来是 `[]`。 |
| **根因** | `item_feat_dict` 的 key 是**重编码后的 item re-id**，但负采样分支用索引反查回了**原始 `creative_id`** 再去查表。`dict.get` 不报错，直接返回空字典。 |
| **修法** | 统一到 re-id 空间查表；进一步把候选特征改成离线建好的**定长查表数组**，负样本按 id 批量索引（`dataset.py:_build_feature_tables`）。同时加 forbid 掩码排除历史与正样本（`sample_negatives`）。 |
| **验收** | `selfcheck.py` 里"负样本与历史/正样本重叠数 = 0"；`tests/test_core.py` 覆盖特征填充逻辑；`python -m unittest discover -s tests -v` 全绿。 |

> 同一个"反查"动作有一半是对的：`_mm_lookup()` 用 `indexer_i_rev` 从 re-id 反查 `creative_id`
> 去查多模态 pkl，因为**那份 pkl 的 key 本来就是 `creative_id`**。
> 判断标准只有一条：**先确认目标字典的 key 是什么空间。**

## 坑 3 · 每轮评估后没有恢复训练用户集

| 项 | 内容 |
|---|---|
| **症状** | ep1 正常（461 步），ep2/ep3 **各只有 9 步**，25s / 23s。三轮回填出来的"最佳轮"是 epoch=1，valid Score 5.9e-05，test HR@10 0.000153、median_rank **305,277 / 660,000**——等于没有排序能力。 |
| **怎么发现的** | 看日志的每轮步数：`ep1 461 → ep2 9 → ep3 9`。再对照"每轮评估后 `ds.set_users(va_users)`"，一眼就能定位。 |
| **根因** | 评测把数据集切到 valid 用户集，下一轮训练前没有恢复 `tr_users`；并且 `persistent_workers` 的子进程是 fork 出来的，父进程改 `set_users` 它看不见。 |
| **修法** | fix1：每轮 `set_users(tr_users)`、重建 `_uid2idx`、**每轮重建 DataLoader**（worker 4 / prefetch 2 / `persistent=False`）、每轮 `seed = 2026 + ep`。 |
| **验收** | 断言 **`len(loader) == 461`**，ep≥2 与 ep1 不一致直接抛错。 |

```text
修复前三轮：461 / 9 / 9   ← ep2、ep3 在 19,601 个 valid 用户上各跑 9 步
修复后十轮：461 × 10      ← 每轮步数一致，10 轮跑满 11,328s
```

## 坑 4 · 候选向量按行序填充，85% 错位

| 项 | 内容 |
|---|---|
| **症状** | 指标**稳定地接近随机**：不崩、不报错、不出 NaN，就是学不动。最容易被误判成"模型容量不够"。 |
| **怎么发现的** | 对比 `candidate.parquet` 的 `retrieval_id` 与行序，实测**同位率只有 0.1448** —— 约 85% 的候选向量和评测下标对不上。 |
| **根因** | 旧代码 `cand_emb[i] = encode(第 i 行)`，用行号当下标；而 `retrieval_id` 才是评测用的下标。 |
| **修法** | fix3：`cand_emb[retrieval_id] = encode(...)`，并断言 `len(set(retrieval_id)) == len(cand_emb) == 660000`。 |
| **验收** | 上面那条断言；外加 2048 个真实 warm item 与 159,515 个真实 item token 两条 `max\|diff\| = 0`。 |

## 坑 5 · 并列让排名不稳，NaN 让排名变成 1

| 项 | 内容 |
|---|---|
| **症状** | 两种：(a) 指标在小范围抖动，同分候选换了顺序；(b) **HR@10 = 0.89** 这种"好到不真实"的数字。 |
| **怎么发现的** | (a) 用「分数降序 + retrieval_id 升序」稳定排序当基准，随机合成 20,000 组大量并列的数据对比：不一致 **14,060 例（70.3%）**。(b) 追 NaN：目标分数为 NaN 时 `(score > target).sum()` 得 0 → rank=1 → 判成命中。 |
| **根因** | 候选池 660,000 个、分数只有几十档，并列极多；`np.argsort` 不稳定。而 NaN 参与比较恒为 `False`，让"全序"退化成偏序。 |
| **修法** | 统一用 `np.lexsort((rid, -score))` 稳定排序；评测加显式守卫：**目标分数非有限 → 判未命中并打 WARN**，对手含 NaN 视为最差。 |
| **验收** | 笔记里记录 `verify_dual_caliber.py` 输出 `VERDICT PASS`，且用 `full_opt3` 权重重算 strict 的 12 项指标**逐位一致**。（注意：该脚本不在本仓库里，属于训练/评测环境的产物。） |

> 补充一条同类的"看起来没问题"：`mm_emb` 因为 dict key 是 `str(anonymous_cid)`、
> 判断时用整数，导致官方 `--mm_emb_id 81` 那条分支**一直喂零向量**。
> 修法有两种，笔记选择**复刻**（不修），因为修了就等于改口径：
> 修了 → 行为变了，指标不再属于"官方基线"；不修 → 复刻官方真实行为。

---

## 其他已修问题（次要但同样真实）

这六条不是"坑"，但同样属于"会静默出错"的类别，一并列出便于检索。

| 编号 | 问题 | 修法 | 守护 |
|---|---|---|---|
| A | 硬编码绝对数据路径，换机器找不到，还可能覆盖别人的权重 | 新增 `tcgr_paths.py`，路径从"代码所在目录"推导；写操作加 `assert_inside_root()` | `tests/test_core.py::TestPaths` |
| B | 训练用 4 层 4 头，`infer.py` 自己维护 1 层 2 头，`load_state_dict` 报错或静默加载错模型 | 训练时把**实际生效的全部参数**写进 `config.json`，推理只从这份读；`check_signature()` 比对结构键 | `tests/test_core.py::TestConfigConsistency` |
| C | 推理脚本要读的 `predict_*.jsonl` / `.pkl` 在仓库里一个都没有 | `make_predict_files.py` 用与训练**完全相同**的时间划分重建，格式与原版一致 | 训练/推理两个入口结果一致 |
| D | 检索环节 `os.system()` 调一个本机不存在的 ANNS 二进制，环境里也没有 faiss | 改成**进程内精确余弦检索**，仍落盘 `embedding.fbin` / `id.u64bin` | 结果可复现、无近似误差；换 HNSW 只需替换 `tcgr_eval.topk_ids()` |
| E | 历史 checkpoint 有三种命名、三份训练脚本，指标口径不统一 | 统一 `Recall@K / NDCG@K` + 双候选口径；checkpoint 统一成 `{model.pt, config.json, metrics.json, split_report.json}` | `tests/test_core.py` |
| F | `mm_emb` 覆盖率 0/58,734（pkl 结构是 `{JSON 字符串: 空数组}`） | 加载器兼容三种存法，缺省值改成按 `SHAPE_DICT` 建零向量 | `tests/test_core.py::TestMmEmbLoader` 直接构造畸形 pkl；覆盖率 0 → **55289/58734** |

## 还有一件事：数据泄漏核查

排查手册最后一格留给"你以为最不可能出问题的地方"（笔记 §6）：

| 检查 | 结果 |
|---|---|
| 切分字段 | `index.parquet` 每用户一行：`user_id, cut_pos, target_item, n_events, split` |
| 评测序列构造 | `events[:cut+1] + user_tok`，`cut+1` 及之后的事件**整体丢弃** |
| 抽查 **984,153 个用户** | 目标位置与索引不一致 **0 例** |
| 2,857 人（**0.29%**）目标在历史里出现过 | 同一广告的**重复点击**，目标严格在 `cut` 之后、历史严格在 `cut` 之前 → **不是泄漏** |

最后一行值得单独体会：一个"目标出现在历史里"的检查会报出 2,857 个命中，
如果不看 `cut_pos` 的定义，很容易把它们当成泄漏去"修"，反而破坏正确性。

## 验收

- [ ] 五个坑都能按「症状 → 发现 → 根因 → 修法 → 验收」讲一遍
- [ ] 能说出每个坑对应的自检脚本、断言或检查位点
- [ ] 能解释"用 creative_id 查 re-id 表"为什么不会报错
- [ ] 能解释 2,857 个"目标在历史里"为什么不是泄漏

**来源**：`docs/NOTES_fixes.md` §1-§8、附带节、时间划分与防泄漏；
`docs/NOTES_official_1m.md` §3.2、§5.1-§5.4、§6、§7、§8；`selfcheck.py`；`tests/test_core.py`；
`dataset.py`；`tcgr_paths.py`；`tcgr_config.py`；`make_predict_files.py`；`tcgr_eval.py:145`。
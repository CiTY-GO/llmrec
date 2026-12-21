# 03 · 数据集与候选池

这一章是整条学习路径的地基。**如果你不确定自己在评什么，后面的指标全是幻觉。**
我们要讲清四件事：数据长什么样、三种 ID 空间为什么会串、划分是怎么切的、候选池与覆盖率意味着什么。

## 1. 目录结构与核心表

自研实现用的 1k 样本（`README.md` §2）：

```
TencentGR_1k/
├─ seq.jsonl              # 每行一个用户的行为序列
├─ seq_offsets.pkl        # 每行字节偏移，用于随机读
├─ indexer.pkl            # wuid / creative_id / 特征值 → 重编码 id
├─ item_feat_dict.json    # item re-id → 特征字典
└─ creative_emb/          # 多模态向量，如 emb_81_32.pkl
```

1M 的核心表（`docs/NOTES_official_1m.md` §1）：`seq / item_feat / user_feat / candidate / indexer / emb_81`，
**原地读取不复制**。

`indexer.pkl` 里其实有三张表，`dataset.py:121-124` 一眼能看出来：

```python
self.itemnum = len(self.indexer['i'])      # item 总数
self.usernum = len(self.indexer['u'])      # user 总数
self.indexer_i_rev = {v: k for k, v in self.indexer['i'].items()}   # re-id → creative_id
self.indexer_u_rev = {v: k for k, v in self.indexer['u'].items()}
```

`indexer['f']` 是每个特征 ID 的取值表，长度就是 `Embedding(num_embeddings)` 的上界
（`_init_feat_info()` 里 `fs[fid] = len(self.indexer['f'][fid])`）。
`self.indexer['i']` 的方向是 **creative_id → item re-id**，反向表 `indexer_i_rev` 才能从 re-id 找回原 id。

## 2. 三种 ID 空间：串号的根源

这个仓库里同时存在三种"物品 id"，长得都像整数，含义完全不同：

| 名称 | 是什么 | 出现在哪 | 谁在用 |
|---|---|---|---|
| **re-id** | `indexer` 重编码后的物品 id，范围 `1..itemnum`（0 是 padding） | `item_feat_dict.json` 的 key、`seq.jsonl` 的 item 字段、所有特征查表数组的下标 | 特征填充、负采样、`nn.Embedding` |
| **creative_id** | 原始（匿名化）广告 id | `indexer_i_rev` 的值；`emb_81_32.pkl` 的 key | **只用于查多模态向量** |
| **retrieval_id** | 候选在 `candidate.parquet` 里的检索下标 | 候选行、`cand_emb` 的下标 | 评测时的下标对齐 |

`dataset.py:126-128` 的注释把第一条写死了：

```python
# item_feat_dict 的 key 是 item re-id 的字符串形式（README 明确说明）
with open(self.data_dir / 'item_feat_dict.json', 'r') as f:
    self.item_feat_dict = json.load(f)
```

### 踩过的坑：用 `creative_id` 查 `item_feat_dict`

`docs/NOTES_fixes.md` §3 记的就是这件事：负采样分支当时"用索引反查回了原始 creative_id 再去查表"。

为什么会**静默**出错？因为 `dict.get(k, default)` 不会报错：

1. 拿 `creative_id` 去 `item_feat_dict` 里查 → 键不存在 → 返回空字典 `{}`；
2. `fill_missing_feat()`（`dataset.py:357`）发现缺键，就用 `feature_default_value` 补上：
   稀疏特征补 0、多模态补 `zeros(32)`；
3. 于是**负样本的特征全部退化成缺省值**，负样本塔只看到了 ID，看不到任何画像/多模态信息。

于是"模型在训练"，但负样本一路是"空特征 + 一个 ID 嵌入"，学到的判别力被悄悄砍掉一半。
笔记里的抽样验证很直接：**目标 re-id 能查到十几个特征键，对应的 creative_id 查出来是 `[]`。**

修法是把所有 item 特征查询统一到 re-id 空间，并且更进一步——离线把特征建成**定长查表数组**，
负样本直接按 id 批量索引（`dataset.py:_build_feature_tables()`）。既不会串号，又快了一个数量级。

> 反方向是合法的：`_mm_lookup()`（`dataset.py:372`）从 re-id 用 `indexer_i_rev` 反查到 creative_id，
> 再去 `mm_emb_dict` 里查多模态向量。**因为那份 pkl 的 key 就是 creative_id。**
> 同一个"反查"动作，一个是错的一个是对的，区别只在于目标字典的 key 是什么。

## 3. 划分：两套完全不同的切法

这是最容易混淆的一点，必须分开记：

| | 自研 1k（`dataset.py`） | 官方 baseline_2025 / 1M（笔记 §1） |
|---|---|---|
| 切法 | **按时间**：取全局时间戳的 85% / 90% 分位点切两条边界 | **按用户**：`user_id` 做 blake2b 哈希，96/2/2 切分 |
| 训练集 | 严格早于验证边界的交互 | 哈希落进 96% 桶的用户 |
| 验证/测试 | 边界之后该用户的**第一条**交互 | 哈希落进 2% 桶的用户 |
| 规模 | 1k 样本，test 576 用户 | **944,950 / 19,601 / 19,602** |
| 种子 | 分位点本身确定性，不依赖随机种子 | 固定种子 **2026**，用户不重叠 |

自研那套的防泄漏断言在 `dataset.py:293-301`：

```python
assert max_train_ts < self.t_valid_boundary, "训练样本越过验证时间边界"
```

1M 那套的防泄漏靠"每个用户只有一行、目标位置由 `cut_pos` 唯一确定"，检查结果见 §6：
抽查 984,153 个用户，目标位置与索引不一致 **0 例**。

> 为什么 1M 不用时间切分？因为官方基线是"给每个用户留最后一次点击当目标"的离线代理评测，
> 用户集合互斥就足以保证不泄漏（同一个用户不会同时在 train 和 test）。
> 而 1k 那份自研实现关心的是"未来信息不能进训练"，所以用时间边界。**两套都对，只是协议不同。**

## 4. 候选池 660,000 与覆盖率

1M 的候选池是固定的 660,000 个物品（`docs/NOTES_official_1m.md` §1）：

| 项 | 数值 | 含义 |
|---|---|---|
| 候选池总量 | **660,000** | 评测时的检索空间 |
| warm（re-id > 0） | **511,029**（77.4%） | 能走与训练完全一致的表驱动编码路径 |
| cold（re-id = 0） | **148,971**（22.57%） | 没有训练侧特征，只能回退 dict 版编码 |
| `mm_emb` 命中 | **635,719** | 660,000 个候选里有多模态向量的数量 |

warm / cold 这个划分不是分类学爱好，而是**修 bug 的产物**：候选编码如果和训练侧走两条不同的实现，
两边的数值会有微小差异（笔记 §5.4 实测旧路径差 **0.25806**，差异来源就是 `mm_emb` 那条分支）。
修法（fix2）是 warm 走表驱动、cold 才回退 dict，并要求两条 `max|diff| = 0`。

<ClientOnly><PoolFunnel /></ClientOnly>

### 覆盖率：0.8021 / 0.8075

覆盖率回答的问题是：**评测用户里，有多少人的目标物品真的在候选池里？**

| 集合 | 覆盖率 | 库外人数 | 池内用户数 |
|---|---|---|---|
| valid | **0.8021** | 3,880 | 15,721 |
| test | **0.8075** | 3,774 | 15,828 |

（池内用户数 = 评测用户数 − 库外人数：19,601 − 3,880 = 15,721；19,602 − 3,774 = 15,828。
后者除以前者正好是 15,828 / 19,602 ≈ 0.807469。）

### "库外入分母"的后果

这是整个评测体系里最需要想明白的一句话：**库外目标计入分母，必然算未命中。**

假设一个完美模型，它在池内的 15,828 个用户上全部命中：

$$
\mathrm{HR@10}_{\text{strict}} = \frac{15{,}828}{19{,}602} = 0.807469
$$

也就是说，**strict 口径的理论上限就是覆盖率，永远到不了 1.0。**
剩下 19.75% 的差距来自"切分与候选池构造"，不是模型能力——换任何模型都填不平。

第 06 章会把这条关系写成精确等式并做数值复核；这里先记住结论：
看到 strict 的数字低，先问"覆盖率是多少"，而不是先怀疑模型。

## 验收

- [ ] 能画出 `TencentGR-1M` 的核心表与字段用途（`index.parquet` 的 `cut_pos` 尤其要记）
- [ ] 能解释 `creative_id` 与 `re-id` 混用为什么会**静默**得到空特征
- [ ] 能背出 train/valid/test = 944,950 / 19,601 / 19,602 与候选池 660,000
- [ ] 能解释覆盖率 0.8075 与「库外入分母」的关系，并说出 strict 的理论上限
- [ ] 能区分自研 1k 的“时间分位点切分”与 1M 的“用户哈希切分”

**来源**：`README.md` §2；`dataset.py:121-128`、`_build_feature_tables`、`_build_splits`、`_mm_lookup`；
`docs/NOTES_fixes.md` §3；`docs/NOTES_official_1m.md` §1、§5.4、§6、§8.1。
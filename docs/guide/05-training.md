# 05 · 训练：损失、采样与内存

这一章有四件事：InfoNCE 到底在优化什么、负样本为什么只能在一个空间里取、
每轮为什么必须把数据集"重置"、以及那次把机器撑爆的 OOM 到底是哪来的。
最后一个问题最反直觉：**它不是显存问题。**

## 1. InfoNCE：把"匹配"变成一个分类问题

给定用户意图向量 $\mathbf{q}$、正样本 $\mathbf{k}^{+}$、$N$ 个负样本 $\{\mathbf{k}^{-}_j\}$，温度 $T$：

$$
\mathcal{L}
= -\log
\frac{\exp\left(\mathbf{q}^\top \mathbf{k}^{+} / T\right)}
{\exp\left(\mathbf{q}^\top \mathbf{k}^{+} / T\right)
 + \sum_{j=1}^{N}\exp\left(\mathbf{q}^\top \mathbf{k}^{-}_j / T\right)}
$$

直觉：把"当前用户 × 当前正样本"当成唯一正确的类别，负样本是竞争类别。
$T$ 越小，分布越尖，模型越关注"最难的那些负样本"；$T$ 越大越平滑。

实现只有几行（`main.py:174-178`）：

```python
pos_sim = (seq_emb * pos_emb).sum(dim=-1, keepdim=True)      # [B, 1]
neg_sim = torch.bmm(neg_emb, seq_emb.unsqueeze(-1)).squeeze(-1)   # [B, N]
logits = torch.cat([pos_sim, neg_sim], dim=1) / args.temperature
labels = torch.zeros(logits.shape[0], device=args.device, dtype=torch.long)
loss = infonce(logits, labels)
```

`labels` 全 0 就是"正样本永远在第 0 列"，`nn.CrossEntropyLoss` 一步到位。
默认 `temperature = 0.07`、`num_negatives = 1024`（`configs/baseline.json`）。

### 两套配置不要混

| | 自研基线 | 官方 `baseline_2025`（1M） |
|---|---|---|
| batch | **32**（`run_baseline.sh` 的 `BATCH`、`configs/baseline.json`） | **2048** |
| 负样本 | 1024 随机负 | 官方负采样策略 |
| 损失 | InfoNCE，T=0.07 | 官方 `BCEWithLogits` |
| 结构 | 4 层 4 头，hidden 64 | 1 层 1 头，hidden 32，259.7M 参数 |

> 一个诚实的发现：`README.md` §3.4 写"全部超参以 `tcgr_config.py` 为唯一真源"，
> 且默认 batch size 32；但 `tcgr_config.py:25` 的 `BASELINE["batch_size"]` 实际是 **64**。
> 脚本与 `configs/baseline.json` 都传 32，所以**实际生效值是 32**——
> 训练时写出的 `config.json` 才是唯一可信的。这处不一致属于文档与代码的小漂移，**待验证**是否会有意统一。

## 2. 负采样：只能在 item 向量空间里取负

"取负样本"听起来简单，但这里有一个必须守住的不变量：

> **负样本必须和正样本走同一条物品编码路径，否则就是在比较两个不同空间的向量。**

`main.py:168-170` 的写法保证了这一点：负样本 id 和正样本 id 一起进 `encode_item_ids()`：

```python
neg = corpus.sample_negatives(hist_ids.cpu().numpy(), hist_types.cpu().numpy(),
                              target_ids.cpu().numpy(), args.num_negatives, rng_ep)
neg_ids = torch.from_numpy(neg).to(args.device)
```

而 `forward()`（`model.py:299`）里，正负两侧都过同一个物品塔：

```python
pos_emb = F.normalize(self.encode_item_ids(target_ids), p=2, dim=-1)
neg_emb = F.normalize(self.encode_item_ids(neg_ids.reshape(-1)).view(b, n, -1), p=2, dim=-1)
```

### 两种 ID 空间混用会怎样

这正是 `docs/NOTES_fixes.md` §3 那个坑：负采样分支曾经用 `creative_id` 去查 `item_feat_dict`
（那是 re-id 的表）。后果不是报错，而是**静默退化**：

- 查不到 → 用缺省值补 → 所有负样本的特征都是 0 / `zeros(32)`；
- 于是"负样本塔"只剩一个 ID 嵌入，正负两侧在特征维度上根本不可比；
- loss 照样在降（因为 ID 嵌入本身也能区分），指标却学不动。

判定方法很土但有效：**抽样打印一个目标 re-id 的特征键数量，再打印它对应 `creative_id` 的查询结果。**
笔记里那次是"re-id 查到十几个键，`creative_id` 查出 `[]`"。

### 顺带修掉的假负例

原实现是纯随机采样，会抽到用户刚看过的、甚至就是正样本的物品。
现在的做法是先建 forbid 掩码再拒绝重采（`dataset.py:405-426`）：

```python
forbid = np.zeros((b, self.itemnum + 1), dtype=bool)
item_mask = (hist_types_batch == 1) & (hist_ids_batch > 0) & (hist_ids_batch <= self.itemnum)
forbid[rows, np.where(item_mask, hist_ids_batch, 0)] = True   # 历史
forbid[np.arange(b), np.clip(target_ids, 1, self.itemnum)] = True  # 正样本
...
for _ in range(64):
    bad = forbid[rows, neg]
    ...
else:
    raise RuntimeError("负采样排除失败，请检查 itemnum 与历史长度")
```

自检里"重叠数为 0"。**注意那个 `else: raise`**：如果 64 次还没采干净，宁可炸掉也不静默放行——
这是这个仓库的一贯风格。

`README.md` §6 的待办里还留着"难负例 / in-batch 负样本未试"。也就是说，
**现在只有均匀随机负样本**，这是下一个明确的改进方向。

## 3. 每轮必须重置数据集（以及为什么必须重建 DataLoader）

官方 `train_offline.py` 的结构是"每轮训练 → 每轮在 valid 上评估"。问题是：评估时会把数据集切到 valid 用户集。

第一版就栽在这里（`docs/NOTES_official_1m.md` §7）：

| 现象 | 数值 |
|---|---|
| ep1 | **461 步**，1056s，2.29 s/step |
| ep2 / ep3 | **各 9 步**，25s / 23s |

因为每轮评估后调了 `ds.set_users(va_users)`，下一轮开始前**没有恢复** `tr_users`，
于是 ep2/ep3 在 19,601 个 valid 用户上各跑 9 步。更糟的是"最佳轮"信号也被污染了。

修法（fix1，笔记 §8）四件套：

1. 每轮开始 `set_users(tr_users)`，并重建 `_uid2idx`；
2. **每轮重建 DataLoader**——因为 `persistent_workers` 的子进程是 fork 出来的，
   父进程改 `set_users` 它看不见，会继续用旧的用户集；
3. worker 4 / prefetch 2 / `persistent=False`；
4. 每轮 `seed = 2026 + ep`。

验收是一条断言：**`len(loader) == 461`**，且 ep≥2 与 ep1 不一致就直接抛错。

```text
断言 len(loader) == 461
  ep1: 461  ✓
  ep2:   9  ✗ → 抛错（而不是悄悄跑完 3 轮再说）
```

> 这里有一处前后矛盾值得记下来：§4 修 OOM 时**保留了 `persistent_workers`**，
> 理由是"让 4 个 worker 跨轮复用，省掉每轮重新 fork"；
> 后来 §8 的 fix1 又把它改成 `persistent=False`，因为"子进程不同步父进程改动"更重要。
> **两个要求打架时，正确性赢。** 代价是每轮多花一点 fork 时间。

## 4. OOM 复盘：不是显存，是 COW 复制

现象：优化版重跑在 `16:53:35` 启动，日志停在 `16:55:46`，然后一直挂着，
直到 **`20:34:52` 被系统全局 OOM 杀掉**：

```text
global_oom, task=python, pid=3580833
Killed process 3580833 (python)
total-vm:45090168kB, anon-rss:15944764kB
```

根因是写时复制（Copy-on-Write）：

```mermaid
graph TD
  A["主进程：加载 item_feat_dict<br/>4,783,154 项，常驻约 15.9 GB"] --> B["DataLoader fork 出 12 个 worker<br/>内存页只读共享（COW）"]
  B --> C["worker 在 __getitem__ 里做引用计数写入<br/>碰到的共享页必须整页复制"]
  C --> D["每个 worker 复制约 3.5 GB<br/>12 × 3.5 GB ≈ 42 GB"]
  D --> E["15.9 GB + 42 GB ≈ 57 GB"]
  E --> F["机器 62 GB → 被全局 OOM 杀掉"]
  F --> G["修法：workers 12→4<br/>prefetch 6→2，关 pin_memory"]
  G --> H["内存稳在 31/64 GB"]
```

两个容易误判的点，笔记里专门写了：

1. **那 9304 MiB 的"显存泄漏"不是泄漏。** 主进程被 SIGKILL 后，它 fork 的子进程还持有
   `/dev/nvidia*` 的 fd，把 CUDA context 钉住；子进程全灭后驱动自动回收（9345 → 32 MiB）。
2. **定长特征表只有 1.22 GiB，而且只在 GPU 上**，不是 OOM 主因。

修法只动内存参数：`num_workers 12 → 4`、`prefetch_factor 6 → 2`、关掉 `pin_memory`。
改完内存稳在 **31/64 GB**。

### 这个坑的通用教训

> DataLoader 的 fork 发生在"大字典建好之后"，那么每个 worker 都会拥有一份可能被写坏的 COW 页。
> 要么在 fork 前把数据结构变成不可变/只读，要么少开 worker，要么把数据放到共享内存里。
> "内存够大"不是解决方案——62 GB 也不够。

## 5. 时间去哪了

修复后的正式一轮（笔记 §2、§8.2）：

| 阶段 | s/step | 说明 |
|---|---|---|
| 第一段（3080 Ti，CPU） | **12.80** | CPU 太慢，授权停机 |
| 第二段（A100） | 5.61 | 先解决 CPU 瓶颈 |
| 第五段（A100，两处修复后） | ≈2.4 | 10 轮 11,328s |

`12.80 → 5.61 → 2.29 s/step` 的提升**没有一项来自换更强的 GPU**，全部来自修数据管线和查表方式。
这句话值得记住：当你看到"训练太慢"，先怀疑 DataLoader，再怀疑显卡。

## 验收

- [ ] 能写出 InfoNCE 并解释温度 $T$ 的作用
- [ ] 能解释负采样为什么只能在 item 向量空间内取负
- [ ] 能复述 COW 导致 OOM 的链条：主进程 15.9GB + 12×3.5GB ≈ 57GB
- [ ] 能解释 `persistent_workers` 与"每轮重置用户集"为什么会冲突
- [ ] 能说出为什么 `else: raise RuntimeError` 比"采不干净就放行"更好

**来源**：`main.py:168-178`；`model.py:299-305`；`dataset.py:405-426`；
`configs/baseline.json`；`tcgr_config.py:25`；`README.md` §3.1、§3.4、§6；
`docs/NOTES_official_1m.md` §2、§4、§7、§8。
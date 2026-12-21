# 术语表

按主题分组，每条 1–2 句。中文解释 + 英文原词，方便你去读论文或搜代码。
括号里的 `#nnn` 是本站对应章节。

## 指标

**HR@K（Hit Ratio at K）**
目标物品出现在前 K 名里的用户比例。单目标评测下与 Recall@K 数值相同，因为每个用户只有一个相关物品。（#01）

**NDCG@K（Normalized Discounted Cumulative Gain at K）**
带位置折扣的命中率：命中且排名第 $r$ 位时贡献 $1/\log_2(r+1)$，再对用户取平均。单目标时 IDCG = 1，所以不需要再归一化。（#01）

**Score**
官方初赛的加权指标：`Score = 0.31 × HR@10 + 0.69 × NDCG@10`。权重是比赛口径，不是本项目自选。（#01 #06）

**Recall@K（自研实现口径）**
自研实现使用的指标，与 HR@K 在单目标下等价；`full` 表示全部 58,734 个物品做候选，`sampled` 表示 1 正 + N 随机负。（#06）

**median_rank**
所有用户目标名次的中位数，比均值抗极端值。1M 上 pool_only 口径从 3,542 降到 1,057。（#06 #08）

**MRR（Mean Reciprocal Rank）**
$\frac{1}{|U|}\sum 1/\mathrm{rank}_u$。本仓库的评测函数里一起输出，但结论主要看 HR / NDCG。（#06）

**sampled / full（候选口径）**
同一模型的两套候选集：sampled 是 1 正 + N 随机负（数字好看），full 是全库精确检索（业务真实场景）。只报一个都会自我欺骗。（#06）

## 口径与统计

**coverage（覆盖率）**
评测用户里目标物品真的在候选池内的比例。1M 上 valid 0.8021、test 0.8075。（#03）

**strict（口径）**
全部评测用户做分母，库外目标强制算未命中。理论上限就是覆盖率，永远到不了 1.0。（#06）

**pool_only（口径）**
只统计目标在 660,000 池内的用户。它与 strict 是**同一次排名换分母**，满足 `strict = coverage × pool_only`。（#06）

**库外（out-of-pool）**
目标物品不在候选池里的用户。1M test 有 3,774 个，strict 口径下必然算未命中。（#03）

**warm / cold（候选）**
warm 指 `re-id > 0`、能走与训练一致的表驱动编码路径的候选（511,029 个）；cold 指 `re-id = 0`、只能回退 dict 版编码的候选（148,971 个）。（#03）

**re-id（重编码 id）**
`indexer` 把原始 `creative_id` 重编码后的整数 id，范围 `1..itemnum`，0 是 padding。`item_feat_dict` 的 key 就是它。（#03）

**retrieval_id**
候选在 `candidate.parquet` 里的**检索下标**，与行序不同（实测同位率仅 0.1448）。评测时必须按它对齐 `cand_emb`。（#06）

**同位率**
`retrieval_id` 与文件行序相同的比例。1M 候选池实测 0.1448，也就是约 85% 行序错位。（#06）

## 模型与训练

**InfoNCE**
把"当前用户 × 正样本"当唯一正确类别的对比损失，1 正 + N 负 + 温度 $T$。本仓库默认 1024 负、$T=0.07$。（#05）

**温度（temperature, T）**
InfoNCE 里 logits 的除数。$T$ 越小分布越尖，模型越关注最难的负样本。（#05）

**负采样（negative sampling）**
从 `[1, itemnum]` 均匀取负样本，并按 forbid 掩码排除用户历史与正样本。必须与正样本走同一条物品编码路径。（#05）

**假负例（false negative）**
随机采到的"其实是用户会点击的物品"。本仓库用 forbid 掩码排除历史与正样本，自检里重叠数为 0。（#05）

**DataLoader worker / fork**
PyTorch 用 fork 出子进程并行取数据。子进程只共享父进程 fork 那一刻的内存状态，父进程之后的改动它看不见。（#05）

**COW（Copy-on-Write，写时复制）**
fork 后父子进程共享内存页，任一方写入才复制整页。12 个 worker 各复制 3.5GB 就是 COW 造成的 OOM。（#05）

**persistent_workers**
让 worker 跨 epoch 复用、不重新 fork。代价是子进程不会同步父进程 `set_users` 之类的改动，所以最终改为每轮重建 DataLoader。（#05）

**InfoNCE / BCEWithLogits**
两套训练目标：自研用 InfoNCE（对比学习），官方 `baseline_2025` 用 BCEWithLogits + 官方负采样。不可混着比。（#05）

## 语义 ID

**SID（Semantic ID，语义 ID）**
把物品内容向量量化成的一串离散码，如 `(c1, c2, c3)`。它是生成式推荐的"物品词表"。（#02）

**RQ-VAE（Residual Quantized VAE）**
用多本码本逐层量化残差的向量量化自编码器。第 $l$ 层量化的是上一层剩下的残差。（#02）

**码本（codebook）与码字（codeword）**
每层一本码本，大小默认 256；每个码字是一个可学习的向量。3 层 256 的定义空间是 $256^3 \approx 1.68\times10^7$。（#02）

**残差（residual）**
$\mathbf{r}_l = \mathbf{r}_{l-1} - \mathbf{e}_{l,c_l}$。下一层只负责"上一层的码字还没解释掉的那部分"。（#02）

**commitment loss**
强制编码器输出贴近所选码字的损失项，系数 $\beta$。本仓库实现里用 `0.25 × commit`。（#02）

**前缀树约束解码（trie-constrained decoding）**
用前缀树把"不可能对应真实物品"的码组合整枝剪掉，保证生成结果可落回物品集合。（#02 #09，**本仓库未实现**）

**TIGER**
把语义 ID 当 token、用生成模型直接"生成下一件商品"的路线代表作。本仓库只造了码，没有生成器。（#01 #02）

## 推荐系统

**召回 / 粗排 / 精排**
三段漏斗：召回从全库粗筛（重召回率），粗排小模型砍量，精排深模型定排序。本仓库基线属于召回。（#01）

**双塔（two-tower）**
用户侧与物品侧各一个编码器、只靠向量内积交互的结构。好处是物品向量可离线建索引。（#01）

**SASRec（Self-Attentive Sequential Recommendation）**
因果掩码 Transformer + 末位隐状态预测下一件物品的序列推荐骨架，本仓库基线的直系祖先。（#01 #09）

**HSTU（Hierarchical Sequential Transduction Unit）**
面向生成式推荐的序列转导结构，笔记里 OnePiece 的 40 层就是它。用于理解"4 倍差距"的结构来源。（#09）

**cold start（冷启动）**
没有历史交互的物品/用户。本仓库的 cold 候选（`re-id = 0`）只能回退 dict 版编码。（#03）

## 工程与评测

**等价性验证（equivalence check）**
新旧两条实现处理同一批真实输入，逐元素比 `max|diff|`。本仓库用它证明了"表驱动 = `feat2emb`"。（#04）

**稳定排序（stable sort）**
同分时保持既有顺序的排序。评测统一用 `np.lexsort((rid, -score))`，不用 `np.argsort`。（#06）

**乐观并列（optimistic tie-breaking）**
排名公式 `1 + #{score > target}` 在同分时把目标算最前。在"同分按 retrieval_id 升序"的约定下与稳定排序一致。（#06）

**NaN 守卫**
目标分数非有限时直接判未命中并打 WARN。否则 `(score > NaN)` 恒 False，rank 会退化成 1。（#06）

**离线代理评测（offline proxy evaluation）**
用自己的切分与候选池估一个接近线上的数字。不能代表官方榜名次，只能与同口径数字比较。（#08）

**数据泄漏（data leakage）**
训练集里混进了评测目标时刻之后的信息。本仓库用时间边界断言（自研）与 `cut_pos` 核查（1M）防它。（#03 #07）

## 资源

**mm_emb（多模态向量）**
物品的内容向量，默认特征 ID 81、32 维。1M 候选池里命中 635,719 / 660,000。（#03）

**feat2emb**
官方实现里"逐样本、逐特征查 dict 再拼张量"的函数（`model.py:227`），也是 3.8 s/step 的性能热点。（#04）

**定长表 + gather**
把 dict 预计算成 numpy 表，用一次整数索引取特征；单算子从 2065 ms 降到 2 ms（1332×），`max|diff| = 0`。（#04）
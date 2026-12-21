# 外部资源导读

**这个站不写教科书。** 协同过滤、Transformer 结构、生成式推荐范式这些"系统教材"内容，
已经有比我们写得更好的中文材料——去读它们，别在这里重造一遍。

这个站只保留一样东西：**在 TencentGR-1M 上真的跑过一遍的那部分**——
五个能让你"指标看起来还行但其实什么都没学到"的坑、strict / pool_only 双口径评测、
以及 10–20 轮的实测曲线。

## 三种读法，对号入座

| 你的目的 | 怎么读 |
|---|---|
| 只想把这个仓库跑起来 | 跳过理论，直接看 [03 数据集](/guide/03-dataset) → [04 代码走读](/guide/04-baseline-code)，外部只配**官方数据集卡**和**官方 baseline 仓库** |
| 想补理论基础 | **小麦书**第 4、7 章打底，**torch-rechub** 的 TIGER 复现说明配着第 02 章看 |
| 想选题 / 写综述 | 直接读 ACM RecSys 那篇 tutorial，LLM 路线、语义 ID 路线、扩散路线一次看全 |

## 资源表（按建议顺序）

| 资源 | 链接 | 读它解决什么 | 建议顺序 |
|---|---|---|---|
| 小麦书 fun-rec（datawhalechina） | [github.com/datawhalechina/fun-rec](https://github.com/datawhalechina/fun-rec) | 级联架构 → 生成式范式的中文系统教材；第 4 章「生成式推荐基础 / 物品 Token 化」、第 7 章「OneRec 等端到端生成」 | 第 1 个读 |
| torch-rechub 中文文档 | [github.com/datawhalechina/torch-rechub](https://github.com/datawhalechina/torch-rechub) | 有「TIGER 复现说明」和 RQVAE 模型页，讲清语义 ID 两阶段与 Trie 受限束搜索，带可运行代码 | 与本站第 1、2 章配套 |
| 官方论文（TAAC2025） | [arxiv.org/abs/2604.04976](https://arxiv.org/abs/2604.04976) | 赛题、数据集构造、评测协议的一手定义 | 读数据集之前 |
| 官方数据集卡 | [huggingface.co/datasets/TAAC2025/TencentGR-1M](https://huggingface.co/datasets/TAAC2025/TencentGR-1M) | 字段语义、规模、模态构成 | 与本站第 3 章配套 |
| 官方 baseline 仓库 | [github.com/TencentAdvertisingAlgorithmCompetition/baseline_2025](https://github.com/TencentAdvertisingAlgorithmCompetition/baseline_2025) | 我们要复现的那份代码（commit `c4481fb`） | 与本站第 4 章配套 |
| Snap GRID | [github.com/snap-research/GRID](https://github.com/snap-research/GRID) | 语义 ID 流水线的工业级参考实现（文本 embedding → SID → 生成） | 第 2 章延伸 |
| RecBole | [github.com/RUCAIBox/RecBole](https://github.com/RUCAIBox/RecBole) | 94 个模型的统一实现与 benchmark，练手 / 对照用 | 需要时查 |
| 生成式推荐综述（ACM RecSys tutorial） | [dl.acm.org/doi/pdf/10.1145/3701716.3715856](https://dl.acm.org/doi/pdf/10.1145/3701716.3715856) | 《Generative Recommendation Models: Progress and Directions》把 LLM 路线、语义 ID 路线、扩散路线一次看全 | 想选题时读 |

> 表中判断是"读完值不值"的一句话结论，不是内容摘要。**本站不复制、不翻译这些材料正文**，
> 也不维护镜像；链接失效时以各项目主页为准。
> ACM 那条在浏览器里可能需要机构网络（脚本抓取会被挡，属正常）。

## 逐个说清：读哪几章、解决什么问题

<a id="fun-rec"></a>
### ① 小麦书 fun-rec —— 打地基

- **读哪几章**：第 4 章（生成式推荐基础、物品 Token 化）、第 7 章（OneRec 等端到端生成）。
- **解决什么**：把"召回 / 粗排 / 精排的级联架构"和"生成式范式"这两件事讲成一个连续的故事。
  本站默认你已经知道这些，所以第 01 章只讲那个外站不讲的**分母口径**问题。
- **和本站的分工**：教材讲"应该怎么做"，本站讲"这份数据上实际怎么做、哪里会错"。

<a id="torch-rechub"></a>
### ② torch-rechub —— 语义 ID 的工程细节

- **读哪几篇**：TIGER 复现说明、RQVAE 模型页。
- **解决什么**：语义 ID 的两阶段（先量化造码、再当 token 生成）与 Trie 受限束搜索的具体实现。
  本站第 02 章只讲**这个仓库的 RQ-VAE 实现到哪一步、哪一步没做**，不重讲训练细节。
- **注意**：那里的代码是通用实现；本仓库的 `rqvae_semantic_id.py` 为了避开"每次前向重跑 kmeans"的开销，
  改成了"自编码预训练 → 隐空间残差 kmeans → 冻结码本微调"三步走，细节见第 02 章。

<a id="paper"></a>
### ③ 官方论文（TAAC2025）—— 协议的唯一真源

- **什么时候读**：看第 03 章之前。数据集怎么构造、评测协议怎么定义，以这篇为准。
- **解决什么**：本站所有口径讨论（660,000 候选池、覆盖率、HR@10 / NDCG@10 / Score 权重）都该能在这篇里找到出处；
  我们做的是"把它跑一遍并记录踩到的坑"，不是重新定义协议。
- **注意**：论文里的数字是官方描述，和本站 10 轮实测的 `0.017868` 不是同一件事。

<a id="dataset"></a>
### ④ 官方数据集卡 —— 字段语义

- **什么时候读**：与第 03 章同时读。字段名、规模、模态构成以卡片为准。
- **解决什么**：`indexer`、`item_feat`、`candidate` 这些表里到底存了什么，看卡片比猜快。
- **注意**：数据**不入库**（无再分发许可且体积过大），本站只讨论字段含义，不提供数据。

<a id="baseline"></a>
### ⑤ 官方 baseline 仓库 —— 我们要复现的那份代码

- **什么时候读**：第 04 章之后、自己动手改之前。
- **解决什么**：`feat2emb`、`fill_missing_feat`、`VQEmbedding.forward` 这些"官方也会静默失效"的实现细节，
  全部来自这份代码。对照着读，你会明白本站第 07 章的坑为什么都不报错。
- **注意**：我们复现的是 commit `c4481fb`，外层自己写了时间划分与评测；官方仓库一个字节没改（笔记 §1）。

<a id="grid"></a>
### ⑥ Snap GRID —— 工业级语义 ID 流水线

- **什么时候读**：读完第 02 章、想看看"完整版"长什么样的时候。
- **解决什么**：从文本 embedding 到 SID 再到生成模型的完整链路，比本仓库"只造码"多出来的部分都在这里。
- **注意**：它是通用内容推荐场景，和广告场景的特征体系不同，别照搬超参。

<a id="recbole"></a>
### ⑦ RecBole —— 对照与练手

- **什么时候读**：需要横向对照、或想快速试一个经典模型时。
- **解决什么**：94 个模型的统一实现与 benchmark，用来回答"这个想法在标准数据集上有没有用"。
- **注意**：它的评测协议和本比赛不同（候选集、指标口径都不一样），**数字不能跨库比**。

<a id="tutorial"></a>
### ⑧ 生成式推荐综述（ACM RecSys tutorial）—— 选题地图

- **什么时候读**：要决定"下一步做什么"的时候。
- **解决什么**：把 LLM 路线、语义 ID 路线、扩散路线放进同一张地图，讲清各自的瓶颈。
- **注意**：tutorial 的覆盖面广但深度有限；具体实现还是要回到对应论文与代码。

## 和本站章节怎么配

| 本站章节 | 配哪个外部资源 | 为什么 |
|---|---|---|
| [01 推荐系统基础](/guide/01-recsys-101) | [小麦书](#fun-rec) | 召回/排序的分工与指标定义，书里讲得比我们细 |
| [02 语义 ID 与 RQ-VAE](/guide/02-semantic-id) | [小麦书](#fun-rec) 第 4 章 + [torch-rechub](#torch-rechub) | 语义 ID 两阶段与 Trie 解码的实现细节在外面 |
| [03 数据集](/guide/03-dataset) | [数据集卡](#dataset) + [官方论文](#paper) | 字段语义与协议以官方为准 |
| [04 代码走读](/guide/04-baseline-code) | [官方 baseline](#baseline) | 要对照源码时看原仓库 |
| [05 训练](/guide/05-training) | 无（本站独有） | COW/OOM 与每轮重置的复盘是这份数据的现场记录 |
| [06 评测](/guide/06-evaluation) | 无（本站独有） | 双口径与三个评测坑是外站不讲的 |
| [07 排查手册](/guide/07-debug-playbook) | [官方 baseline](#baseline) | 坑都在官方实现里，对照读更清楚 |
| [08 结果](/guide/08-results) | [官方论文](#paper) | 协议定义只能以论文为准 |
| [09 下一步](/guide/09-next-steps) | [tutorial](#tutorial) | 选题地图 |

**来源**：外部链接由本项目外部核查后收录；表中判断基于阅读，不引用原文。站内数字仍以
`docs/NOTES_official_1m.md` 与 `docs/NOTES_fixes.md` 为唯一真源。
# LLMRec：从序列召回到语义 ID 生成

📖 学习网站：https://city-go.github.io/llmrec/

基于腾讯 TCGR822 数据的推荐系统实验仓库。包含两条技术路线（连续向量检索 / 语义 ID 生成）、
可直接运行的基线实现、可复现的自检脚本，以及配套的实验记录。

- 代码：数据管线、模型、训练、离线评测、推理产物生成
- 记录：修复日志与官方基线的实跑报告，均在 `docs/`
- 原则：所有指标改动必须能被一个可执行的自检复现，不靠主观判断

---

## 1. 仓库内容

| 部分 | 说明 |
|---|---|
| 基线实现 | 4 层 4 头 Transformer + InfoNCE 的序列召回基线，端到端可跑 |
| 数据管线 | 时间划分、防泄漏、样本构造、负采样、特征查表 |
| 评测 | Recall@K / NDCG@K，同时给出「采样候选」与「全库候选」两种口径 |
| 自检 | `selfcheck.py`（需数据）与 `tests/test_core.py`（纯逻辑） |
| 语义 ID | RQ-VAE 把多模态向量量化成 3 段码，作为可选特征接入（默认关） |
| 实验记录 | `docs/NOTES_fixes.md`、`docs/NOTES_official_1m.md` |

### 文档索引

| 文档 | 记录什么 |
|---|---|
| `docs/NOTES_fixes.md` | 接手基线后修掉的 8 个问题：路径、历史截断、ID 空间混用、训练/推理结构不一致、缺失的预测文件、外部检索依赖、评测口径、多模态特征失效 |
| `docs/NOTES_official_1m.md` | 官方 `baseline_2025` 在 TencentGR-1M 上的实跑：配置与数据口径、三段迁移、`feat2emb` 等价性优化、OOM 复盘、并列与 NaN 的评测坑、泄漏核查、当前结果与未解决问题 |
| `README.md`（本文） | 仓库定位、数据结构、算法说明、启动方式、结果汇总 |

---

## 2. 数据集

数据来源为 TCGR822 提供的 1k 样本与 1M 核心表，**不入库**（无再分发许可，且体积过大），
需自行放置或通过 `TRAIN_DATA_PATH` 指向。

```
TencentGR_1k/
├─ seq.jsonl              # 每行一个用户的行为序列
├─ seq_offsets.pkl        # 每行字节偏移，用于随机读
├─ indexer.pkl            # wuid / creative_id / 特征值 → 重编码 id
├─ item_feat_dict.json    # item re-id → 特征字典
└─ creative_emb/          # 多模态向量，如 emb_81_32.pkl
```

**关键约定**

- `item_feat_dict.json` 的 key 是**重编码后的 item re-id**，不是原始 `creative_id`。
  用 `creative_id` 查表会静默得到空字典，负样本特征全部退化为缺省值。
- 划分：用全局时间戳的 85% / 90% 分位点切两条边界，训练集严格早于验证边界；
  每个用户只取一个目标，历史窗口严格只含目标时间之前的交互。
- 1M 数据的划分与候选池口径见 `docs/NOTES_official_1m.md`（94.5 万训练用户、66 万候选）。

---

## 3. 算法

### 3.1 路线 A：序列编码 + 向量检索（已实现）

1. 物品塔：`item id 嵌入` + `14 个稀疏特征嵌入` + `32 维多模态向量（线性投影）` 拼接，过 MLP 得到物品向量。
2. 序列编码：拼上用户画像 token 与位置编码，送入 4 层 4 头 Transformer（因果掩码）。
3. 取末位隐状态并 L2 归一化，得到用户意图向量 `q`。
4. 候选物品过同一物品塔，得到向量矩阵 `V`。
5. 打分：`q · v_i`（内积即余弦），取 top-K。
6. 训练目标：InfoNCE，1 正 + 1024 随机负，温度 0.07。

输出为物品排序，等价于在连续空间做最近邻检索。

### 3.2 路线 B：语义 ID 生成（部分实现）

1. 物品的多模态向量经 RQ-VAE 3 级残差量化（码本 256×3），得到 3 个整数码。
2. 训练目标改为逐段交叉熵，让模型生成码序列。
3. 推理时用前缀树约束解码，保证生成的码组合对应真实物品。

当前仅完成第 1 步（造码），码序列自回归生成未实现。

### 3.3 两条路线对比

| | A 连续向量检索 | B 语义 ID 生成 |
|---|---|---|
| 输出形态 | 向量相似度排序 | 离散码序列 |
| 候选空间 | N 个真实物品，检索 O(N) | 256³ 种组合，需前缀树投影回真实物品 |
| 训练目标 | InfoNCE 对比学习 | 逐段交叉熵 |
| 冷启动 | 有新物品特征即可编码 | 需先量化出码并处理码冲突 |
| 可解释性 | 弱 | 强（码有层级语义） |
| 工程复杂度 | 低 | 高（码本 + 生成模型 + 约束解码） |
| 与 LLM 的关系 | 间接（可作软前缀） | 直接（生成式推荐主线） |

### 3.4 默认超参

| 参数 | 默认值 |
|---|---|
| batch size | 32 |
| learning rate | 1e-3（AdamW，cosine，min 1e-6，weight decay 0.01） |
| 结构 | 4 层 4 头，hidden 64，RMSNorm |
| 负样本 | 1024，温度 0.07 |
| 轮数 / 种子 | 10 / 2026（确定性开启） |
| 选轮 | 按 valid NDCG@10 |

全部超参以 `tcgr_config.py` 为唯一真源，训练与推理共用；实际生效值会写入权重目录的 `config.json`。

---

## 4. 快速开始

### 4.1 环境

```bash
conda create -n llmrec python=3.11 -y
conda activate llmrec
pip install -r requirements.txt
python tools/gpu_check.py          # 无 GPU 可用 CPU 跑通，仅速度慢
```

### 4.2 最小验证（不训练）

```bash
python -m unittest discover -s tests -v   # 纯逻辑单测，无需数据
python selfcheck.py --device cpu          # 数据管线自检：截断/泄漏/负采样/可复现
```

`selfcheck.py` 输出 JSON 证据，最后一行为 `SELFCHECK PASS` 或 `FAIL`。

### 4.3 训练

```bash
bash run_baseline.sh
TRAIN_DATA_PATH=/path/to/TencentGR_1k GPUS=0 EPOCHS=10 bash run_baseline.sh
```

### 4.4 评测与推理

```bash
bash run_infer.sh    # 生成召回产物（内部补齐预测文件）
bash run_eval.sh     # 采样候选 + 全库候选两种口径
python eval_offline.py --ckpt-dir output_v2/checkpoints/baseline --split test --device cuda
```

### 4.5 可选：RQ-VAE 语义 ID

```bash
bash run_rqvae.sh
python main.py ... --use_rqvae 1 --run_name baseline_rqvae
```

默认 `--use_rqvae 0`，基线行为与原始对比学习实现完全一致。

### 4.6 产物

```
output_v2/checkpoints/<run_name>/
├─ model.pt          # 最佳轮权重
├─ config.json       # 实际生效的全部参数
├─ metrics.json      # 最终指标 + 每轮历史 + 耗时/显存
└─ split_report.json # 时间边界与样本量
output_v2/logs/train_<run_name>.jsonl
```

### 4.7 数据流

```
seq.jsonl ─┐
indexer.pkl ─┤
item_feat_dict.json ─┼─► Corpus ─► 时间划分 ─► 样本(历史/目标/特征)
seq_offsets.pkl ─┤                    │
creative_emb/ ──┘                     └─► 特征查表 ─► 负采样(排除历史与正样本)
                                             │
                            DataLoader ─► BaselineModel ─► InfoNCE ─► 反传
                                             └─► 每轮评估 ─► 最佳轮 ─► 最终评测
```

---

## 5. 实验结果

### 5.1 自研实现（1k 样本）

条件：test = 576 用户；4 层 4 头，hidden 64，1024 负样本，T=0.07，seed 2026，10 轮。

| 实验 | 最佳轮 | 参数 | 耗时 | 采样候选(1+1024) | 全库候选(58,734) |
|---|---|---|---|---|---|
| 基线（多模态开） | 3 | 12.65M | 56.7s | R@10 0.0122 / R@50 0.0521 | R@10 0.0017 / R@50 0.0052 |
| 基线（多模态关） | 2 | 12.65M | 57.1s | R@10 0.0243 / R@50 0.0729 | R@10 0.0000 / R@50 0.0052 |
| 接入 RQ-VAE 语义 ID | 3 | 12.71M | 63.4s | R@10 0.0191 / R@50 0.0660 | R@10 0.0035 / R@50 0.0087 |
| 语义 ID 自回归生成 | 待测 | — | — | — | — |
| LLM 直接推荐 | 待测 | — | — | — | — |

**读数说明**

- 两种候选口径必须一起看：`sampled` 随机基线 R@10≈0.0098，`full` 随机基线 R@10≈0.00017。
- 576 用户样本量太小，单个命中即影响 R@10 约 0.0017，多模态开/关的差异在噪声内，不下结论。
- 同配置连跑两次指标逐位相同、`model.pt` md5 一致，可复现性已验证。
- 存在明显过拟合：训练 loss 10 轮内从 6.9 降到 0.91，valid NDCG@10 第 3 轮见顶即回落。

### 5.2 官方 baseline_2025（TencentGR-1M）

1 层 1 头、hidden 32、259.7M 参数、batch 2048、66 万候选，指标为官方口径 HR@10 / NDCG@10 / Score。
修复三处实现问题（每轮训练用户集恢复、候选编码与训练侧对齐、候选按 `retrieval_id` 而非行序填充）后，
续训到 20 轮（best=ep19；ep11 起从 ep10 权重续训、优化器状态重置）：

| 口径 | HR@10 | NDCG@10 | Score | median_rank | 分母 |
|---|---|---|---|---|---|
| strict（库外入分母） | 0.030762 | 0.014696 | 0.019676 | 1,920 | 19,602 |
| pool_only（仅池内用户） | **0.038097** | **0.018200** | 0.024368 | 964 | 15,828 |

**对照公开水位**：第三方复现的官方 baseline NDCG@10 ≈ 0.0179（池内口径），我们 **0.018200**，基本持平；
进前 10% 的队伍约 0.0746，OnePiece（初赛第 10，40 层 HSTU+MoE）0.0721 —— 这 4 倍差距靠加轮数填不了。
**10→20 轮仅 +1.86%，已收敛；差距在容量不在轮数。**

完整曲线（20 轮 × 双口径）、口径定义、OOM 复盘与三个评测坑见
[`docs/NOTES_official_1m.md`](docs/NOTES_official_1m.md)。

> 注意：5.1 与 5.2 的数据、模型、候选池、指标定义均不同，**数字不可互相比较**。

---

## 6. 已知限制与待办

- [x] 官方基线：修复每轮用户集恢复与候选编码路径，重新跑通 3 轮并产出有效指标
- [ ] 官方基线：延长轮数（3 → 6/10）与放大容量（hidden / 层数），后者属改口径需另开实验
- [ ] RQ-VAE 码本质量：32 维向量在 3×256 下相对重建误差约 0.85，偏高
- [ ] 语义 ID 作为特征的增益：当前差异在噪声内，需更大评测集
- [ ] 多模态特征的实际贡献：覆盖率已从 0 修到 55289/58734，是否提升排序质量未定
- [ ] 负采样策略：目前仅均匀随机负样本，难负例 / in-batch 负样本未试
- [ ] 语义 ID 自回归生成：3 段码作为 token 逐段生成 + 前缀树约束解码
- [ ] LLM 直接推荐：行为序列转自然语言 prompt 做指令微调，或将 `q` 作为软前缀
- [ ] 规模化检索：候选到百万级时精确检索不可行，需 HNSW / IVF-PQ（替换 `tcgr_eval.topk_ids()`）
- [ ] 更强的序列建模：长序列、时间间隔、行为类型（曝光 vs 点击）显式建模

---

## 7. 数据与权重不入库

- 原始数据由比赛方提供，无公开再分发许可。
- 数据集解压后 13 GB 起，checkpoint 数十 MB，放进 Git 会永久留在历史里。
- `.gitignore` 已排除 `*.pkl / *.jsonl / *.fbin / *.pt / output*/ / logs/ / creative_emb/`，
  仓库只保留代码、脚本、配置、测试与文档。

复现请按第 2 节放置数据后运行 `run_baseline.sh`。

---

## 8. 链接

- 本仓库：https://github.com/CiTY-GO/llmrec
- 官方基线实跑记录：[`docs/NOTES_official_1m.md`](docs/NOTES_official_1m.md)
- 修复笔记：[`docs/NOTES_fixes.md`](docs/NOTES_fixes.md)
- PyTorch：https://github.com/pytorch/pytorch
- scikit-learn（RQ-VAE 的 KMeans 初始化）：https://github.com/scikit-learn/scikit-learn

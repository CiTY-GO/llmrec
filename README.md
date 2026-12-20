# LLMRec · 从序列召回到生成式推荐

我最初接触推荐系统，是从腾讯多模态生成式推荐比赛（TCGR822）的那份 1k 样本基线代码开始的。
它给了我一个很具体的问题：**给一个用户最近的一串行为，怎么猜他下一次会点什么？**

代码能跑，但跑出来的数字我不太敢信——后来花了一段时间逐行核对，改掉了 8 个会让指标"看起来还行但模型其实没学到东西"的问题，
过程记在 [`docs/NOTES_fixes.md`](docs/NOTES_fixes.md)。这个仓库就是那份能复现、能自检、能继续往下做实验的版本。

它同时也是我学习 LLMRec 的长期草稿本：从最朴素的「连续向量检索」开始，一步步走到「语义 ID 生成」，
再看能不能让 LLM 直接参与推荐。

---

## 一条序列，两条路线

先编一条交互序列（物品名和 ID 都是虚构的，只为说明流程）：

| 时间 | 行为 | 物品 |
|---|---|---|
| 05-03 12:10 | 曝光 → 点击 | 公路骑行头盔 · 黑白 |
| 05-03 12:12 | 点击 | 骑行手套 · 均码 |
| 05-03 12:31 | 曝光，未点击 | 山地车平踏 |
| 05-04 08:05 | 点击 | 夜骑前灯 800lm |
| 05-04 08:06 | 点击 | 骑行眼镜 · 偏光 |
| 05-04 08:07 | **？** | ← 这一行就是要预测的 |

同样一条序列，两种完全不同的解题思路。

### 路线 A：把它压成一个向量，然后去检索（本仓库已实现）

1. 序列里每个物品先过一遍「物品塔」：把 `item id 嵌入` + `14 个稀疏特征嵌入` + `32 维多模态向量（线性投影后）` 拼起来，过一层 MLP，得到 64 维物品向量。
2. 再加上用户画像 token 和位置编码，整条序列喂进 **4 层 4 头 Transformer**（因果掩码，只能看左边）。
3. 取**最后一个位置**的隐状态并 L2 归一化，得到一个向量 `q`——可以理解成"这个用户此刻的意图"。
4. 把全部 58734 个候选物品过同一个物品塔，得到向量矩阵 `V`。
5. 算 `q · v_i`（已经归一化，内积就是余弦相似度），排序取 top-K。
6. 训练目标用 InfoNCE：让真实的下一个物品相似度高于 1024 个随机负样本，温度 0.07。

一句话：**在连续空间里做最近邻检索**。输出是"物品排序"。

### 路线 B：把它变成一个码序列，然后逐段生成（本仓库只做到"造码"这一步）

1. 先给每个物品学一个「语义 ID」：把 32 维多模态向量用 3 级残差量化压成 3 个整数，
   比如「公路骑行头盔」= `(7, 188, 37)`——每一段码代表一个层级的语义（大类 / 细类 / 具体款）。
2. 训练时不再比较相似度，而是让模型"写"出这 3 个数：先出 `7`，再出 `188`，再出 `37`。
3. 推理时用约束解码（前缀树 / trie）保证生成的三元组一定对应一个真实存在的物品，否则会生成"不存在的货"。

一句话：**在离散 token 空间里做自回归生成**。输出是"码序列"，再映射回物品。

### 两条路线到底差在哪

| | A 连续向量检索 | B 语义 ID 生成 |
|---|---|---|
| 输出形态 | 向量相似度排序 | 离散码序列 |
| 候选空间 | 就是 N 个真实物品，检索一遍 O(N) | 256³ 种码组合，需要用前缀树投影回真实物品 |
| 训练目标 | InfoNCE 对比学习 | 逐段交叉熵（预测下一段码） |
| 冷启动 | 物品塔吃特征，新物品只要有特征就能编码 | 新物品要先量化出码，还要处理码冲突 |
| 可解释性 | 弱（只有相似度数值） | 强（每段码有层级语义） |
| 工程复杂度 | 低，一个向量库就够 | 高：码本 + 生成模型 + 约束解码 |
| 和 LLM 的关系 | 间接，可以把 `q` 当 prompt 的软前缀 | 直接，生成式推荐 / LLM 推荐的主线 |

我目前的进度是：**A 已经跑通并有了可复现的指标；B 只完成了第一步（RQ-VAE 造码），
码序列自回归生成还没做——清单里标「待测」的就是这块。**

---

## 仓库里有什么（建议阅读顺序）

跟着数据走的顺序读，比按文件名读更容易理解。

| # | 文件 | 看什么 |
|---|---|---|
| 1 | `tcgr_config.py` | 所有超参的唯一真源；训练和推理共用同一份参数定义，杜绝两边漂移 |
| 2 | `tcgr_paths.py` | 路径怎么从代码目录推导出来，以及为什么写入要限制在仓库内 |
| 3 | `dataset.py` | 时间划分、样本构造、负采样、特征查表——数据管线的全部逻辑 |
| 4 | `model.py` | 物品塔 / 用户塔、4 层 4 头 Transformer、InfoNCE 的打分方式 |
| 5 | `main.py` | 训练循环、按 valid NDCG@10 选最佳轮、日志与 checkpoint 落盘 |
| 6 | `tcgr_eval.py` | 两种候选集口径的评分与排名计算（全库精确检索 / 采样） |
| 7 | `tcgr_metrics.py` | Recall@K / NDCG@K 的最小实现，可以单独读 |
| 8 | `eval_offline.py` | 独立命令行评测入口，用训练好的权重复算一遍指标 |
| 9 | `infer.py` | 推理：出 `fbin/u64bin` 召回产物，替代外部 ANNS 二进制 |
| 10 | `make_predict_files.py` | 重建推理需要的预测文件与真值文件 |
| 11 | `rqvae_semantic_id.py` + `model_rqvae.py` | 路线 B 的第一步：把多模态向量量化成 3 段语义码（**可选，默认关**） |
| 12 | `selfcheck.py` | 需要数据的端到端自检：历史截断、防泄漏、负采样、可复现 |
| 13 | `tests/test_core.py` | 不需要数据的单元测试，CI 里直接跑 |
| 14 | `collect_report.py` | 把多次实验的 `metrics.json` 汇总成一张表 |
| 15 | `run_*.sh` / `verify_copy.sh` | 一键脚本与副本一致性核验 |

## 数据流

```
seq.jsonl ──┐
indexer.pkl ─┤
item_feat_dict.json ─┼─► dataset.Corpus ──► 时间划分 ──► 样本(历史/目标/特征)
seq_offsets.pkl ─┤                          │
creative_emb/ ──┘                           └─► 特征查表(向量化) ──► 负采样(排除历史/正样本)
                                                  │
                              ┌───────────────────┘
                              ▼
              DataLoader ──► BaselineModel(物品塔 + 4层4头 Transformer)
                              │
                              ├─► InfoNCE(1 正 + 1024 负, T=0.07) ──► 反传
                              │
                              └─► 每轮评估(采样候选) ──► 最佳轮存档 ──► 最终 full + sampled 评测
```

推理侧：

```
测试集 ──► make_predict_files.py ──► predict_seq.jsonl / predict_set.jsonl / 真值
             └─► infer.py ──► query.fbin + embedding.fbin + id.u64bin ──► 精确 top-K
                                                                          └─► eval_offline.py
```

---

## 快速开始

### 1. 环境

```bash
conda create -n llmrec python=3.11 -y
conda activate llmrec
pip install -r requirements.txt

# 确认 GPU 状态（没 GPU 也能用 CPU 跑通，只是慢）
python tools/gpu_check.py
```

只装 `torch / numpy / tqdm` 就能跑基线；`scikit-learn` 只有开启 RQ-VAE 时才需要。

### 2. 放数据

数据来自 TCGR822 的 1k 样本，**不入库**（见下方说明）。按下面的结构放，或者用 `TRAIN_DATA_PATH` 指到任意位置：

```
llmrec/
├─ TencentGR_1k/
│  ├─ seq.jsonl              # 每行一个用户的行为序列
│  ├─ seq_offsets.pkl        # 每行的字节偏移，用于快速随机读
│  ├─ indexer.pkl            # wuid / creative_id / 特征值 → 重编码 id
│  ├─ item_feat_dict.json    # item re-id → 特征字典（key 是 re-id，不是原始 id）
│  └─ creative_emb/          # emb_81_32.pkl 等多模态向量
└─ 代码...
```

> ⚠️ 有一个很容易踩的坑：`item_feat_dict.json` 的 key 是**重编码后的 item re-id**，
> 不是原始 `creative_id`。用 `creative_id` 去查会静默拿到空字典，负样本特征全部退化成缺省值。
> 详见 [`docs/NOTES_fixes.md`](docs/NOTES_fixes.md) 第 3 条。

### 3. 最小验证（不训练）

```bash
# 纯逻辑单测，不需要数据
python -m unittest discover -s tests -v

# 数据管线自检，需要数据：历史截断 / 防泄漏 / 负采样 / 可复现 / 配置一致性
python selfcheck.py --device cpu
```

`selfcheck.py` 会打印一份 JSON 证据，最后一行是 `SELFCHECK PASS` 或 `FAIL`。

### 4. 训练基线

```bash
# 一键（4 层 4 头 / 1024 负样本 / T=0.07 / 固定种子 2026 / 10 轮）
bash run_baseline.sh

# 想换数据目录、卡号或轮数
TRAIN_DATA_PATH=/path/to/TencentGR_1k GPUS=0 EPOCHS=10 bash run_baseline.sh

# 或者完全手动
python main.py --batch_size 32 --lr 0.001 --num_epochs 10 \
  --hidden_units 64 --num_blocks 4 --num_heads 4 --dropout_rate 0.3 --norm_type rmsnorm \
  --optimizer adamw --weight_decay 0.01 --lr_scheduler cosine --min_lr 1e-6 \
  --clip_norm 1.0 --l2_emb 1e-5 --mm_emb_id 81 \
  --temperature 0.07 --num_negatives 1024 --seed 2026 --device cuda --deterministic 1 \
  --run_name baseline
```

产物默认落在 `output_v2/`：

```
output_v2/checkpoints/<run_name>/
├─ model.pt          # 最佳轮权重（按 valid NDCG@10 选）
├─ config.json       # 实际生效的全部参数，推理读它
├─ metrics.json      # 两种口径的最终指标 + 每轮历史 + 耗时/显存
└─ split_report.json # 时间边界与样本量
output_v2/logs/train_<run_name>.jsonl   # 每步 loss/loss_main/loss_ssl + 每轮汇总
```

### 5. 评测

```bash
# 推理产物（内部会先补预测文件）
bash run_infer.sh

# 统一离线评测：同时给出「采样候选」和「全库候选」两个口径
bash run_eval.sh

# 也可以直接指定某个 run
python eval_offline.py --ckpt-dir output_v2/checkpoints/baseline --split test --device cuda
```

### 6. 可选：RQ-VAE 语义 ID

```bash
bash run_rqvae.sh                              # 生成 rqvae/semantic_id.json
python main.py ... --use_rqvae 1 --run_name baseline_rqvae   # 把语义 ID 当特征接进去
```

默认 `--use_rqvae 0`，**基线行为与原 Transformer 末位对比学习完全一致**。

---

## 已经测出来的数字

下面这张表是我在自己机器上跑出来的，可以当作"这条路能走通"的参考，但**请自己复现一遍**——
数据没入库，版本、机器、torch 版本都会影响结果。

条件：TCGR822 1k 样本；test = 576 个用户；4 层 4 头，hidden=64，1024 负样本，T=0.07，seed=2026，10 轮。

| 实验 | 最佳轮 | 参数 | 耗时 | 显存峰值 | 采样候选(1+1024) | 全库候选(58734) |
|---|---|---|---|---|---|---|
| 基线（多模态开） | 3 | 12.65M | 56.7s | 591.9 MiB | R@10 **0.0122** / R@50 **0.0521** / N@10 0.0091 / N@50 0.0178 | R@10 0.0017 / R@50 0.0052 |
| 基线（多模态关，消融） | 2 | 12.65M | 57.1s | 591.9 MiB | R@10 0.0243 / R@50 0.0729 / N@10 0.0130 / N@50 0.0229 | R@10 0.0000 / R@50 0.0052 |
| 接入 RQ-VAE 语义 ID | 3 | 12.71M | 63.4s | 644.8 MiB | R@10 0.0191 / R@50 0.0660 / N@10 0.0116 / N@50 0.0214 | R@10 0.0035 / R@50 0.0087 |
| 语义 ID 自回归生成 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| LLM 直接推荐 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

**怎么读这张表**

- **两种候选口径必须一起看。** `sampled` 是 1 正 + 1024 随机负，随机就能拿到 R@10≈0.0098；
  `full` 是全部 58734 个物品精确检索，随机只有 R@10≈0.00017。
  只报 `sampled` 会严重高估，只报 `full` 又看不出训练有没有起效。
- **576 个用户太少。** 单个命中事件就让 R@10 变动约 0.0017，所以"多模态开 vs 关"那两行的差异
  完全在噪声范围内，我不认为能据此判断多模态有没有用。这也是把它标成待测的原因。
- **可复现性我实际验证过**：同配置连跑两次，指标逐位相同，`model.pt` 的 md5 也相同。
- **明显过拟合**：10 轮内训练 loss 从 6.9 掉到 0.91，但 valid NDCG@10 在第 3 轮见顶就回落。
  继续加 epoch 没有意义，方向应该是数据量和正则。

> 这里**没有**引用任何历史成绩当基线。仓库接手时那些 `hr_at_10` 之类的数字来自已经丢失的代码版本，
> 口径不明，拿来做对比没有意义——原因写在 [`docs/NOTES_fixes.md`](docs/NOTES_fixes.md) 的日志版本一节。

---

## 学习清单

### 已实现

- [x] **Transformer 末位对比学习基线**：4 层 4 头，hidden=64，InfoNCE（1024 负样本，T=0.07），固定种子可复现
- [x] **时间划分 + 防泄漏**：全局时间分位点切边界，训练集严格早于验证边界；每个用户只取一个目标，不跨目标复用未来行为
- [x] **可复现的自检**：`selfcheck.py` 把「历史截断 / 泄漏 / 负采样 / 可复现 / 配置一致性」变成可执行断言
- [x] **统一离线排名评估**：Recall@K / NDCG@K，同时输出采样候选与全库候选两个口径
- [x] **RQ-VAE 语义 ID 可选接入**：3 级残差量化（256×3），作为稀疏特征注入，默认关闭
- [x] **去掉对外部 ANNS 二进制的依赖**：改成进程内精确余弦检索，结果可复现

### 待验证

- [ ] **RQ-VAE 码本质量**：32 维向量在 3×256 下相对重建误差约 0.85，偏高。需要更长训练 / 更大码本 / 更多层级，再判断语义 ID 是否真的够用
- [ ] **语义 ID 作为特征的增益**：目前的差异在噪声内，需要更大的评测集
- [ ] **多模态特征的实际贡献**：覆盖率已从 0 修到 55289/58734，但"有没有用"还没结论
- [ ] **负采样策略**：现在只有均匀随机负样本，难负例 / in-batch 负样本还没试

### 未来计划

- [ ] **语义 ID 自回归生成**：把 RQ-VAE 的 3 段码当成 token，训一个逐段生成的模型，推理时用前缀树约束解码
- [ ] **LLM 直接推荐**：把用户行为序列拼成自然语言 prompt，做指令微调；或用 `q` 作为软前缀接到 LLM 上
- [ ] **规模化检索**：候选从 5.8 万涨到百万级时，精确检索撑不住，换 HNSW / IVF-PQ（只需替换 `tcgr_eval.topk_ids()`）
- [ ] **更强的序列建模**：长序列、时间间隔特征、行为类型（曝光 vs 点击）的显式建模

---

## 数据与权重为什么不入库

- 原始数据是比赛方提供的样本和行为日志，**没有公开再分发许可**，放上来对谁都不好。
- 这份基线即使只训 10 轮，checkpoint 也有几十 MB；数据集解压后 13 G 起。
  用 Git 存二进制会永久留在历史里，删都删不干净（除非重写历史）。
- 所以 `.gitignore` 把 `*.pkl / *.jsonl / *.fbin / *.pt / output*/ / logs/ / creative_emb/` 之类全部挡掉，
  仓库里只有代码、脚本、配置、测试和文档。

如果你要复现：自己把数据按第 2 步的结构放好，跑 `run_baseline.sh` 即可。

## 关于副本

改这种"原版不能动"的基线时，我的习惯是先把原始目录整体复制一份，在副本里改，
再用 `verify_copy.sh` 证明副本干净（文件数、字节数、md5 一致，且副本里没有软链接——
软链接会把训练时的写入穿透回原始目录）：

```bash
bash verify_copy.sh /path/to/original /path/to/copy
```

---

## 链接

- 本仓库：https://github.com/CiTY-GO/llmrec
- PyTorch：https://github.com/pytorch/pytorch
- scikit-learn（RQ-VAE 的 KMeans 初始化用）：https://github.com/scikit-learn/scikit-learn

有问题或想一起做语义 ID 生成这部分，欢迎提 issue。
---

## 官方基线对照

- 官方 `baseline_2025` 在 TencentGR-1M 上的实跑记录（三段迁移、OOM 复盘、`feat2emb` 等价性、并列与 NaN 的评测坑、泄漏核查）：[`docs/NOTES_official_1m.md`](docs/NOTES_official_1m.md)

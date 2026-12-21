# 02 · 语义 ID 与 RQ-VAE

这一章回答三个问题：为什么生成式推荐非要离散 token、残差量化到底在量化什么、
以及本仓库的 RQ-VAE 实现**到哪一步为止**——最后这一点必须说准，因为它决定你能从这个仓库里学到什么。

## 1. 为什么需要离散 token

生成式模型的基本动作是"预测下一个 token"。要让它推荐商品，商品就得先变成一个 token 序列。
用连续向量不行，原因有三条，都很实际：

1. **解码需要约束**。语言模型可以吐出词表里任意一个 token，但商品只有有限个合法组合。
   离散码才能用前缀树（trie）把非法组合整枝剪掉；连续向量空间没法"剪枝"。
2. **和语言模型共用接口**。离散码可以当普通词表处理，还能和文本 token 拼在同一个序列里。
3. **码有层级语义**。第 1 段码大致对应粗粒度品类，第 2、3 段逐步细化，这让"生成"有了可解释的结构。

代价同样明显：量化会丢信息。本仓库 `README.md` §6 的已知限制里就写着
"32 维向量在 3×256 下相对重建误差约 0.85，偏高"。**这是量化本身的损失，不是 bug。**

## 2. RQ-VAE 的残差量化

普通 VQ 只有一本码本，一个向量量化一次，误差就那样了。残差量化（Residual Quantization）
用**多本码本逐层逼近残差**：

设编码器输出 $\mathbf{z} \in \mathbb{R}^{d}$，第 $l$ 层码本 $\{\mathbf{e}_{l,k}\}_{k=1}^{K}$：

$$
\mathbf{r}_0 = \mathbf{z},\qquad
c_l = \arg\min_{k}\ \lVert \mathbf{r}_{l-1} - \mathbf{e}_{l,k}\rVert_2^2,\qquad
\mathbf{r}_l = \mathbf{r}_{l-1} - \mathbf{e}_{l,c_l}
$$

重建就是把各层选中的码向量加回去：

$$
\hat{\mathbf{z}} = \sum_{l=1}^{L} \mathbf{e}_{l,c_l}
$$

于是每个物品拿到一个**长度为 $L$ 的整数元组** $(c_1, c_2, \ldots, c_L)$，这就是语义 ID。
训练目标是重建 + 码本承诺（commitment）：

$$
\mathcal{L}
= \underbrace{\lVert \mathbf{x} - \mathrm{dec}(\hat{\mathbf{z}})\rVert_2^2}_{\text{重建}}
+ \beta \underbrace{\lVert \mathbf{z} - \mathrm{sg}(\hat{\mathbf{z}})\rVert_2^2}_{\text{commitment}}
$$

$\mathrm{sg}(\cdot)$ 是 stop-gradient，让码本只跟着重建目标走、不反向拉扯编码器。
代码里的实现就是"残差递推"这一件事，`model_rqvae.py` 的 `RQ.quantize()`：

```python
# model_rqvae.py:318-335（节选）
res_emb = data.detach().clone()
vq_emb_aggre = torch.zeros_like(data)
for i in range(self.num_codebooks):
    vq_emb, _semantic_id = self.vqmodules[i](res_emb)
    res_emb -= vq_emb          # 下一层量化的是这一层的残差
    vq_emb_aggre += vq_emb     # 累计量化结果
    semantic_id_list.append(_semantic_id.unsqueeze(dim=-1))
```

注意 `res_emb -= vq_emb` 这一行：**第 2 层看到的不是原向量，而是第 1 层没解释掉的那部分**。
这就是"残差"两个字的全部含义。

## 3. 本仓库的实现路径

整体形状是这样：

```mermaid
graph TD
  A["物品多模态向量 emb_81（32 维）"] --> B["RQEncoder：32 → 512 → 256 → 64<br/>（线性 + ReLU）"]
  B --> C["隐空间 z ∈ R^64"]
  C --> D["第 1 层：最近邻选码 c1<br/>残差 r1 = z - e(1,c1)"]
  D --> E["第 2 层：对 r1 选码 c2<br/>残差 r2 = r1 - e(2,c2)"]
  E --> F["第 3 层：对 r2 选码 c3"]
  F --> G["SID = (c1, c2, c3)<br/>写入 semantic_id.json"]
  F --> H["z_hat = e1 + e2 + e3<br/>RQDecoder 解码回 32 维"]
  H --> I["stats.json：recon_mse / recon_rel_err / 码本使用率"]
  G --> J["dataset.py 注册为稀疏特征<br/>feature id 90 / 91 / 92"]
```

`rqvae_semantic_id.py` 里的 `train_rqvae()` 分三步走，这一步的选择值得注意：

| 步骤 | 做什么 | 为什么这么绕 |
|---|---|---|
| 1 | 只训练 encoder / decoder 自编码（`steps // 2` 步） | 先把隐空间练到一个"能装信息"的状态 |
| 2 | 在隐空间上逐层跑 **kmeans（50 轮）**初始化码本 | 避免随机初始化码本几乎全空 |
| 3 | **冻结码本**，用 `recon + 0.25 × commit` 微调 encoder/decoder | 跳过"每次前向都重建码本"的开销 |

第 3 步的注释写得很直白（`rqvae_semantic_id.py:53-57`）：

> 这样避免了官方 VQEmbedding.forward 每次前向都重跑 kmeans 的开销。

对照 `model_rqvae.py:231` 的官方写法，`VQEmbedding.forward()` 里第一行就是 `self._create_codebook(data)`——
**每个 batch 前向都重跑一遍 kmeans**。这在参考代码里能跑，但放到 4,783,154 个 item 的量级上是不现实的。
本仓库因此没有直接用 `VQEmbedding.forward`，而是走上面三步。

### 导出与接入

`export_semantic_ids()` 写出三个文件，并顺手记录质量指标：

- `semantic_id.json`：`item re-id → [c1, c2, c3]`
- `stats.json`：`recon_mse`、`recon_rel_err`（$=\sqrt{\mathrm{mse}} / \mathrm{rms}(x)$）、
  每层码本的 `used_codes` / `usage_ratio` / `perplexity`、`dedup_semantic_ids`（有多少个不同 SID）
- `rqvae.pt`：encoder / decoder / 码本

接入侧在 `dataset.py:_inject_rqvae_features()`：把 SID 注册成 3 个新的稀疏特征，
前缀是 `FEATURE_PREFIX = "9"`（注释说明"和原有 100~122 不冲突；实际 ID 为 90,91,92"），
码值 +1 后存进查表数组（0 留给缺省值）。模型侧一行都不用改——这是"稀疏特征"这条路最大的好处。

### 码本大小的取舍

默认 `3 × 256`，组合数 $256^3 = 16{,}777{,}216$，远大于物品总数（1k 数据是 58,734 量级）。
所以：

- **太大**：码本利用率低，大量码字从没被选中；`dedup_semantic_ids` 会接近物品数，
  但稀有码字学不好，反而增加"生成出非法组合"的概率。
- **太小**：重建误差压不下去，SID 就不足以区分细粒度商品。
- **层数与码本大小是两件事**：层数决定"能逼近多细"，码本大小决定"每层有多少格子"。

记 `stats.json` 里的 `perplexity` 与 `usage_ratio` 就是用来判断"这本码本是不是白建了"的。

## 4. 明确没做的部分

写这一节是为了防止误解。本仓库**只完成了造码**，下面这些明确未实现：

| 能力 | 状态 | 依据 |
|---|---|---|
| 三层残差量化、导出 SID、作为稀疏特征接入 | 已实现 | `rqvae_semantic_id.py`、`dataset.py:_inject_rqvae_features` |
| 以 SID 为 token 的**自回归生成** | **未实现** | `README.md` §3.2："当前仅完成第 1 步（造码），码序列自回归生成未实现" |
| 逐段交叉熵训练目标 | **未实现** | 同上（`README.md` §3.3 把它列为路线 B 的训练目标） |
| 前缀树约束解码 | **未实现** | 同上；`README.md` §6 待办里也列着 |
| SID 作为特征带来的增益 | 未定论 | `README.md` §6："当前差异在噪声内，需更大评测集" |

所以路线 B 在这个仓库里是"半个零件"：量化器有了，生成器没有。
把它当成一个可替换的特征工程模块是合适的；当成生成式推荐系统就不合适了。

## 验收

- [ ] 能解释为什么生成式推荐需要离散 token（至少说出"前缀树约束"这一条）
- [ ] 能写出残差量化的递推式，并解释第 $l$ 层量化的是「上一层的残差」
- [ ] 能说清本仓库的 RQ-VAE 实现到哪一步、哪一步明确没做
- [ ] 能说出"冻结码本 + 隐空间 kmeans 初始化"是为了绕开什么开销

**来源**：`README.md` §3.2、§3.3、§6；`rqvae_semantic_id.py`（`train_rqvae`、`export_semantic_ids`、
`FEATURE_PREFIX`）；`model_rqvae.py`（`RQEncoder`、`VQEmbedding.forward`、`RQ.quantize`、`RQVAE`）；
`dataset.py:_inject_rqvae_features`。
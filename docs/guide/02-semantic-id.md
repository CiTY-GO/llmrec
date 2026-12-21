# 02 · 语义 ID 与 RQ-VAE（导读）

一句话：生成式推荐要先把物品变成**离散 token**，而本仓库只做完了"造码"这一半。
RQ-VAE 的训练细节、Trie 受限解码去[外部资源](/reference/external)读，这里只讲**代码里到底实现了什么**。

## 1. 为什么非要离散 token

三句话说完：

1. **解码要能剪枝**。离散码可以用前缀树（trie）把"不对应真实物品"的组合整枝剪掉，连续向量做不到。
2. **要能和语言模型共用接口**。码可以当普通词表 token，和文本拼进同一个序列。
3. **码带层级语义**。第 1 段码大致是粗品类，第 2、3 段逐步细化。

教材式推导请去[小麦书第 4 章「生成式推荐基础 / 物品 Token 化」](/reference/external#fun-rec)。

## 2. 残差量化：只需要记住一条递推

设编码器输出 $\mathbf{z}$，第 $l$ 层码本为 $\{\mathbf{e}_{l,k}\}$：

$$
\mathbf{r}_0 = \mathbf{z},\qquad
c_l = \arg\min_k \lVert \mathbf{r}_{l-1} - \mathbf{e}_{l,k}\rVert_2^2,\qquad
\mathbf{r}_l = \mathbf{r}_{l-1} - \mathbf{e}_{l,c_l}
$$

重建是把各层码字加回去：$\hat{\mathbf{z}} = \sum_{l=1}^{L}\mathbf{e}_{l,c_l}$。
**第 $l$ 层量化的是上一层没解释掉的残差**——`model_rqvae.py` 里就是这两行：

```python
# model_rqvae.py:324-328
vq_emb, _semantic_id = self.vqmodules[i](res_emb)
res_emb -= vq_emb          # 下一层量化的是这一层的残差
vq_emb_aggre += vq_emb
```

## 3. 本仓库实现到哪一步

```mermaid
graph TD
  A["emb_81（32 维）"] --> B["RQEncoder：32 → 512 → 256 → 64"]
  B --> C["第 1 层选码 c1，残差 r1"]
  C --> D["第 2 层对 r1 选码 c2"]
  D --> E["第 3 层对 r2 选码 c3"]
  E --> F["SID = (c1, c2, c3) → semantic_id.json"]
  E --> G["z_hat = e1+e2+e3 → RQDecoder 解码回 32 维"]
  F --> H["接入 dataset：稀疏特征 90 / 91 / 92"]
```

`rqvae_semantic_id.py` 的 `train_rqvae()` 分三步，第二步是**为了绕开官方写法的开销**：

| 步骤 | 做法 | 为什么 |
|---|---|---|
| 1 | 只训 encoder/decoder 自编码 | 先把隐空间练到"能装信息" |
| 2 | 隐空间上逐层 kmeans（50 轮）初始化码本 | 避免随机码本几乎全空 |
| 3 | 冻结码本，`recon + 0.25 × commit` 微调 | 避开"每次前向都重跑 kmeans" |

对照 `model_rqvae.py:231`：官方 `VQEmbedding.forward()` 第一行就是 `self._create_codebook(data)`，
**每个 batch 前向都重跑一遍 kmeans**。放到 4,783,154 个 item 的量级上不现实，所以本仓库绕开了它。

导出时会顺手写质量指标：`recon_mse`、`recon_rel_err`、每层码本 `used_codes` / `perplexity`、
`dedup_semantic_ids`。接入侧在 `dataset.py:_inject_rqvae_features()`，模型侧一行不用改。

## 4. 码本大小的取舍

默认 `3 × 256`，组合空间 $256^3 \approx 1.68\times10^7$，远大于物品数。
太小压不下重建误差，太大则大量码字从没被选中、稀有码学不好——所以要看 `stats.json` 的
`perplexity` 与 `usage_ratio` 判断"这本码本是不是白建了"。
`README.md` §6 也如实写着：32 维向量在 3×256 下相对重建误差约 **0.85**，偏高。

## 5. 明确没做的部分

| 能力 | 状态 |
|---|---|
| 三层残差量化、导出 SID、作为稀疏特征接入 | 已实现 |
| 以 SID 为 token 的**自回归生成** | **未实现**（`README.md` §3.2 原文） |
| 逐段交叉熵训练目标 | **未实现** |
| 前缀树约束解码 | **未实现** |
| SID 作为特征带来的增益 | 未定论（差异在噪声内，需更大评测集） |

所以路线 B 在这个仓库里是"半个零件"：量化器有了，生成器没有。当成特征工程模块合适，当成生成式推荐系统不合适。

## 6. 想系统学这一块

去读[小麦书第 4 章](/reference/external#fun-rec)打底，再配[torch-rechub](/reference/external#torch-rechub)
的「TIGER 复现说明」与 RQVAE 模型页——那里有语义 ID 两阶段与 Trie 受限束搜索的可运行代码。
想看看工业级完整流水线，读 [Snap GRID](/reference/external#grid)。

## 验收

- [ ] 能说出为什么生成式推荐需要离散 token（至少说清"前缀树剪枝"这一条）
- [ ] 能解释第 $l$ 层量化的是上一层的残差
- [ ] 能说清本仓库的 RQ-VAE 到哪一步、哪一步明确没做
- [ ] 能说出"冻结码本 + 隐空间 kmeans 初始化"是为了绕开什么开销

**来源**：`README.md` §3.2、§3.3、§6；`rqvae_semantic_id.py`（`train_rqvae`、`export_semantic_ids`、
`FEATURE_PREFIX`）；`model_rqvae.py`（`VQEmbedding.forward`、`RQ.quantize`）；`dataset.py:_inject_rqvae_features`。
# 10 · 模型解剖：259.7M 参数都花在哪了

这一页拆的是 **官方 baseline（10 轮 best 权重，20 轮续训即以它为起点）**：
`runs/full_opt4/ckpt/best.pt`。20 轮续训 `runs/full_opt5` 已完成（best = ep19），
但本页只解剖这个 ep10 权重，不引用续训结果。
权重 1,038,633,137 字节 = 990.5 MiB。
解剖全程在 CPU 上做，只读权重，没有碰 `runs/full_opt5`，也没有占用 GPU1。

所有数字来自一次实测，原始记录在
[`analysis/model_anatomy.json`](https://github.com/CiTY-GO/llmrec/blob/main/analysis/model_anatomy.json)
和 [`analysis/REPORT.md`](https://github.com/CiTY-GO/llmrec/blob/main/analysis/REPORT.md)。
每张表都标了来源：**实测**、**前向 hook** 还是**解析推导**；没测的就写「未测」。

> 本页文件名编号是 10（不改动已有 00–09 的 URL），侧边栏按阅读顺序放在 04 之后、05 之前。

## 拆解图：把 259.7M 参数摞成一摞板子

<ClientOnly><ModelDissection /></ClientOnly>

<p class="chart-caption">
这是本页的主视觉：自下而上 6 摞板子——embedding 查表区（24 张表，每块板高 ∝ 该表参数量）→ gather / concat 连接带 →
itemdnn + userdnn → Transformer 块（1 层 1 头）→ LayerNorm → 输出向量与 660,000 个候选点积。
拖拽旋转、滚轮缩放、拖动「拆开」滑杆把层拉开；悬停或点击任意一块板子，浮层会给出模块名、参数量、占比、形状和它在 forward 里做什么。
「真实比例」下板高 ∝ 参数量：item_emb 一根柱子顶天，矩阵乘和 LayerNorm 薄得像纸——<strong>这不是渲染 bug，是 99.9876% / 0.0123% 的真相</strong>；
「对数比例」下高度改为 ∝ log10(参数量)，让每一层都看得见，但浮层里的数字仍然是真实值。
数字全部来自 <code>analysis/model_anatomy.json</code>；候选池 660,000 来自 <code>docs/NOTES_official_1m.md</code> §1。
</p>

## 1. 一句话结论

259,654,720 个参数里，**259,622,496 个（99.9876%）是 embedding 查表**；
真正参与矩阵乘的权重只有 **32,032 个（0.0123%）**；LayerNorm 还剩 192 个。
每步前向 **29.39 GFLOP**，按 A100 FP32 规格 19.5 TFLOPS 折算约 **1.5 ms**；
但训练实测每步 **2.087 s**，光是特征拼装（`feat2emb`）在 CPU 上三次调用就要 **4.63 s**。
**算力不在矩阵乘上，GPU 才会长期 0%。**

| 类别 | 参数量 | 占比 | 在 forward 里做什么 |
|---|---|---|---|
| embedding 查表（item / user / pos / 21 张 sparse） | 259,622,496 | 99.9876% | 只做 gather：按 index 取一行，不做乘法 |
| 矩阵乘权重（itemdnn + userdnn + 4 个 attention 线性层 + 2 个 1×1 conv + emb_transform） | 32,032 | 0.0123% | 真正参与 matmul / conv |
| LayerNorm | 192 | 0.0001% | 逐元素缩放，也不是矩阵乘 |
| **合计** | **259,654,720** | **100%** | 与训练日志的 259.7M 差 **−0.0174%** |

为什么参数这么多、算得却这么少？因为**参数量由词表决定，不由层数决定**：

- `item_emb` 词表 4,783,155 行 × 32 维 = **153,060,960** 个参数，占 58.9479%；
  每一步只查 2,048 × 101 个位置，一张 4.78M 行的表也只被摸到 20 万行。
- 单张 `sparse_emb.121` 词表 2,135,892 行 × 32 = **68,348,544** 个参数，占 26.3229%；
  它是一张稀疏特征表，不是网络层。
- `user_emb` 1,001,846 行 × 32 = **32,059,072** 个参数，占 12.3468%。
- 三张表加起来已经 97.6%；剩下的 20 张 sparse 表、`pos_emb` 和整个 Transformer 一起不到 2.4%。

**表大不等于算得多。** 本页用两种画法把这条结论画出来：上面按层拆，下面按面积拆。

## 2. 面积比例视角（为什么看起来是一整块）

> 同一批数字的另一种画法：上面那张 3D 拆解图按**层**拆，回答「层是怎么串起来的」；这一节按**面积**拆，回答「谁占大头」。
> 两种图都保留，因为它们各自容易误导人的地方正好相反——等比面积图会把 0.0123% 画成一条看不见的线，层叠图会把 99.9876% 压缩成一根柱子。

<ClientOnly><ParamTreemap /></ClientOnly>

<p class="chart-caption">
面积 = 参数量，按 module 分组。数据：<code>analysis/model_anatomy.json</code> 的
<code>by_module</code> / <code>groups</code>。图中那一条橙色是「矩阵乘权重」合计 32,032 个（0.0123%）——
在 688px 宽的比例尺下不到 0.1px。<strong>不是没画，是画了也看不见</strong>，这就是本页的结论。
悬停可看每一项的参数量与占比；「其余 18 张 sparse 表」= 21 张表减去 121 / 102 / 122 三张。
</p>

### Top 10 参数

<ClientOnly><TopParamBar /></ClientOnly>

<p class="chart-caption">
横轴是<strong>对数刻度</strong>：如果按线性画，第 4 名以后全部贴在 0 上，等于看不见。
前 5 名里 4 张是查表；唯一进榜的网络层是 <code>itemdnn.weight</code>（32×480 = 15,360），
排第 10。数据：<code>analysis/model_anatomy.json</code> 的 <code>by_module</code>。
</p>

## 3. 层与形状

下表是一次真实前向的形状（CPU 假 batch **B=8, L=101**，末位 1 个 user token）。
来源列：**S** = state_dict 参数量实测；**F** = `register_forward_hook` 输出形状实测。

| 模块 | 类型 | 输出形状 | 参数量 | 占比 | 来源 |
|---|---|---|---|---|---|
| `item_emb` | Embedding | `[8,101,32]` | 153,060,960 | 58.9479% | S + F |
| `user_emb` | Embedding | `[8,101,32]` | 32,059,072 | 12.3468% | S + F |
| `sparse_emb.121` | Embedding | `[8,101,32]` | 68,348,544 | 26.3229% | S + F |
| `sparse_emb.102` | Embedding | `[8,101,32]` | 2,902,720 | 1.1179% | S + F |
| `sparse_emb.122` | Embedding | `[8,101,32]` | 2,909,440 | 1.1205% | S + F |
| `sparse_emb.106/107/108/110` | Embedding（array） | `[8,101,3,32]` → `.sum(2)` → `[8,101,32]` | 1,376 | 0.0005% | S + F |
| 其余 14 张 sparse 表 | Embedding | `[8,101,32]` | 333,888 | 0.1286% | S + F |
| `pos_emb` | Embedding | `[8,101,32]` | 6,496 | 0.0025% | S + F |
| `emb_transform.81` | Linear 32→32 | `[8,101,32]` | 1,056 | 0.0004% | S + F |
| `itemdnn` | Linear 480→32 | `[8,101,32]` | 15,392 | 0.0059% | S + F |
| `userdnn` | Linear 288→32 | `[8,101,32]` | 9,248 | 0.0036% | S + F |
| `attention_layers.0` | 1 头 self-attention | `[8,101,32]` | 4,224 | 0.0016% | S + F |
| `forward_layers.0` | FFN（2×Conv1d k=1） | `[8,101,32]` | 2,112 | 0.0008% | S + F |
| 3 个 LayerNorm | LayerNorm | `[8,101,32]` | 192 | 0.0001% | S + F |
| **合计** | | | **259,654,720** | **100%** | |

两个宽度是这样来的（都同时被 state_dict 形状和前向输入形状对上）：

- **itemdnn 输入 480 = 32 × 15**：13 个 item_sparse 特征 + `item_emb` 自身 + 1 个多模态特征 81；
  state_dict 里是 `itemdnn.weight (32, 480)`，pre-hook 抓到的输入是 `[8,101,480]`。
- **userdnn 输入 288 = 32 × 9**：4 个 user_sparse + `user_emb` 自身 + 4 个 user_array；
  state_dict 里是 `userdnn.weight (32, 288)`，pre-hook 抓到 `[8,101,288]`。

> **一个容易看漏的细节**：多模态特征 81 在这个实现里恒为零。
> `baseline_2025/dataset.py` 的 `fill_missing_feat` 用 int 的 `item_id` 去查
> `mm_emb_dict[feat_id]`，而 `load_mm_emb_from_parquet_folder` 写入的 key 是 `str(cid)`，
> 因此这个分支永远不命中；`code/train_offline.py` 的 `build_feature_tables` 注释也写明了这一点。
> 结果是 `emb_transform.81` 实际只输出 bias——它那 1,056 个参数不携带信息。
> 这不是本次新发现的 bug，是既有实现；它也不影响本页的参数/FLOPs 统计。

## 4. 一张图走完前向

```mermaid
graph TD
  S["user_item [B=2048, L=101]<br/>mask：1=item / 2=user"] --> TE["item_emb / user_emb 查表<br/>[B,L] → [B,L,32]"]
  F["22 个特征 index<br/>13 item_sparse + 4 user_sparse<br/>+ 4 user_array + 1 mm(81)"] --> LK["逐特征查表<br/>[B,L] → [B,L,32]<br/>array：[B,L,A,32] → sum(2)"]
  TE --> CI["item 侧 concat<br/>15 槽 × 32 = 480"]
  LK --> CI
  LK --> CU["user 侧 concat<br/>9 槽 × 32 = 288"]
  CI --> DI["itemdnn 480→32 + ReLU<br/>seq / pos / neg 各算 1 次"]
  CU --> DU["userdnn 288→32 + ReLU"]
  DI --> SUM["seqs_emb = item + user<br/>[B,L,32]"]
  DU --> SUM
  SUM --> POS["× √32 + pos_emb<br/>[B,L,32]"]
  POS --> ATT["1 层 1 头 attention<br/>hidden 32，因果掩码"]
  ATT --> FFN["FFN：2 个 1×1 Conv1d<br/>[B,L,32]"]
  FFN --> LN["last_layernorm<br/>取末位 → [B,32]"]
  LN --> DOT["与 660,000 候选做点积<br/>→ [B,660000] 分数"]
  TB["查表参数的大头<br/>item_emb 1.53 亿<br/>sparse_emb.121 0.68 亿<br/>user_emb 0.32 亿"] -.-> TE
  TB -.-> LK
```

这里没有出现「拼成 `[B,L,22,32]`」——**真实实现不是那个形状**。
特征按 token 类型分成了两摞：item 侧 15 个槽、user 侧 9 个槽，各自 concat 成 `[B,L,480]` /
`[B,L,288]`，过各自的 Linear 压回 `[B,L,32]` 后相加。22 个特征里不含 `item_emb` / `user_emb`
这两个 token 表，所以槽位总数是 15 + 9 = 24，不是 22。
这些形状都是第 3 节 hook 实测的，不是按公式画的。

## 5. 为什么 GPU 利用率长期是 0%

一步训练里，矩阵乘只占毫秒级，剩下都是 CPU 在准备数据。把实测和记录放在一起看：

| 项目 | 数值 | 来源 |
|---|---|---|
| 每步前向 FLOPs（B=2048） | **29,388,963,840**（29.39 GFLOP） | FlopCounterMode 实测 + SDPA/点积解析补齐 |
| 其中 `itemdnn`（3 次调用） | 19,063,111,680（64.9%） | 实测计数 |
| 其中 attention（4 个线性层 + SDPA） | 4,368,629,760（14.9%） | 实测 + 解析 |
| 每步 `feat2emb`（3 次，官方逐个 dict 版） | **4.626 s**（CPU，分析时训练并发） | 本次实测 |
| 训练日志里 `feat2emb` | **3.8 s/step**，占优化前 5.6 s/step 的 68% | `code/train_offline.py:80-81` 的 cProfile |
| 每步训练耗时（full_opt4） | 2.087 s（461 步/轮） | `RUN_NOTES.md` §2 |
| 有效算力 | 14.08 GFLOP/s | 29.39 GFLOP ÷ 2.087 s |
| 按 A100 FP32 19.5 TFLOPS 折算 | 1.5 ms | **规格换算，不是实测** |
| GPU1 利用率（21 s 采样，30 点） | 26 个点 = 0%，均值 6.2%，峰值 53% | `nvidia-smi` 只读采样 |

三个可以直接下的结论：

1. **一步 2.087 s，矩阵乘按规格只要 1.5 ms**，差约 1,400 倍。
   就算 GPU 只跑到 1 TFLOP/s（A100 的 1/20），29.39 GFLOP 也只要 **29.4 ms**，仍然差 70 倍。
   所以问题不是「GPU 算得慢」，是「GPU 大部分时间没有活干」。
2. **3.8 s 的 `feat2emb` 是官方原实现的实测**：每步 2,048×101 个 token × 22 个特征，
   逐元素从 dict 取值、pad、转 tensor。训练里后来换成了「定长表 + 一次 gather」，
   整步才降到 2.087 s；但 2.087 s 相对 1.5 ms 依然是 CPU/IO 主导。
3. **GPU 采样和这个判断一致**：21 秒里 26/30 个采样点是 0%，只有 4 个点冒到 37–53%。
   这不是 GPU 坏了，是每个 step 只有很短一段在算，其余时间在等 CPU 把下一个 batch 拼好。

顺带一个反直觉的分项：模型名字叫 Transformer，但 FLOPs 里 **`itemdnn` 占 64.9%**，
**attention 只占 14.9%**。原因很简单——`itemdnn` 对 seq、pos、neg 各算一次，
每次都是 `[B,L,480]→[B,L,32]`；而 hidden 只有 32、层只有 1 层，attention 反而很轻。

## 6. 复现

```bash
ssh ictgpu-a100
cd /home/ictgpu/chentianyu/TCGR822_a100

# 只读权重，全程 CPU；不要设 CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
  /usr/local/anaconda3/envs/dac_lora_quality/bin/python analysis/anatomy.py

# 产物：analysis/model_anatomy.json（约 40 KB）
# 权重：runs/full_opt4/ckpt/best.pt（1,038,633,137 B = 990.5 MiB），不入库
```

一次脚本只做四件事：

1. `torch.load(..., map_location="cpu", weights_only=False)`，确认是直接的 state_dict（48 个 tensor）；
2. 遍历 tensor 统计 `total_params`（先跟 259.7M 对账），并按模块分组；
3. 用 `item_emb` / `user_emb` / `sparse_emb.*` 的行数反推词表，按 22 个特征的清单重建
   `feature_types`，实例化 `BaselineModel` 并 `load_state_dict(strict=True)`；
4. 造 `B∈{8, 2048}`、`L=101` 的假 batch 跑前向：hook 抓形状、`FlopCounterMode` 数 FLOPs、
   各跑 3 次计时、读 `/proc/self/status` 的 `VmHWM` 记峰值内存。

脚本本身是一次性分析，只留在 A100 的 `analysis/` 下，不提交；仓库里保留它的产物 JSON 与 REPORT。
`FlopCounterMode` 在 CPU 上不统计 `scaled_dot_product_attention` 内部（实测为 0），
所以 SDPA 的两次大矩阵乘和最后的点积是按实测形状用公式补的，JSON 里单独标了字段。

## 7. 边界

- **这是官方 baseline 的官方结构**：1 层、1 头、hidden 32、maxlen 101、22 特征。
  仓库自研实现是 4 层、4 头、hidden 64，**两者不可混谈**；本页所有数字只属于前者。
- **FLOPs 有两种来源**：`FlopCounterMode` 实测（linear / conv）与解析补齐（SDPA、点积）。
  解析项在 JSON 里有 `sdpa_analytic_flops` / `dot_analytic_flops` 字段，没有混进实测值里冒充。
- **2.087 s/step 是训练侧记录**，不是本机复现；本机只测了 CPU 前向和 `feat2emb`，
  而且分析时 `full_opt5` 仍在跑，CPU 有竞争，测出来的时间偏慢。
- **20 轮续训（`runs/full_opt5`）已完成**；本页解剖的仍是 10 轮 best 权重，不引用它的任何结果。
- **ONNX 没导出成功**：默认环境缺 `onnxscript`；装上后 `torch.export` 仍然因为
  `forward()` 要吃 `list[list[dict]]` 的逐 token 特征而失败（`TypeError: missing a required argument: 'mask'`），
  `torch.fx` 兜底也停在 `'len' is not supported in symbolic tracing`。
  没有 `model.onnx`，所以也没有 Netron 可打开的文件。
- **权重与任何 `.onnx` 都没有进仓库**；仓库里只有 `analysis/model_anatomy.json` 和
  `analysis/REPORT.md` 两个小文件。

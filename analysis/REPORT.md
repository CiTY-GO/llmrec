# 官方 baseline 模型解剖报告（TencentGR-1M，259.7M 参数）

- 权重：`/home/ictgpu/chentianyu/TCGR822_a100/runs/full_opt4/ckpt/best.pt`
- 文件：1,038,633,137 字节（990.5 MiB），md5 `5060ba6e0ff72e7e9523079f1bb9e25c`，**不入库**
- 环境：user-Super-Server，CPU-only（`CUDA_VISIBLE_DEVICES=""`），torch 2.13.0+cu129，Python 3.12.14
- 模型实例化：CPU 上 `BaselineModel(...)` + `load_state_dict(strict=True)` 成功；48 个 tensor
- 产物：`analysis/model_anatomy.json`（40,592 字节）、本文件

> 全程没有碰 `runs/full_opt5`、没有 kill 训练、没有占用 GPU1。`full_opt5` 在整个分析期间仍在跑。

## 1. 一句话结论

259,654,720 个参数里 **259,622,496（99.98759%）是 embedding 查表**，
真正参与矩阵乘的权重只有 **32,032（0.012336%）**；
每一步前向 **29,388,963,840 FLOPs**（B=2048），按 A100 FP32 规格 19.5 TFLOPS 折算约 **1.51 ms**，
而训练实测每步 **2.087 s**。瓶颈不在矩阵乘。

## 2. 参数分布（state_dict 实测）

自检：259,654,720 vs 训练日志记录的 259,700,000，误差 **-0.0174%**（阈值 1%）。

| 组 | 参数量 | 占比 | tensor 数 |
|---|---|---|---|
| item_emb | 153,060,960 | 58.9479% | 1 |
| user_emb | 32,059,072 | 12.3468% | 1 |
| pos_emb | 6,496 | 0.0025% | 1 |
| sparse_emb（21 张表） | 74,495,968 | 28.6904% | 21 |
| emb_transform | 1,056 | 0.0004% | 2 |
| itemdnn | 15,392 | 0.0059% | 2 |
| userdnn | 9,248 | 0.0036% | 2 |
| attention（q/k/v/out） | 4,224 | 0.0016% | 8 |
| FFN（2 个 1×1 conv） | 2,112 | 0.0008% | 4 |
| norm（3 个 LayerNorm） | 192 | 0.0001% | 6 |

- embedding 合计：259,622,496（99.98759%）
- 矩阵乘权重合计：32,032（0.012336%）
- LayerNorm：192（0.000074%）

Top 10（按单个 tensor）：

| # | tensor | 形状 | 参数量 | 占比 |
|---|---|---|---|---|
| 1 | `item_emb` | 4783155×32 | 153,060,960 | 58.947883% |
| 2 | `sparse_emb.121` | 2135892×32 | 68,348,544 | 26.322858% |
| 3 | `user_emb` | 1001846×32 | 32,059,072 | 12.346809% |
| 4 | `sparse_emb.122` | 90920×32 | 2,909,440 | 1.120503% |
| 5 | `sparse_emb.102` | 90710×32 | 2,902,720 | 1.117915% |
| 6 | `sparse_emb.119` | 4192×32 | 134,144 | 0.051662% |
| 7 | `sparse_emb.120` | 3393×32 | 108,576 | 0.041816% |
| 8 | `sparse_emb.115` | 692×32 | 22,144 | 0.008528% |
| 9 | `sparse_emb.117` | 498×32 | 15,936 | 0.006137% |
| 10 | `itemdnn` | 32×480 | 15,360 | 0.005916% |

单张 `sparse_emb.121` 就占 26.32%：词表 2,135,892 行 × 32 维。
item_emb 词表 4,783,155 行，user_emb 词表 1,001,846 行。
完整 48 行在 `analysis/model_anatomy.json` 的 `by_module`。

## 3. 每层形状（前向实测）

方法：`register_forward_hook` 在 CPU 假 batch **B=8, L=101**（末位 1 个 user token）上抓第一次输出；
参数列来自 state_dict。array 特征的 hook 抓到的是 `.sum(2)` 之前的 `[8,101,3,32]`。

| 模块 | 类型 | 输出形状 | 参数量 | 占比 |
|---|---|---|---|---|
| `item_emb` | Embedding | [8,101,32] | 153,060,960 | 58.947883% |
| `user_emb` | Embedding | [8,101,32] | 32,059,072 | 12.346809% |
| `pos_emb` | Embedding | [8,101,32] | 6,496 | 0.002502% |
| `sparse_emb.121` | Embedding | [8,101,32] | 68,348,544 | 26.322858% |
| `sparse_emb.102` | Embedding | [8,101,32] | 2,902,720 | 1.117915% |
| `sparse_emb.122` | Embedding | [8,101,32] | 2,909,440 | 1.120503% |
| `sparse_emb.106/107/108/110` | Embedding (array) | [8,101,3,32] → sum(2) → [8,101,32] | 1,376 | 0.00053% |
| `其余 14 张 sparse 表` | Embedding | [8,101,32] | 333,888 | 0.128589% |
| `emb_transform.81` | Linear | [8,101,32] | 1,056 | 0.000407% |
| `itemdnn` | Linear(480→32) | [8,101,32] | 15,392 | 0.005928% |
| `userdnn` | Linear(288→32) | [8,101,32] | 9,248 | 0.003562% |
| `attention_layers.0` | FlashMultiHeadAttention | [8,101,32] | 4,224 | 0.001627% |
| `forward_layers.0` | PointWiseFeedForward | [8,101,32] | 2,112 | 0.000813% |
| `attention_layernorms.0` | LayerNorm | [8,101,32] | 64 | 0.000025% |
| `forward_layernorms.0` | LayerNorm | [8,101,32] | 64 | 0.000025% |
| `last_layernorm` | LayerNorm | [8,101,32] | 64 | 0.000025% |

`itemdnn` 的输入宽 **480 = 32 × 15**：13 个 item_sparse + item_emb 自身 + 1 个 mm(81)；
`userdnn` 的输入宽 **288 = 32 × 9**：4 个 user_sparse + user_emb 自身 + 4 个 user_array。
两个数都同时由 state_dict 形状（`itemdnn.weight (32,480)` / `userdnn.weight (32,288)`）与
前向 pre-hook 的输入形状（`[8,101,480]` / `[8,101,288]`）对上。

**冷知识（代码级事实）**：`baseline_2025/dataset.py:428-431` 的 `fill_missing_feat` 用 int 的
`item_id` 去查 `mm_emb_dict[feat_id]`，而 `load_mm_emb_from_parquet_folder`（同文件 58-80 行）
写入的 key 是 `str(cid)`，所以这个分支恒为 False。`code/train_offline.py`
`build_feature_tables` 的注释也写明「mm_emb 从未生效」。结论：`emb_transform.81` 实际只输出 bias；
这 1,056 个参数不参与有效信息流。这不是本次新增的 bug，是既有实现。

## 4. 前向 FLOPs（实测 + 标注的解析补齐）

`torch.utils.flop_counter.FlopCounterMode` 在 CPU 上实测只统计 matmul/conv；
`F.scaled_dot_product_attention` 在 CPU 走 composite 实现，计数器记 **0**。
所以 SDPA 的两次大矩阵乘用实测形状按 `2·2·B·H·L·L·head_dim` 补齐，点积同理，均标明为解析项。

| 项 | B=8 | B=2048 |
|---|---|---|
| FlopCounterMode 实测（linear + conv） | 104,251,392 | 26,688,356,352 |
| SDPA 解析补齐 | 10,445,824 | 2,674,130,944 |
| 点积解析 | 103,424 | 26,476,544 |
| **合计** | **114,800,640** | **29,388,963,840** |

B=2048 的分项（FLOPs 与占比）：

| 分项 | FLOPs | 占合计 |
|---|---|---|
| itemdnn（3 次：seq + pos + neg） | 19,063,111,680 | 64.865% |
| userdnn（1 次） | 3,812,622,336 | 12.973% |
| attention 4 个线性层 | 1,694,498,816 | 5.766% |
| attention 打分/加权（SDPA，解析） | 2,674,130,944 | 9.099% |
| emb_transform.81 | 1,270,874,112 | 4.324% |
| FFN 2 个 1×1 conv | 847,249,408 | 2.883% |
| 点积打分（解析） | 26,476,544 | 0.09% |

两个反直觉的点：

1. **itemdnn 占 64.86%**。它要对 seq（含 user）和 pos/neg 各算一次，共 3 次，
   输入宽 480；这是「特征拼接后压回 32」的投影，不是 Transformer。
2. 名字叫 Transformer，但 **attention（4 个线性层 + SDPA）只占 14.86%**；
   FFN 占 2.88%，emb_transform 占 4.32%。

## 5. 前向耗时与内存（CPU 实测）

| 批次 | 3 次耗时 (s) | 均值 (s) | 进程峰值 RSS |
|---|---|---|---|
| B=8 | 0.0148, 0.0149, 0.0149 | 0.0149 | 2590.8 MB |
| B=2048（训练同批大小） | 4.96, 4.879, 4.466 | 4.768 | 4768.8 MB |

- 计时为 `model.eval()` + `no_grad`，B=2048 的假 batch 构建耗时 20.13 s 不计入。
- **分析期间 full_opt5 仍在训练，CPU 有竞争**，所以这些数是偏慢的上界。
- 内存阶段：ckpt 载入后 1571.0 MB → 模型建好后 2564.9 MB
  → B=2048 假 batch 建好后 3579.4 MB → 结束 4996.1 MB。

单独测 `model.feat2emb`（官方逐个 dict 实现，未装表驱动版本）：

| 调用 | 实测 (s) | 说明 |
|---|---|---|
| seq（include_user=True） | [2.368, 2.416] → 均值 2.392 | 2,048×101 个 token × 22 特征 |
| pos（item-only） | [1.19, 1.045] → 均值 1.117 | 同样 2,048×101 |
| 3 次合计（seq + pos + neg） | **4.626** | 训练每步正好 3 次 |

训练日志里 cProfile 的数字是每步 **3.8 s**（占优化前 5.6 s/step 的 68%，`code/train_offline.py:80-81`）；
本次 CPU 复测 4.63 s，同一量级（并发 + 机器差异）。优化后整步降到 **2.087 s**（full_opt4 记录）。

## 6. GPU 为什么是 0%

21 秒只读采样（`nvidia-smi ... -lms 700`，30 个采样点/GPU，`full_opt5` 训练进行中）：

| GPU | 显存 | util=0 的采样点 | 非零采样点 | 均值 |
|---|---|---|---|---|
| GPU1（训练） | 10,369 MiB | 26/30 | 37, 45, 51, 53 | **6.2%** |
| GPU0 | 32 MiB | 30/30 | 无 | 0% |

对照：

| 项目 | 数值 | 来源 |
|---|---|---|
| 每步矩阵乘 FLOPs | 29,388,963,840 | FlopCounterMode 实测 + SDPA/点积解析 |
| 每步 feat2emb（3 次，CPU） | 4.626 s | 本次实测（并发下） |
| 每步训练 | 2.087 s | full_opt4 记录（461 步/轮） |
| 有效算力 | 14.08 GFLOP/s | 29.39 GFLOP ÷ 2.087 s |
| 按 A100 FP32 19.5 TFLOPS 折算 | 1.51 ms | 规格换算，非实测 |
| GPU1 平均利用率 | 6.2% | 21 s 采样 |

即：把矩阵乘放到 GPU 上，哪怕效率只有 1 TFLOP/s，也只要 **29.4 ms**；
一步却要 2.087 s。时间花在 CPU 侧：把 2,048×101 个 token 的 22 个特征
从 dict 取出来、pad、转 tensor、拼成 480/288 宽，再一次查表。**算力不在矩阵乘上。**

## 7. ONNX（失败，原文已记录）

- 默认训练解释器：`ModuleNotFoundError: No module named 'onnxscript'`（torch 2.13 的导出器依赖）
- 把 `onnxscript` + `onnx` 装到 `/tmp/onnx_pkg` 后重试：`TorchExportError`，
  exception summary 为 `TypeError: missing a required argument: 'mask'`；
  栈在 `torch/export/dynamic_shapes.py:738 _combine_args → inspect.signature.bind`。
  根因是 `forward()` 的输入包含 `list[list[dict]]` 的逐 token 特征字典（外加 numpy 拼装），
  `torch.export` 不能把非张量输入绑定进签名。
- `torch.fx.symbolic_trace` 兜底：`RuntimeError: 'len' is not supported in symbolic tracing by default`。
- **没有生成 model.onnx，Netron 没有文件可打开。** 要导出得先把 feat2emb 改成纯张量查表
  （训练侧的表驱动实现已是纯张量），这属于改实现，超出本次只读解剖。
- 原始日志：`analysis/onnx_retry.log`（A100 上）。

## 8. 复现

```bash
ssh ictgpu-a100
cd /home/ictgpu/chentianyu/TCGR822_a100
# 一次性脚本只在 A100 的 analysis/ 下，不入库
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
  /usr/local/anaconda3/envs/dac_lora_quality/bin/python analysis/anatomy.py
# 产物：analysis/model_anatomy.json（36 KB）
# 权重：runs/full_opt4/ckpt/best.pt（991 MiB），不入库
```

脚本做的事只有四步，照着 `analysis/REPORT.md` 可以重写：

1. `torch.load(..., map_location="cpu", weights_only=False)` → 直接 state_dict（OrderedDict，48 tensor）；
2. 遍历 tensor 统计 `total_params` 与按模块分组（先自检 259.7M）；
3. 用 `item_emb`/`user_emb` 行数与 `sparse_emb.*` 行数反推 `item_num`/`user_num`/`feat_statistics`，
   按 `code/train_offline.py` 的 22 特征清单重建 `feature_types`，实例化并 `load_state_dict(strict=True)`；
4. 假 batch `B∈{8,2048}`、`L=101` 跑前向：hook 抓形状、FlopCounterMode 数 FLOPs、3 次计时、
   `/proc/self/status` 的 `VmHWM` 记峰值。

## 9. 边界与未测

- 这是**官方 baseline 的官方结构**：1 层、1 头、hidden 32、maxlen 101。仓库自研实现是 4 层 4 头 hidden 64，
  两者不可混谈；本报告的所有数字只属于前者。
- FLOPs 的 SDPA 与点积是解析补齐（公式与形状已在 JSON 标注）；其余为实测。
- 没有测 GPU kernel 级耗时；2.087 s/step 是训练侧的墙钟记录，不是本机复现。
- 没有测 DataLoader / parquet 读取耗时；只测了 feat2emb（模型侧的特征拼装）。
- ONNX 未产出；没有做导出所需的重构。
- 权重文件与任何 `.onnx` 都没有进入仓库。

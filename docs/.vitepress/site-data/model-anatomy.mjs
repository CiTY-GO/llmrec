// 由 analysis/model_anatomy.json 生成（本次实测），数字只改 JSON，不要手改这里。
export const TOTAL_PARAMS = 259654720
export const PARAM_SPLIT = {
  "embedding_params": 259622496,
  "embedding_pct": 99.98759,
  "matmul_weight_params": 32032,
  "matmul_weight_pct": 0.012336,
  "norm_params": 192,
  "definition": "embedding = item_emb + user_emb + pos_emb + sparse_emb；matmul_weight = itemdnn + userdnn + attention 四个线性层 + FFN 两个 1x1 conv + emb_transform；norm = 所有 LayerNorm"
}

export const TREEMAP = [
  {
    "name": "item_emb",
    "value": 153060960,
    "pct": 58.947883,
    "kind": "embedding"
  },
  {
    "name": "sparse_emb.121",
    "value": 68348544,
    "pct": 26.322858,
    "kind": "embedding"
  },
  {
    "name": "user_emb",
    "value": 32059072,
    "pct": 12.346809,
    "kind": "embedding"
  },
  {
    "name": "sparse_emb.102",
    "value": 2902720,
    "pct": 1.117915,
    "kind": "embedding"
  },
  {
    "name": "sparse_emb.122",
    "value": 2909440,
    "pct": 1.120503,
    "kind": "embedding"
  },
  {
    "name": "其余 18 张 sparse 表",
    "value": 335264,
    "pct": 0.129119,
    "kind": "embedding"
  },
  {
    "name": "pos_emb",
    "value": 6496,
    "pct": 0.002502,
    "kind": "embedding"
  },
  {
    "name": "矩阵乘权重（itemdnn+userdnn+attention+FFN+emb_transform）",
    "value": 32032,
    "pct": 0.012336,
    "kind": "matmul"
  },
  {
    "name": "LayerNorm（3 个）",
    "value": 192,
    "pct": 7.4e-05,
    "kind": "norm"
  }
]

export const TOP10 = [
  {
    "name": "item_emb",
    "label": "item_emb",
    "value": 153060960,
    "pct": 58.947883,
    "shape": "4783155×32"
  },
  {
    "name": "sparse_emb.121",
    "label": "sparse_emb.121",
    "value": 68348544,
    "pct": 26.322858,
    "shape": "2135892×32"
  },
  {
    "name": "user_emb",
    "label": "user_emb",
    "value": 32059072,
    "pct": 12.346809,
    "shape": "1001846×32"
  },
  {
    "name": "sparse_emb.122",
    "label": "sparse_emb.122",
    "value": 2909440,
    "pct": 1.120503,
    "shape": "90920×32"
  },
  {
    "name": "sparse_emb.102",
    "label": "sparse_emb.102",
    "value": 2902720,
    "pct": 1.117915,
    "shape": "90710×32"
  },
  {
    "name": "sparse_emb.119",
    "label": "sparse_emb.119",
    "value": 134144,
    "pct": 0.051662,
    "shape": "4192×32"
  },
  {
    "name": "sparse_emb.120",
    "label": "sparse_emb.120",
    "value": 108576,
    "pct": 0.041816,
    "shape": "3393×32"
  },
  {
    "name": "sparse_emb.115",
    "label": "sparse_emb.115",
    "value": 22144,
    "pct": 0.008528,
    "shape": "692×32"
  },
  {
    "name": "sparse_emb.117",
    "label": "sparse_emb.117",
    "value": 15936,
    "pct": 0.006137,
    "shape": "498×32"
  },
  {
    "name": "itemdnn",
    "label": "itemdnn",
    "value": 15360,
    "pct": 0.005916,
    "shape": "32×480"
  }
]

export const FLOPS = {
  batch: 2048,
  counter: 26688356352,
  sdpa: 2674130944,
  dot: 26476544,
  total: 29388963840,
  perModule: [
  {
    "name": "itemdnn（3 次：seq + pos + neg）",
    "flops": 19063111680,
    "pct": 64.865
  },
  {
    "name": "userdnn（1 次）",
    "flops": 3812622336,
    "pct": 12.973
  },
  {
    "name": "attention 4 个线性层",
    "flops": 1694498816,
    "pct": 5.766
  },
  {
    "name": "attention 打分/加权（SDPA，解析）",
    "flops": 2674130944,
    "pct": 9.099
  },
  {
    "name": "emb_transform.81",
    "flops": 1270874112,
    "pct": 4.324
  },
  {
    "name": "FFN 2 个 1×1 conv",
    "flops": 847249408,
    "pct": 2.883
  },
  {
    "name": "点积打分（解析）",
    "flops": 26476544,
    "pct": 0.09
  }
],
}

export const TIMING = {
  b8: { runs: [0.0148, 0.0149, 0.0149], mean: 0.0149 },
  b2048: { runs: [4.96, 4.879, 4.466], mean: 4.768, rssMb: 4768.8,
           batchBuildS: 20.13 },
  feat2emb: { seq: 2.392, pos: 1.117,
               threeCalls: 4.626 },
  trainingStepS: 2.087,
  recordedFeat2embS: 3.8,
}

export const GPU_UTIL = {
  "source": "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 700（只读采样，不进入训练进程）",
  "sampled_at": "2026-12-21 11:39 左右（full_opt5 续训进行中）",
  "window_s": 21,
  "interval_ms": 700,
  "samples_per_gpu": 30,
  "raw_counts": {
    "0, 0, 32": 30,
    "1, 0, 10369": 26,
    "1, 37, 10369": 1,
    "1, 45, 10369": 1,
    "1, 51, 10369": 1,
    "1, 53, 10369": 1
  },
  "gpu1": {
    "memory_used_mib": 10369,
    "zero_samples": 26,
    "nonzero_samples": [
      37,
      45,
      51,
      53
    ],
    "mean_util_pct": 6.2,
    "median_util_pct": 0,
    "note": "4 个非零点出现在 21 秒窗口里，其余 26 个采样点都是 0%"
  },
  "gpu0": {
    "memory_used_mib": 32,
    "zero_samples": 30,
    "mean_util_pct": 0,
    "note": "GPU0 空闲"
  }
}
export const CONFIG = {
  "item_num": 4783154,
  "user_num": 1001845,
  "hidden_units": 32,
  "num_blocks": 1,
  "num_heads": 1,
  "maxlen": 101,
  "dropout_rate": 0.2
}

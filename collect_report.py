"""把 output_v2/checkpoints/<run>/metrics.json 汇总成一张 Markdown 表（可选工具）。

    python collect_report.py                      # 默认读 ./output_v2/checkpoints
    python collect_report.py --ckpt-dir /path/to/checkpoints --out results.md
"""
import argparse
import json
from pathlib import Path


def load_metrics(ckpt_dir: Path):
    rows = []
    for run in sorted(ckpt_dir.iterdir()):
        if not run.is_dir():
            continue
        p = run / "metrics.json"
        if not p.exists():
            continue
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception as e:                      # 写坏的文件不该中断汇总
            print(f"[skip] {p}: {e}")
            continue
        rows.append((run.name, d))
    return rows


def fmt(d, keys=("Recall@10", "Recall@50", "NDCG@10", "NDCG@50")):
    if not d:
        return "—"
    return " / ".join(f"{k}={d.get(k, 0):.4f}" for k in keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="output_v2/checkpoints")
    ap.add_argument("--out", default=None, help="不填则只打印到 stdout")
    args = ap.parse_args()

    ckpt = Path(args.ckpt_dir)
    if not ckpt.exists():
        raise SystemExit(f"目录不存在: {ckpt}")

    rows = load_metrics(ckpt)
    if not rows:
        raise SystemExit(f"{ckpt} 下没有可用的 metrics.json")

    L = ["# 实验结果汇总", "",
         "| run | 最佳轮 | 参数 | 耗时(s) | 显存峰值(MiB) | 采样候选 | 全库候选 |",
         "|---|---|---|---|---|---|---|"]
    for name, d in rows:
        L.append(
            f"| `{name}` | {d.get('best_epoch')} | "
            f"{(d.get('model_params') or 0) / 1e6:.2f}M | "
            f"{d.get('train_time_s', 0):.1f} | {d.get('gpu_peak_MiB', 0):.0f} | "
            f"{fmt(d.get('test_sampled'))} | {fmt(d.get('test_full'))} |"
        )
    L.append("")
    L.append("> 采样候选 = 1 正 + N 随机负（N 见 config.json 的 num_negatives）；"
             "全库候选 = 全部物品精确检索。两个口径必须一起看。")

    L += ["", "## 明细", ""]
    for name, d in rows:
        L.append(f"### `{name}`")
        L.append("")
        cfg = d.get("config") or {}
        ts = d.get("test_sampled") or {}
        tf = d.get("test_full") or {}
        L.append(f"- 结构：{cfg.get('num_blocks')} 层 {cfg.get('num_heads')} 头，"
                 f"hidden={cfg.get('hidden_units')}，norm={cfg.get('norm_type')}，"
                 f"dropout={cfg.get('dropout_rate')}")
        L.append(f"- 对比学习：{cfg.get('num_negatives')} 负样本，T={cfg.get('temperature')}，"
                 f"seed={cfg.get('seed')}")
        L.append(f"- RQ-VAE 语义 ID：{'开' if cfg.get('use_rqvae') else '关'}"
                 f"（{cfg.get('rqvae_codebooks')}×{cfg.get('rqvae_codebook_size')}）")
        split = d.get("split_report") or {}
        if split:
            L.append(f"- 划分：train={split.get('n_train')} / valid={split.get('n_valid')} / "
                     f"test={split.get('n_test')}，验证边界={split.get('t_valid_boundary')}，"
                     f"测试边界={split.get('t_test_boundary')}")
        L.append(f"- 最佳轮：{d.get('best_epoch')}")
        L.append(f"- 采样口径：{fmt(ts)}，中位排名={ts.get('median_rank')}")
        L.append(f"- 全库口径：{fmt(tf)}，中位排名={tf.get('median_rank')}")
        L.append(f"- 权重：`{d.get('weights')}`")
        L.append(f"- 日志：`{d.get('log')}`")
        L.append("")

    text = "\n".join(L) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"写出 {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()

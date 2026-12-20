"""统一配置：训练与推理共用同一份模型/训练配置，避免 train/infer 参数漂移。

基线（默认）：Transformer(4层4头, hidden=64) 末位对比学习 + InfoNCE(1024 负样本, T=0.07)。
RQ-VAE 语义 ID 为可选特征，默认关闭。
"""
import argparse
import json
from pathlib import Path

SCHEMA_VERSION = "tcgr822-baseline-v2"

# --- 基线默认值（唯一真源） ---------------------------------------------
BASELINE = dict(
    # 序列 / 数据集
    maxlen=101,
    mm_emb_id=["81"],
    # 模型结构（4 层 4 头）
    hidden_units=64,
    num_blocks=4,
    num_heads=4,
    dropout_rate=0.3,
    norm_type="rmsnorm",
    norm_first=False,
    # 训练
    batch_size=64,
    lr=0.001,
    num_epochs=6,
    optimizer="adamw",
    weight_decay=0.01,
    lr_scheduler="cosine",
    min_lr=1e-6,
    clip_norm=1.0,
    l2_emb=1e-5,
    # 对比学习
    temperature=0.07,
    num_negatives=1024,
    # 复现
    seed=2026,
    device="cuda",
    # 时间划分分位点（可复现、无随机）
    valid_time_quantile=0.85,
    test_time_quantile=0.90,
    # 可选 RQ-VAE 语义 ID（默认关闭）
    use_rqvae=0,
    rqvae_codebooks=3,
    rqvae_codebook_size=256,
    rqvae_eval_max_items=0,
    # 消融：把多模态 emb 置零（复现原版“多模态特征实际未生效”的行为）
    zero_mm_emb=0,
)

# 参与模型结构的键：推理时必须与训练完全一致
MODEL_KEYS = [
    "maxlen", "mm_emb_id", "hidden_units", "num_blocks", "num_heads",
    "dropout_rate", "norm_type", "norm_first", "use_rqvae",
    "rqvae_codebooks", "rqvae_codebook_size", "zero_mm_emb",
]


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """训练与推理共用的参数定义。"""
    d = BASELINE
    # --- 序列 / 数据集 ---
    parser.add_argument("--maxlen", default=d["maxlen"], type=int, help="历史序列最大长度")
    parser.add_argument("--mm_emb_id", nargs="+", default=list(d["mm_emb_id"]), type=str,
                        choices=["81", "82", "83", "84", "85", "86"], help="多模态 emb 特征 ID")
    # --- 模型结构 ---
    parser.add_argument("--hidden_units", default=d["hidden_units"], type=int)
    parser.add_argument("--num_blocks", default=d["num_blocks"], type=int, help="Transformer 层数（基线 4）")
    parser.add_argument("--num_heads", default=d["num_heads"], type=int, help="注意力头数（基线 4）")
    parser.add_argument("--dropout_rate", default=d["dropout_rate"], type=float)
    parser.add_argument("--norm_type", default=d["norm_type"], type=str, choices=["layernorm", "rmsnorm"])
    parser.add_argument("--norm_first", action="store_true")
    # --- 训练 ---
    parser.add_argument("--batch_size", default=d["batch_size"], type=int)
    parser.add_argument("--lr", default=d["lr"], type=float)
    parser.add_argument("--num_epochs", default=d["num_epochs"], type=int)
    parser.add_argument("--optimizer", default=d["optimizer"], type=str, choices=["adam", "adamw"])
    parser.add_argument("--weight_decay", default=d["weight_decay"], type=float)
    parser.add_argument("--lr_scheduler", default=d["lr_scheduler"], type=str, choices=["none", "cosine"])
    parser.add_argument("--min_lr", default=d["min_lr"], type=float)
    parser.add_argument("--clip_norm", default=d["clip_norm"], type=float)
    parser.add_argument("--l2_emb", default=d["l2_emb"], type=float)
    # --- 对比学习 ---
    parser.add_argument("--temperature", default=d["temperature"], type=float)
    parser.add_argument("--num_negatives", default=d["num_negatives"], type=int,
                        help="每个正样本采样的随机负样本数（基线 1024）")
    # --- 复现 ---
    parser.add_argument("--seed", default=d["seed"], type=int)
    parser.add_argument("--device", default=d["device"], type=str)
    parser.add_argument("--valid_time_quantile", default=d["valid_time_quantile"], type=float)
    parser.add_argument("--test_time_quantile", default=d["test_time_quantile"], type=float)
    parser.add_argument("--deterministic", type=int, default=1,
                        help="1=开启 cudnn/torch 确定性，保证可复现")
    # --- 可选 RQ-VAE ---
    parser.add_argument("--use_rqvae", default=d["use_rqvae"], type=int, choices=[0, 1],
                        help="1=接入 RQ-VAE 语义 ID 特征；0=原 Transformer 末位对比学习基线（默认）")
    parser.add_argument("--rqvae_codebooks", default=d["rqvae_codebooks"], type=int)
    parser.add_argument("--rqvae_codebook_size", default=d["rqvae_codebook_size"], type=int)
    parser.add_argument("--rqvae_eval_max_items", default=d["rqvae_eval_max_items"], type=int,
                        help="生成语义 ID 时最多使用多少 item（0=全部）")
    parser.add_argument("--zero_mm_emb", default=d["zero_mm_emb"], type=int, choices=[0, 1],
                        help="1=消融：多模态 emb 全部置零（复现原版多模态特征失效的状态）")
    # --- 兼容旧脚本 ---
    parser.add_argument("--inference_only", action="store_true")
    parser.add_argument("--state_dict_path", default=None, type=str)
    parser.add_argument("--negative_margin", default=0.2, type=float,
                        help="保留以兼容旧脚本，基线未启用硬负样本衰减")
    return parser


def dump_config(args, path) -> dict:
    cfg = {k: getattr(args, k) for k in vars(args)}
    cfg["schema_version"] = SCHEMA_VERSION
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2, sort_keys=True)
    return cfg


def load_config(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def model_signature(cfg) -> dict:
    """仅取影响 state_dict 结构的键，用于训练/推理一致性校验。"""
    sig = {}
    for k in MODEL_KEYS:
        sig[k] = cfg.get(k)
    return sig


def check_signature(train_cfg, infer_cfg) -> list:
    """返回不一致项列表；空列表表示一致。"""
    a, b = model_signature(train_cfg), model_signature(infer_cfg)
    diffs = []
    for k in MODEL_KEYS:
        if a[k] != b[k]:
            diffs.append(f"{k}: train={a[k]!r} infer={b[k]!r}")
    return diffs

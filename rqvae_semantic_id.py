"""RQ-VAE 语义 ID 可选模块（默认关闭）。

用途：把多模态 emb（默认 feature 81, 32 维）量化成多级语义 ID，作为额外的 item 稀疏特征
接入基线模型。默认 `--use_rqvae 0`，基线仍是原 Transformer 末位对比学习。

接入方式（与官方框架一致的思路）：
1. 用 emb_81 训练一个两级以上的残差量化 VQ（RQ-VAE）。
2. 导出每个 item re-id 的多级 code，作为新的 sparse 特征。
3. dataset.Corpus._inject_rqvae_features 注册这些特征，模型侧无需改动。

注意：本模块只在 --use_rqvae 1 时才被 import，基线运行时完全不加载。
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model_rqvae import RQEncoder, RQDecoder, kmeans

FEATURE_PREFIX = "9"  # 特征 ID 前缀，和原有 100~122 不冲突；实际 ID 为 90,91,92
DEFAULT_HIDDEN = [512, 256]
DEFAULT_LATENT = 64


def _fid(level):
    return f"{FEATURE_PREFIX}{level}"


@torch.no_grad()
def _nearest(x, codebook):
    """欧氏最近邻检索，返回 (code, dist)。"""
    d = (x.pow(2).sum(1, keepdim=True) - 2 * x @ codebook.t() + codebook.pow(2).sum(1).unsqueeze(0))
    idx = torch.argmin(d, dim=1)
    return idx, d.gather(1, idx.unsqueeze(1)).squeeze(1)


def build_rqvae(input_dim, num_levels, codebook_size, device, hidden=None, latent=None):
    hidden = hidden or DEFAULT_HIDDEN
    latent = latent or DEFAULT_LATENT
    enc = RQEncoder(input_dim, list(hidden), latent).to(device)
    dec = RQDecoder(latent, list(hidden)[::-1], input_dim).to(device)
    codebooks = [torch.randn(codebook_size, latent, device=device) * 0.1 for _ in range(num_levels)]
    return enc, dec, codebooks


def train_rqvae(x, num_levels=3, codebook_size=256, steps=150, lr=1e-3, device="cpu",
                seed=2026, verbose=True):
    """极简 RQ-VAE：

    1) 先训练 encoder/decoder 学到可用隐空间；
    2) 在隐空间做残差 kmeans 得到每级码本（RQ）；
    3) 冻结码本，联合微调 encoder/decoder 降低重建误差。
    这样避免了官方 VQEmbedding.forward 每次前向都重跑 kmeans 的开销。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    input_dim = x.shape[1]
    enc, dec, _ = build_rqvae(input_dim, num_levels, codebook_size, device)
    n = x.shape[0]
    bs = 4096

    # --- 1) 自编码器预训练 ---
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    for step in range(max(20, steps // 2)):
        perm = torch.randperm(n, device=device)[:bs]
        xb = x[perm]
        z = enc(xb)
        loss = F.mse_loss(dec(z), xb)
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (step % 50 == 0 or step == max(20, steps // 2) - 1):
            print(f"[RQ-VAE] AE step {step:4d} recon={loss.item():.6f}")

    # --- 2) 隐空间残差 kmeans 初始化码本 ---
    codebooks = []
    with torch.no_grad():
        z_all = enc(x)
        residual = z_all.clone()
        for lvl in range(num_levels):
            centers, _ = kmeans(residual, codebook_size, 50)
            centers = centers.to(device)
            codebooks.append(centers)
            idx, _ = _nearest(residual, centers)
            residual = residual - centers[idx]
            if verbose:
                print(f"[RQ-VAE] level{lvl} kmeans 完成, 残余能量="
                      f"{residual.pow(2).mean().sqrt().item():.6f}")

    # --- 3) 冻结码本，微调 encoder/decoder ---
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr * 0.5)
    for step in range(max(10, steps // 2)):
        perm = torch.randperm(n, device=device)[:bs]
        xb = x[perm]
        z = enc(xb)
        residual = z
        acc = torch.zeros_like(z)
        for lvl in range(num_levels):
            idx, _ = _nearest(residual, codebooks[lvl])
            q = codebooks[lvl][idx]
            acc = acc + q
            residual = residual - q
        recon = F.mse_loss(dec(acc), xb)
        commit = F.mse_loss(z, acc.detach())
        total = recon + 0.25 * commit
        opt.zero_grad(); total.backward(); opt.step()
        if verbose and (step % 50 == 0 or step == max(10, steps // 2) - 1):
            print(f"[RQ-VAE] RQ step {step:4d} recon={recon.item():.6f} commit={commit.item():.6f}")
    return enc, dec, codebooks


@torch.no_grad()
def export_semantic_ids(x, enc, dec, codebooks, reids, out_dir):
    """导出 (item re-id -> 多级语义 ID) 与质量统计。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = x.device
    z = enc(x)
    residual = z
    acc = torch.zeros_like(z)
    sids = []
    usage = []
    for lvl, cb in enumerate(codebooks):
        idx, _ = _nearest(residual, cb)
        q = cb[idx]
        acc = acc + q
        residual = residual - q
        sids.append(idx.cpu().numpy())
        cnt = torch.bincount(idx, minlength=cb.shape[0]).float()
        p = cnt / cnt.sum()
        p_nz = p[p > 0]
        usage.append({
            "level": lvl,
            "codebook_size": int(cb.shape[0]),
            "used_codes": int((cnt > 0).sum()),
            "usage_ratio": float((cnt > 0).float().mean()),
            "perplexity": float(torch.exp(-(p_nz * p_nz.log()).sum()).item()),
        })
    x_hat = dec(acc)
    recon_mse = float(F.mse_loss(x_hat, x).item())

    sids = np.stack(sids, axis=1)  # [N, L]
    mapping = {int(r): [int(v) for v in row] for r, row in zip(reids, sids)}
    with open(out_dir / "semantic_id.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in mapping.items()}, f)
    meta = {
        "num_levels": len(codebooks),
        "codebook_size": int(codebooks[0].shape[0]),
        "n_items": int(x.shape[0]),
        "recon_mse": recon_mse,
        "recon_rel_err": float((recon_mse ** 0.5) / (x.pow(2).mean().sqrt().item() + 1e-12)),
        "usage": usage,
        "feature_prefix_ids": [_fid(i) for i in range(len(codebooks))],
        "dedup_semantic_ids": int(len({tuple(r) for r in sids.tolist()})),
    }
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(),
                "codebooks": [c.cpu() for c in codebooks]}, out_dir / "rqvae.pt")
    return mapping, meta


def load_semantic_ids(rqvae_dir, indexer_i_rev):
    rqvae_dir = Path(rqvae_dir)
    p = rqvae_dir / "semantic_id.json"
    if not p.exists():
        raise FileNotFoundError(
            f"未找到 RQ-VAE 语义 ID: {p}\n先运行: python rqvae_semantic_id.py --data-dir <data> --out-dir <rqvae>")
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)
    mapping = {int(k): v for k, v in raw.items()}
    meta = {}
    sp = rqvae_dir / "stats.json"
    if sp.exists():
        with open(sp, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return mapping, meta


# ------------------------------------------------------------------ CLI
def _main():
    import argparse
    from dataset import load_mm_emb, SHAPE_DICT
    import pickle as _pickle

    ap = argparse.ArgumentParser(description="训练 RQ-VAE 并导出语义 ID（可选功能）")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--feature-id", default="81")
    ap.add_argument("--levels", default=3, type=int)
    ap.add_argument("--codebook-size", default=256, type=int)
    ap.add_argument("--steps", default=150, type=int)
    ap.add_argument("--max-items", default=0, type=int, help="0=全部 item")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", default=2026, type=int)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    with open(data_dir / "indexer.pkl", "rb") as f:
        indexer = _pickle.load(f)
    idx_i_rev = {v: k for k, v in indexer["i"].items()}
    mm = load_mm_emb(data_dir / "creative_emb", [args.feature_id])
    emb_map = mm[args.feature_id]
    dim = SHAPE_DICT[args.feature_id]

    reids, vecs, miss = [], [], 0
    for reid in range(1, len(indexer["i"]) + 1):
        cid = idx_i_rev.get(reid)
        e = None
        if cid is not None:
            e = emb_map.get(cid, emb_map.get(str(cid)))
        if e is None:
            miss += 1
            vecs.append(np.zeros(dim, dtype=np.float32))
        else:
            vecs.append(np.asarray(e, dtype=np.float32))
        reids.append(reid)
    x = torch.from_numpy(np.stack(vecs))
    if args.max_items and args.max_items < x.shape[0]:
        x = x[:args.max_items]
        reids = reids[:args.max_items]
    x = x.to(args.device)
    print(f"[RQ-VAE] items={x.shape[0]} dim={dim} missing_emb={miss}")

    enc, dec, cbs = train_rqvae(x, args.levels, args.codebook_size, args.steps, device=args.device, seed=args.seed)
    mapping, meta = export_semantic_ids(x, enc, dec, cbs, reids, args.out_dir)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"[RQ-VAE] 语义 ID 已写出: {Path(args.out_dir)/'semantic_id.json'}")


if __name__ == "__main__":
    _main()

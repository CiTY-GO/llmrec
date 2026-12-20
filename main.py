"""训练主程序（修复版基线）。

基线 = 原 Transformer 末位对比学习：4 层 4 头, hidden=64, InfoNCE 1024 负样本, T=0.07。
- 时间划分严格早于边界，防未来信息泄漏
- 固定种子 + 确定性算子，可复现
- 负采样在 re-id 空间，排除历史与正样本
- 每轮做采样候选评估，训练结束用最优轮做全库 + 采样候选统一离线评估
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import tcgr_config as C
import tcgr_eval as E
import tcgr_metrics as M
from dataset import Corpus, MyDataset
from model import BaselineModel
from tcgr_paths import PathConfig


def get_args():
    parser = argparse.ArgumentParser(description="TCGR822 baseline (fixed) trainer")
    C.add_common_args(parser)
    parser.add_argument("--split_mode", default="global_time", choices=["global_time", "per_user_last"])
    parser.add_argument("--run_name", default=None, type=str)
    parser.add_argument("--max_steps", default=0, type=int, help=">0 时只跑这么多步（冒烟用）")
    parser.add_argument("--eval_full", default=1, type=int, help="1=训练结束后做全库检索评估")
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--gpu_mem_fraction", default=0.0, type=float,
                        help=">0 时用 torch.cuda.set_per_process_memory_fraction 自我限流，避免抢占他人显存")
    return parser.parse_args()


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def build_model(corpus, args):
    model = BaselineModel(corpus.usernum, corpus.itemnum, corpus.feat_statistics,
                          corpus.feature_types, args)
    # 先注册查表 buffer，再搬到 device
    model.set_feature_tables(corpus.item_feature_tables())
    model = model.to(args.device)
    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except Exception:
            pass
    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0
    model.user_emb.weight.data[0, :] = 0
    for k in model.sparse_emb:
        model.sparse_emb[k].weight.data[0, :] = 0
    return model


def eval_sampled(model, corpus, ds, args, rng, num_neg, chunk=None):
    """1 正 + num_neg 随机负，分块流式计算，避免显存爆掉。"""
    ranks = E.sampled_ranks(model, corpus, ds, num_neg, rng, args.device,
                            chunk=chunk or min(args.batch_size, 32))
    return E.metrics_from_ranks(ranks, f"sampled:{num_neg + 1}")


def eval_full(model, corpus, ds, args):
    ranks, n_items = E.full_ranks(model, corpus, ds, args.device, chunk=64)
    return E.metrics_from_ranks(ranks, f"full:{n_items}")


def main():
    args = get_args()
    paths = PathConfig().ensure()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA 不可用，回退 CPU")
        args.device = "cpu"
    if args.device.startswith("cuda") and args.gpu_mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(min(args.gpu_mem_fraction, 1.0))

    set_seed(args.seed, bool(args.deterministic))

    run_name = args.run_name or f"baseline_seed{args.seed}_neg{args.num_negatives}_T{args.temperature}"
    out_dir = paths.ckpt / run_name
    paths.assert_inside_root(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = out_dir / "config.json"
    C.dump_config(args, cfg_path)
    log_path = paths.logs / f"train_{run_name}.jsonl"
    log_file = open(log_path, "w", encoding="utf-8")

    print("=" * 78)
    print("路径:", json.dumps(paths.summary(), ensure_ascii=False))
    print("配置:", json.dumps(C.model_signature(vars(args)), ensure_ascii=False))
    print("=" * 78)

    t_start = time.time()
    corpus = Corpus(paths.train_data, args)
    print("数据统计:", json.dumps(corpus.feature_stats_report, ensure_ascii=False))
    print("防泄漏/时间划分:", json.dumps(corpus.leak_check, ensure_ascii=False))
    M.save_json(corpus.leak_check, out_dir / "split_report.json")

    train_ds = MyDataset(corpus, "train")
    valid_ds = MyDataset(corpus, "valid")
    test_ds = MyDataset(corpus, "test")
    print(f"样本数 train={len(train_ds)} valid={len(valid_ds)} test={len(test_ds)}")
    if len(train_ds) == 0:
        raise RuntimeError("训练样本为空，请检查数据与时间划分分位点")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=train_ds.collate_fn,
                              drop_last=False)

    model = build_model(corpus, args)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {n_params/1e6:.3f} M, 层数={args.num_blocks}, 头数={args.num_heads}, "
          f"hidden={args.hidden_units}, norm={args.norm_type}")

    infonce = torch.nn.CrossEntropyLoss()
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98),
                                      weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))

    total_steps = max(1, len(train_loader) * args.num_epochs)
    scheduler = None
    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps,
                                                               eta_min=args.min_lr)

    history, best = [], None
    global_step = 0
    stop = False
    for epoch in range(1, args.num_epochs + 1):
        if stop:
            break
        model.train()
        ep_start = time.time()
        rng_ep = np.random.default_rng(args.seed * 100000 + epoch)
        loss_sum, nb = 0.0, 0
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"epoch{epoch}")
        for step, batch in pbar:
            hist_ids, hist_types, hist_feats, target_ids, _, _ = batch
            hist_ids = hist_ids.to(args.device, non_blocking=True)
            hist_types = hist_types.to(args.device, non_blocking=True)
            target_ids = target_ids.to(args.device, non_blocking=True)

            neg = corpus.sample_negatives(hist_ids.cpu().numpy(), hist_types.cpu().numpy(),
                                          target_ids.cpu().numpy(), args.num_negatives, rng_ep)
            neg_ids = torch.from_numpy(neg).to(args.device)

            optimizer.zero_grad(set_to_none=True)
            seq_emb, pos_emb, neg_emb = model(hist_ids, hist_types, hist_feats, target_ids, neg_ids)
            pos_sim = (seq_emb * pos_emb).sum(dim=-1, keepdim=True)
            neg_sim = torch.bmm(neg_emb, seq_emb.unsqueeze(-1)).squeeze(-1)
            logits = torch.cat([pos_sim, neg_sim], dim=1) / args.temperature
            labels = torch.zeros(logits.shape[0], device=args.device, dtype=torch.long)
            loss = infonce(logits, labels)

            if args.l2_emb > 0:
                loss = loss + args.l2_emb * torch.norm(model.item_emb.weight)
            loss.backward()
            if args.clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            loss_sum += float(loss.item())
            nb += 1
            rec = {
                "schema_version": C.SCHEMA_VERSION,
                "global_step": global_step,
                "epoch": epoch,
                "loss": float(loss.item()),
                "loss_main": float(loss.item()),
                "loss_ssl": None,
                "lr": optimizer.param_groups[0]["lr"],
                "elapsed_s": round(time.time() - t_start, 3),
                "time": time.time(),
            }
            log_file.write(json.dumps(rec) + "\n")
            log_file.flush()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            global_step += 1
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop = True
                break

        metrics = {}
        if len(valid_ds) > 0:
            metrics = eval_sampled(model, corpus, valid_ds, args,
                                   np.random.default_rng(args.seed + epoch), args.num_negatives)
        ep_time = time.time() - ep_start
        rec = {
            "schema_version": C.SCHEMA_VERSION,
            "epoch": epoch,
            "event": "epoch_end",
            "train_loss_mean": loss_sum / max(nb, 1),
            "epoch_time_s": round(ep_time, 2),
            "gpu_peak_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1) if args.device.startswith("cuda") else 0.0,
            "valid": metrics,
        }
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()
        history.append(rec)
        key = metrics.get("NDCG@10", -1.0)
        if best is None or key > best["key"]:
            best = {"key": key, "epoch": epoch, "metrics": metrics}
            torch.save(model.state_dict(), out_dir / "model.pt")
            C.dump_config(args, out_dir / "config.json")
            print(f"[best] epoch={epoch} NDCG@10={key:.4f} -> 保存 {out_dir/'model.pt'}")
        print(json.dumps(rec, ensure_ascii=False))

    train_time = time.time() - t_start
    gpu_peak = round(torch.cuda.max_memory_allocated() / 2**20, 1) if args.device.startswith("cuda") else 0.0

    test_sampled = test_full = None
    if best is not None and (out_dir / "model.pt").exists():
        state = torch.load(out_dir / "model.pt", map_location=args.device)
        model.load_state_dict(state)
    model.eval()
    if len(test_ds) > 0:
        test_sampled = eval_sampled(model, corpus, test_ds, args,
                                    np.random.default_rng(args.seed + 99991), args.num_negatives)
        if args.eval_full:
            test_full = eval_full(model, corpus, test_ds, args)

    summary = {
        "schema_version": C.SCHEMA_VERSION,
        "run_name": run_name,
        "paths": paths.summary(),
        "config": vars(args),
        "model_params": int(n_params),
        "num_train": len(train_ds),
        "num_valid": len(valid_ds),
        "num_test": len(test_ds),
        "candidate_scope": {
            "train_negatives_per_positive": args.num_negatives,
            "eval_sampled_per_user": args.num_negatives + 1,
            "eval_full_items": corpus.itemnum,
        },
        "split_report": corpus.leak_check,
        "data_report": corpus.feature_stats_report,
        "best_epoch": None if best is None else best["epoch"],
        "best_valid": None if best is None else best["metrics"],
        "test_sampled": test_sampled,
        "test_full": test_full,
        "train_time_s": round(train_time, 2),
        "gpu_peak_MiB": gpu_peak,
        "device": args.device,
        "torch": torch.__version__,
        "weights": str(out_dir / "model.pt"),
        "log": str(log_path),
        "history": history,
    }
    M.save_json(summary, out_dir / "metrics.json")
    log_file.close()
    print("=" * 78)
    print(json.dumps({k: summary[k] for k in
                      ("run_name", "best_epoch", "test_sampled", "test_full",
                       "train_time_s", "gpu_peak_MiB")}, ensure_ascii=False, indent=2))
    print(f"权重: {out_dir/'model.pt'}")
    print(f"指标: {out_dir/'metrics.json'}")
    print(f"日志: {log_path}")
    print("Done")


if __name__ == "__main__":
    main()

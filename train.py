"""Fine-tune an ImageNet CNN on NIH ChestX-ray14 for 3 findings. Uses train + val only; never the test set.

Usage: python train.py --model resnet18 --epochs 6
Writes runs/<model>/: best.pt (best mean val ROC-AUC), history.json, val_pred.npz.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cxr.data import FINDINGS, CXRDataset, load_cache, load_metadata
from cxr.metrics import aucs
from cxr.models import build


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, creationflags=0x08000000)
        return int(out.stdout.split()[0])
    except Exception:
        return None


def cool_down(hot, cool):
    """Laptop GPU: pause training while the GPU is above `hot` C until it is below `cool` C."""
    t = gpu_temp()
    if t is None or t < hot:
        return 0.0
    t0 = time.time()
    while (t := gpu_temp()) is not None and t > cool:
        time.sleep(5)
    return time.time() - t0


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    ps, rows = [], []
    for x, _, r in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            ps.append(torch.sigmoid(model(x.to(dev, non_blocking=True)).float()).cpu())
        rows.append(r)
    return torch.cat(ps).numpy(), torch.cat(rows).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "densenet121"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="use only this many train/val images (smoke test)")
    ap.add_argument("--hot", type=int, default=80)
    ap.add_argument("--cool", type=int, default=70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default="patient", choices=["patient", "image"],
                    help="'image' = WRONG image-level train/val split, only for the leakage experiment")
    ap.add_argument("--train-frac", type=float, default=1.0, help="keep this fraction of training PATIENTS")
    ap.add_argument("--no-pretrain", action="store_true", help="random initialisation instead of ImageNet")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    np.random.seed(args.seed)
    dev = "cuda"
    out = Path(args.out or f"runs/{args.model}")
    out.mkdir(parents=True, exist_ok=True)

    meta, cache = load_metadata(), load_cache()
    if args.split == "image":
        # Leakage experiment: same val size, but images (not patients) are assigned at random,
        # so follow-up images of one patient land in both train and val.
        trval = meta.index[meta.split != "test"].to_numpy()
        n_val = int((meta.split == "val").sum())
        val_idx = np.random.default_rng(args.seed).choice(trval, size=n_val, replace=False)
        meta.loc[trval, "split"] = "train"
        meta.loc[val_idx, "split"] = "val"
    tr, va = meta[meta.split == "train"], meta[meta.split == "val"]
    if args.train_frac < 1.0:
        pats = np.sort(tr["Patient ID"].unique())
        keep = np.random.default_rng(args.seed).choice(pats, size=int(round(args.train_frac * len(pats))), replace=False)
        tr = tr[tr["Patient ID"].isin(keep)]
    if args.limit:
        tr, va = tr.sample(args.limit, random_state=0), va.sample(args.limit // 4, random_state=0)
    tr_eval = tr.sample(min(10000, len(tr)), random_state=0)   # fixed train subset, scored without augmentation
    print(f"train {len(tr)} images ({tr['Patient ID'].nunique()} patients), val {len(va)} images", flush=True)
    kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    tl = DataLoader(CXRDataset(tr, cache, train=True), shuffle=True, drop_last=True, **kw)
    vl = DataLoader(CXRDataset(va, cache, train=False), shuffle=False, **kw)
    tel = DataLoader(CXRDataset(tr_eval, cache, train=False), shuffle=False, **kw)
    if args.split == "image":
        meta[["split"]].to_csv(out / "split.csv")

    model = build(args.model, pretrained=not args.no_pretrain).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    lossf = torch.nn.BCEWithLogitsLoss()

    hist, best = [], -1.0
    for ep in range(args.epochs):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t0, paused, losses = time.time(), 0.0, []
        for step, (x, y, _) in enumerate(tl):
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            if step % 100 == 0:
                paused += cool_down(args.hot, args.cool)
                print(f"ep {ep} step {step}/{len(tl)} loss {np.mean(losses[-100:]):.4f} {time.strftime('%H:%M:%S')}", flush=True)
        train_s = time.time() - t0 - paused

        p, rows = predict(model, vl, dev)
        y = meta.loc[rows, FINDINGS].to_numpy()
        per = {f: aucs(y[:, k], p[:, k]) for k, f in enumerate(FINDINGS)}
        mean_roc = float(np.mean([v[0] for v in per.values()]))
        pt, rt = predict(model, tel, dev)
        yt = meta.loc[rt, FINDINGS].to_numpy()
        bce = lambda yy, pp: float(-np.mean(yy * np.log(np.clip(pp, 1e-7, 1)) + (1 - yy) * np.log(np.clip(1 - pp, 1e-7, 1))))
        rec = dict(epoch=ep, train_loss=float(np.mean(losses)), train_seconds=round(train_s, 1),
                   train_eval_loss=round(bce(yt, pt), 5), val_loss=round(bce(y, p), 5),
                   train_eval_roc_auc={f: round(aucs(yt[:, k], pt[:, k])[0], 4) for k, f in enumerate(FINDINGS)},
                   paused_seconds=round(paused, 1), train_images_per_s=round(len(tl) * args.batch / train_s, 1),
                   peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20),
                   val_roc_auc={f: round(v[0], 4) for f, v in per.items()},
                   val_pr_auc={f: round(v[1], 4) for f, v in per.items()}, val_mean_roc_auc=round(mean_roc, 4))
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if mean_roc > best:
            best = mean_roc
            torch.save(dict(model=args.model, state=model.state_dict(), epoch=ep, args=vars(args)), out / "best.pt")
            np.savez(out / "val_pred.npz", p=p, rows=rows)
        (out / "history.json").write_text(json.dumps(hist, indent=1))
    print("TRAIN_END best val mean ROC-AUC", round(best, 4), flush=True)


if __name__ == "__main__":
    main()

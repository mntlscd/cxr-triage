"""Experiments on generalisation, all with ResNet18 and the same recipe unless stated.

1. Learning curves: loss and ROC-AUC on a fixed training subset (no augmentation) vs validation, per epoch.
2. Training-set size: 10 / 25 / 50 / 100 % of training patients.
3. Transfer learning: ImageNet initialisation vs random initialisation.
4. Leakage: image-level split vs patient-level split. Validation estimate vs the patient-disjoint test list.
5. Seed variance: 3 seeds.
Run after train.py runs and evaluate.py. Usage: python analysis_experiments.py
Writes results/experiments.md, results/experiments.json, results/fig_learning_curves.png, results/fig_datasize.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cxr.data import FINDINGS, load_cache, load_metadata  # noqa: E402
from cxr.metrics import aucs  # noqa: E402
from evaluate import cnn_test_pred  # noqa: E402

RUNS, RES = Path("runs"), Path("results")
meta = cache = None


def hist(run):
    return json.loads((RUNS / run / "history.json").read_text())


def best_epoch(run):
    h = hist(run)
    return max(h, key=lambda e: e["val_mean_roc_auc"])


def test_aucs(run):
    d = cnn_test_pred(RUNS / run, meta, cache)
    y = meta.loc[d["rows"], FINDINGS].to_numpy()
    return {f: aucs(y[:, k], d["p"][:, k])[0] for k, f in enumerate(FINDINGS)}


def n_train_images(run):
    """From the 'train N images' line that train.py prints into logs/<run>.log."""
    for ln in (Path("logs") / f"{run}.log").read_text(errors="replace").splitlines():
        if ln.startswith("train "):
            return int(ln.split()[1])
    return "?"


def mean(d):
    return float(np.mean(list(d.values())))



def main():
    global meta, cache
    meta, cache = load_metadata(), load_cache()
    have = lambda r: (RUNS / r / "history.json").exists()
    res, md = {}, []

    # 1. learning curves
    curves = [r for r in ("resnet18", "densenet121", "r18_scratch") if have(r)]
    fig, axs = plt.subplots(2, len(curves), figsize=(4.4 * len(curves), 6.4), squeeze=False)
    for j, r in enumerate(curves):
        h = hist(r)
        ep = [e["epoch"] + 1 for e in h]
        axs[0, j].plot(ep, [e["train_eval_loss"] for e in h], "o-", label="training subset")
        axs[0, j].plot(ep, [e["val_loss"] for e in h], "o-", label="validation")
        axs[0, j].set(title=f"{r}: loss (BCE)", xlabel="Epoch")
        axs[1, j].plot(ep, [mean(e["train_eval_roc_auc"]) for e in h], "o-", label="training subset")
        axs[1, j].plot(ep, [e["val_mean_roc_auc"] for e in h], "o-", label="validation")
        b = best_epoch(r)["epoch"] + 1
        for a in axs[:, j]:
            a.axvline(b, ls=":", c="grey", label=f"kept epoch ({b})")
            a.legend(fontsize=8)
        axs[1, j].set(title=f"{r}: mean ROC-AUC (3 findings)", xlabel="Epoch")
        res[f"curve_{r}"] = [dict(epoch=e["epoch"], train_eval_loss=e["train_eval_loss"], val_loss=e["val_loss"],
                                  train_eval_mean_auc=mean(e["train_eval_roc_auc"]), val_mean_auc=e["val_mean_roc_auc"]) for e in h]
    fig.tight_layout(); fig.savefig(RES / "fig_learning_curves.png", dpi=150); plt.close(fig)

    md.append("## Learning curves (kept epoch = best validation mean ROC-AUC)\n")
    md.append("| Run | Kept epoch | Train-subset mean AUC | Val mean AUC | Gap | Train-subset loss | Val loss |")
    md.append("|---|---|---|---|---|---|---|")
    for r in curves:
        b = best_epoch(r)
        ta, va = mean(b["train_eval_roc_auc"]), b["val_mean_roc_auc"]
        md.append(f"| {r} | {b['epoch'] + 1} of {len(hist(r))} | {ta:.3f} | {va:.3f} | {ta - va:+.3f} | {b['train_eval_loss']:.4f} | {b['val_loss']:.4f} |")

    # 2. data size
    fr = [(f, r) for f, r in ((0.1, "r18_frac0.1"), (0.25, "r18_frac0.25"), (0.5, "r18_frac0.5"), (1.0, "resnet18")) if have(r)]
    if fr:
        md.append("\n## Training-set size (ResNet18, validation ROC-AUC at kept epoch)\n")
        md.append("| Training patients | Images | " + " | ".join(FINDINGS) + " | Mean | Train-subset mean AUC |")
        md.append("|---|---|" + "---|" * (len(FINDINGS) + 2))
        pts = []
        for f, r in fr:
            b = best_epoch(r)
            n = n_train_images(r)
            md.append(f"| {int(f * 100)}% | {n} | " + " | ".join(f"{b['val_roc_auc'][x]:.3f}" for x in FINDINGS)
                      + f" | {b['val_mean_roc_auc']:.3f} | {mean(b['train_eval_roc_auc']):.3f} |")
            pts.append((f, b))
        res["datasize"] = {str(f): dict(val=b["val_roc_auc"], train_eval=b["train_eval_roc_auc"]) for f, b in pts}
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = [f * 100 for f, _ in pts]
        for x in FINDINGS:
            ax.plot(xs, [b["val_roc_auc"][x] for _, b in pts], "o-", label=f"{x} (val)")
        ax.plot(xs, [mean(b["train_eval_roc_auc"]) for _, b in pts], "k--", label="mean, training subset")
        ax.set_xscale("log"); ax.set_xticks(xs, [f"{int(x)}%" for x in xs])
        ax.set(xlabel="Share of training patients used (log scale)", ylabel="ROC-AUC",
               title="ResNet18: more data vs. validation ROC-AUC")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(RES / "fig_datasize.png", dpi=150); plt.close(fig)

    # 3. transfer learning
    if have("r18_scratch"):
        md.append("\n## ImageNet initialisation vs random initialisation (ResNet18, same recipe)\n")
        md.append("| Initialisation | " + " | ".join(FINDINGS) + " | Mean (val) | Mean (test) |")
        md.append("|---|" + "---|" * (len(FINDINGS) + 2))
        for lab, r in (("ImageNet", "resnet18"), ("Random", "r18_scratch")):
            b, t = best_epoch(r), test_aucs(r)
            md.append(f"| {lab} | " + " | ".join(f"{b['val_roc_auc'][x]:.3f}" for x in FINDINGS)
                      + f" | {b['val_mean_roc_auc']:.3f} | {mean(t):.3f} |")
            res[f"init_{lab}"] = dict(val=b["val_roc_auc"], test=t)

    # 4. leakage
    if have("r18_imagesplit"):
        md.append("\n## Leakage: what the validation split promises vs. the patient-disjoint test list (ResNet18)\n")
        md.append("| Train/val split | Val mean ROC-AUC (estimate) | Test mean ROC-AUC (unseen patients) | Overestimate |")
        md.append("|---|---|---|---|")
        for lab, r in (("by patient (ours)", "resnet18"), ("by image (leaky)", "r18_imagesplit")):
            v, t = best_epoch(r)["val_roc_auc"], test_aucs(r)
            md.append(f"| {lab} | {mean(v):.3f} | {mean(t):.3f} | {mean(v) - mean(t):+.3f} |")
            res[f"leak_{r}"] = dict(val=v, test=t)
        md.append("\nNote: the two validation splits hold different images, and the test list is more positive-rich than "
                  "train/val; the leakage effect is the DIFFERENCE between the two rows' overestimates.")

    # 5. seeds
    seeds = [r for r in ("resnet18", "r18_seed1", "r18_seed2") if have(r)]
    if len(seeds) > 1:
        md.append(f"\n## Seed variance (ResNet18, {len(seeds)} seeds: initialisation of the head, data order, augmentation)\n")
        md.append("| Finding | Val ROC-AUC mean ± sd | Test ROC-AUC mean ± sd |")
        md.append("|---|---|---|")
        T = {r: test_aucs(r) for r in seeds}
        for x in FINDINGS:
            v = [best_epoch(r)["val_roc_auc"][x] for r in seeds]; t = [T[r][x] for r in seeds]
            md.append(f"| {x} | {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} | {np.mean(t):.3f} ± {np.std(t, ddof=1):.3f} |")
        res["seeds"] = {r: dict(val=best_epoch(r)["val_roc_auc"], test=T[r]) for r in seeds}

    # 6. paired comparison DenseNet121 - ResNet18 on the test list (same patient resamples for both models)
    if have("resnet18") and have("densenet121"):
        a, b = cnn_test_pred(RUNS / "resnet18", meta, cache), cnn_test_pred(RUNS / "densenet121", meta, cache)
        assert (a["rows"] == b["rows"]).all()
        from sklearn.metrics import roc_auc_score
        g = meta.loc[a["rows"], "Patient ID"].to_numpy()
        uniq, inv = np.unique(g, return_inverse=True)
        idx_by_g = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
        rng = np.random.default_rng(0)
        picks = [np.concatenate([idx_by_g[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(1000)]
        md.append("\n## DenseNet121 minus ResNet18, test ROC-AUC (paired patient bootstrap, 1000 resamples)\n")
        md.append("| Finding | Difference | 95% CI | Share of resamples with DenseNet121 better |")
        md.append("|---|---|---|---|")
        res["paired_dn_minus_r18"] = {}
        for k, x in enumerate(FINDINGS):
            y = meta.loc[a["rows"], x].to_numpy()
            diff = roc_auc_score(y, b["p"][:, k]) - roc_auc_score(y, a["p"][:, k])
            ds = np.array([roc_auc_score(y[i], b["p"][i, k]) - roc_auc_score(y[i], a["p"][i, k]) for i in picks])
            lo, hi = np.percentile(ds, [2.5, 97.5])
            md.append(f"| {x} | {diff:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {(ds > 0).mean():.3f} |")
            res["paired_dn_minus_r18"][x] = dict(diff=float(diff), ci95=[float(lo), float(hi)], share_better=float((ds > 0).mean()))

    (RES / "experiments.md").write_text("\n".join(md) + "\n")
    (RES / "experiments.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()

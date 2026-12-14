"""Score every trained model on the held-out NIH test list, once, and write the result tables and figures.

For each finding the decision threshold is picked on the VALIDATION split (sensitivity >= 0.80),
then applied unchanged to the test split.
Usage: python evaluate.py [--models logreg resnet18 densenet121]
Writes results/metrics.json, results/summary.md, results/fig_*.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from cxr.data import FINDINGS, CXRDataset, load_cache, load_metadata  # noqa: E402
from cxr.metrics import at_threshold, aucs, bootstrap_auc_ci, threshold_for_sensitivity  # noqa: E402
from cxr.models import build  # noqa: E402
from train import predict  # noqa: E402

TARGET_SENS = 0.80
RES = Path("results")


def cnn_test_pred(run, meta, cache):
    f = run / "test_pred.npz"
    if not f.exists():
        ck = torch.load(run / "best.pt", map_location="cpu")
        m = build(ck["model"], pretrained=False)
        m.load_state_dict(ck["state"])
        m = m.cuda()
        te = meta[meta.split == "test"]
        dl = DataLoader(CXRDataset(te, cache, train=False), batch_size=128, num_workers=0)   # 0: each Windows worker commits ~2.3 GB
        p, rows = predict(m, dl, "cuda")
        np.savez(f, p=p, rows=rows)
    return np.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["logreg", "resnet18", "densenet121"])
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    meta, cache = load_metadata(), load_cache()

    preds = {}
    for name in args.models:
        run = Path("runs") / name
        if not run.exists():
            print("skip (not trained):", name)
            continue
        te = np.load(run / "test_pred.npz") if name == "logreg" else cnn_test_pred(run, meta, cache)
        preds[name] = dict(val=np.load(run / "val_pred.npz"), test=te)

    out = {}
    for name, d in preds.items():
        out[name] = {}
        for k, f in enumerate(FINDINGS):
            yv = meta.loc[d["val"]["rows"], f].to_numpy(); pv = d["val"]["p"][:, k]
            yt = meta.loc[d["test"]["rows"], f].to_numpy(); pt = d["test"]["p"][:, k]
            g = meta.loc[d["test"]["rows"], "Patient ID"].to_numpy()
            roc, pr = aucs(yt, pt)
            roc_ci, pr_ci = bootstrap_auc_ci(yt, pt, g)
            thr = float(threshold_for_sensitivity(yv, pv, TARGET_SENS))
            order = np.argsort(-pt)
            found = np.cumsum(yt[order]) / yt.sum()
            out[name][f] = dict(test_roc_auc=roc, roc_ci95=roc_ci, test_pr_auc=pr, pr_ci95=pr_ci,
                                test_prevalence=float(yt.mean()), threshold_from_val=thr,
                                val_sensitivity=at_threshold(yv, pv, thr)["sensitivity"],
                                test=at_threshold(yt, pt, thr),
                                val_brier=float(np.mean((pv - yv) ** 2)), test_brier=float(np.mean((pt - yt) ** 2)),
                                found_in_top10pct=float(found[int(0.1 * len(yt)) - 1]),
                                found_in_top20pct=float(found[int(0.2 * len(yt)) - 1]))
        # one queue for all three findings: sort by the largest of the 3 scores; positive = any of the 3 findings
        yt_any = meta.loc[d["test"]["rows"], FINDINGS].to_numpy().max(1)
        order = np.argsort(-d["test"]["p"].max(1))
        found = np.cumsum(yt_any[order]) / yt_any.sum()
        out[name]["any_finding_queue"] = dict(prevalence=float(yt_any.mean()),
                                              found_in_top10pct=float(found[int(0.1 * len(found)) - 1]),
                                              found_in_top20pct=float(found[int(0.2 * len(found)) - 1]))
    (RES / "metrics.json").write_text(json.dumps(out, indent=1))

    lines = [f"Threshold per finding chosen on validation for sensitivity >= {TARGET_SENS}; test list scored once.", "",
             "| Model | Finding | ROC-AUC [95% CI] | PR-AUC [95% CI] | Prevalence | Sensitivity | False-alarm rate | Precision |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in out.items():
        for f, v in r.items():
            if f not in FINDINGS:
                continue
            t = v["test"]
            lines.append(f"| {name} | {f} | {v['test_roc_auc']:.3f} [{v['roc_ci95'][0]:.3f}, {v['roc_ci95'][1]:.3f}] | "
                         f"{v['test_pr_auc']:.3f} [{v['pr_ci95'][0]:.3f}, {v['pr_ci95'][1]:.3f}] | {v['test_prevalence']:.3f} | "
                         f"{t['sensitivity']:.3f} | {t['false_alarm_rate']:.3f} | {t['precision']:.3f} |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ROC curves on test, one panel per finding
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for k, f in enumerate(FINDINGS):
        ax = axs[k]
        for name, d in preds.items():
            yt = meta.loc[d["test"]["rows"], f].to_numpy()
            fpr, tpr, _ = roc_curve(yt, d["test"]["p"][:, k])
            ax.plot(fpr, tpr, label=f"{name} ({out[name][f]['test_roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], ls=":", c="grey", label="random (0.5)")
        ax.set(title=f, xlabel="False-alarm rate", ylabel="Sensitivity")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(RES / "fig_roc_test.png", dpi=150); plt.close(fig)

    # PR curves on test
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for k, f in enumerate(FINDINGS):
        ax = axs[k]
        for name, d in preds.items():
            yt = meta.loc[d["test"]["rows"], f].to_numpy()
            pr, rc, _ = precision_recall_curve(yt, d["test"]["p"][:, k])
            ax.plot(rc, pr, label=f"{name} ({out[name][f]['test_pr_auc']:.3f})")
        ax.axhline(yt.mean(), ls=":", c="grey", label=f"prevalence ({yt.mean():.3f})")
        ax.set(title=f, xlabel="Sensitivity (recall)", ylabel="Precision")
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(RES / "fig_pr_test.png", dpi=150); plt.close(fig)

    # Worklist (triage) curve: read the queue in model-score order; share of positives found vs share of queue read
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for k, f in enumerate(FINDINGS):
        ax = axs[k]
        for name, d in preds.items():
            yt = meta.loc[d["test"]["rows"], f].to_numpy()
            order = np.argsort(-d["test"]["p"][:, k])
            found = np.cumsum(yt[order]) / yt.sum()
            ax.plot(np.arange(1, len(yt) + 1) / len(yt), found, label=name)
        ax.plot([0, 1], [0, 1], ls=":", c="grey", label="arrival order")
        ax.set(title=f, xlabel="Share of test worklist read", ylabel="Share of positive images found")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(RES / "fig_worklist_test.png", dpi=150); plt.close(fig)

    # Reliability diagrams (10 equal-count bins) on validation and on test, per finding
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    for row, split in enumerate(("val", "test")):
        for k, f in enumerate(FINDINGS):
            ax = axs[row, k]
            for name, d in preds.items():
                y = meta.loc[d[split]["rows"], f].to_numpy(); p = d[split]["p"][:, k]
                bins = np.array_split(np.argsort(p), 10)
                ax.plot([p[b].mean() for b in bins], [y[b].mean() for b in bins], "o-", ms=3,
                        label=f"{name} (Brier {np.mean((p - y) ** 2):.4f})")
            lim = ax.get_xlim()[1]
            ax.plot([0, lim], [0, lim], ls=":", c="grey", label="perfect calibration")
            ax.set(title=f"{f}, {split}", xlabel="Mean predicted probability (bin)", ylabel="Observed positive rate (bin)")
            ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(RES / "fig_calibration.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

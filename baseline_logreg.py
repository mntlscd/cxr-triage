"""Classical baseline: logistic regression on 32x32 downsampled pixels, one model per finding.

The regularisation strength C is chosen on the validation split. Saves val and test
probabilities to runs/logreg/; the metrics are computed by evaluate.py like for the CNNs.
Usage: python baseline_logreg.py
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from cxr.data import FINDINGS, load_cache, load_metadata

SIDE = 32


def features(cache, rows, bs=4096):
    out = []
    for i in range(0, len(rows), bs):
        x = torch.from_numpy(np.asarray(cache[np.sort(rows[i:i + bs])], dtype=np.float32) / 255.0)
        out.append(F.adaptive_avg_pool2d(x.unsqueeze(1), SIDE).flatten(1).numpy())
    return np.concatenate(out)


def main():
    out = Path("runs/logreg")
    out.mkdir(parents=True, exist_ok=True)
    meta, cache = load_metadata(), load_cache()
    rows = {s: np.sort(meta.index[meta.split == s].to_numpy()) for s in ("train", "val", "test")}
    t0 = time.time()
    X = {s: features(cache, r) for s, r in rows.items()}
    print("features", {s: v.shape for s, v in X.items()}, f"{time.time() - t0:.0f}s", flush=True)
    sc = StandardScaler().fit(X["train"])
    X = {s: sc.transform(v) for s, v in X.items()}

    P = {s: np.zeros((len(rows[s]), len(FINDINGS)), np.float32) for s in ("val", "test")}
    chosen = {}
    for k, f in enumerate(FINDINGS):
        y = {s: meta.loc[rows[s], f].to_numpy() for s in rows}
        best = None
        for C in (1e-4, 1e-3, 1e-2, 1e-1):
            m = LogisticRegression(C=C, max_iter=2000).fit(X["train"], y["train"])
            auc = roc_auc_score(y["val"], m.predict_proba(X["val"])[:, 1])
            print(f"{f} C={C:g} val ROC-AUC {auc:.4f}", flush=True)
            if best is None or auc > best[0]:
                best = (auc, C, m)
        chosen[f] = dict(C=best[1], val_roc_auc=round(best[0], 4))
        for s in ("val", "test"):
            P[s][:, k] = best[2].predict_proba(X[s])[:, 1]
    np.savez(out / "val_pred.npz", p=P["val"], rows=rows["val"])
    np.savez(out / "test_pred.npz", p=P["test"], rows=rows["test"])
    (out / "chosen.json").write_text(json.dumps(dict(features=f"{SIDE}x{SIDE} pixels, standardised", **chosen), indent=1))
    print(json.dumps(chosen), flush=True)


if __name__ == "__main__":
    main()

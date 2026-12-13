"""Per-finding metrics: ROC-AUC, PR-AUC, thresholded error rates, patient-level bootstrap CIs."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def aucs(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def threshold_for_sensitivity(y, p, target):
    """Largest threshold whose sensitivity on (y, p) is at least `target`. Picked on VALIDATION only."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return pos[k - 1]


def at_threshold(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum()); tn = int((~pred & (y == 0)).sum())
    sens = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, sensitivity=sens, false_alarm_rate=fp / max(fp + tn, 1),
                precision=prec, f1=2 * prec * sens / max(prec + sens, 1e-12))


def bootstrap_auc_ci(y, p, groups, n=1000, seed=0):
    """95% CI for ROC-AUC and PR-AUC, resampling PATIENTS (images of one patient are correlated)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    roc, pr = [], []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_g[g] for g in pick])
        if y[idx].min() == y[idx].max():
            continue
        roc.append(roc_auc_score(y[idx], p[idx]))
        pr.append(average_precision_score(y[idx], p[idx]))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(roc), q(pr)

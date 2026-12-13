"""Data figures and the split table: positives per split for each finding, and example images.

Usage: python scripts/data_figures.py
Writes results/fig_data_counts.png, results/fig_samples.png, results/data_splits.md
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.data import DATA, FINDINGS, load_metadata  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
RES.mkdir(exist_ok=True)
meta = load_metadata()
splits = ["train", "val", "test"]

lines = ["| Split | Images | Patients | " + " | ".join(f"{f} positives (%)" for f in FINDINGS) + " |",
         "|---|---|---|" + "---|" * len(FINDINGS)]
for s in splits:
    m = meta[meta.split == s]
    cells = [f"{int(m[f].sum())} ({100 * m[f].mean():.2f}%)" for f in FINDINGS]
    lines.append(f"| {s} | {len(m)} | {m['Patient ID'].nunique()} | " + " | ".join(cells) + " |")
(RES / "data_splits.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

fig, ax = plt.subplots(figsize=(7, 3.6))
w = 0.26
for j, s in enumerate(splits):
    m = meta[meta.split == s]
    prev = [100 * m[f].mean() for f in FINDINGS]
    b = ax.bar(np.arange(len(FINDINGS)) + (j - 1) * w, prev, w, label=f"{s} (n = {len(m):,})")
    ax.bar_label(b, fmt="%.1f", fontsize=8)
ax.set_xticks(range(len(FINDINGS)), FINDINGS)
ax.set_ylabel("Images with the finding (%)")
ax.set_title("NIH ChestX-ray14: prevalence per split (patient-disjoint)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RES / "fig_data_counts.png", dpi=150)
plt.close(fig)

# one example per finding (only that finding) plus one "No Finding", from the TRAIN split
picks = []
for f in FINDINGS + ["No Finding"]:
    m = meta[(meta.split == "train") & (meta["Finding Labels"] == f)]
    picks.append((f, m.iloc[0]))
fig, axs = plt.subplots(1, len(picks), figsize=(3 * len(picks), 3.7))
for ax, (f, r) in zip(axs, picks):
    ax.imshow(Image.open(DATA / "images" / r["Image Index"]), cmap="gray")
    ax.set_title(f"{f}\n{r['View Position']} view, {r['Patient Age']} y, {r['Patient Gender']}", fontsize=9)
    ax.axis("off")
fig.tight_layout()
fig.savefig(RES / "fig_samples.png", dpi=150)
plt.close(fig)

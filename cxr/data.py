"""NIH ChestX-ray14 metadata, labels, patient-level splits and the PyTorch dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

FINDINGS = ["Pneumonia", "Pneumothorax", "Cardiomegaly"]
DATA = Path(__file__).resolve().parents[1] / "data" / "nih256"
SEED = 0
VAL_FRACTION = 0.125          # of the official train/val patients (about 10% of all images)


def load_metadata(data_dir=DATA):
    """One row per image with the 3 binary targets and the split name.

    Split: the official NIH test_list.txt is the test set. The official train_val_list.txt
    is divided into train and val BY PATIENT, so no patient appears in two splits.
    """
    d = pd.read_csv(data_dir / "Data_Entry_2017.csv")
    d = d[["Image Index", "Finding Labels", "Patient ID", "Patient Age", "Patient Gender", "View Position"]].copy()
    labels = d["Finding Labels"].str.split("|")
    for f in FINDINGS:
        d[f] = labels.apply(lambda L, f=f: int(f in L))

    test = set((data_dir / "test_list.txt").read_text().split())
    d["split"] = np.where(d["Image Index"].isin(test), "test", "train")
    trval_pat = np.sort(d.loc[d.split == "train", "Patient ID"].unique())
    rng = np.random.default_rng(SEED)
    val_pat = set(rng.choice(trval_pat, size=int(round(VAL_FRACTION * len(trval_pat))), replace=False))
    d.loc[(d.split == "train") & d["Patient ID"].isin(val_pat), "split"] = "val"

    per_patient = d.groupby("Patient ID")["split"].nunique()
    assert (per_patient == 1).all(), "a patient appears in more than one split"
    return d.reset_index(drop=True)


def load_cache(data_dir=DATA):
    """uint8 array (N, 256, 256) in the row order of Data_Entry_2017.csv (see scripts/build_cache.py)."""
    return np.load(data_dir / "images_u8.npy", mmap_mode="r")


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class CXRDataset(Dataset):
    """Returns (3x224x224 float tensor, 3-vector of targets, row index).

    Train: random 224 crop from the 256 image plus small brightness/contrast jitter.
    No horizontal flip: it would move the heart to the right side, which matters for cardiomegaly.
    Eval: centre 224 crop.
    """

    def __init__(self, meta, cache, train, size=224):
        self.rows = meta.index.to_numpy()
        self.y = meta[FINDINGS].to_numpy(np.float32)
        self.cache, self.train, self.size = cache, train, size
        self.path = cache.filename if isinstance(cache, np.memmap) else None
        self.rng = np.random.default_rng()

    def __getstate__(self):
        # DataLoader workers on Windows receive the dataset by pickling: send the memmap path, not
        # the 7 GB array, and let each worker make its own random generator (else all crop alike).
        s = self.__dict__.copy()
        if self.path is not None:
            s["cache"] = None
        s["rng"] = None
        return s

    def __setstate__(self, s):
        self.__dict__.update(s)
        if self.cache is None:
            self.cache = np.load(self.path, mmap_mode="r")
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = np.asarray(self.cache[self.rows[i]])
        s, full = self.size, img.shape[0]
        if self.train:
            r, c = self.rng.integers(0, full - s + 1, size=2)
        else:
            r = c = (full - s) // 2
        x = torch.from_numpy(img[r:r + s, c:c + s].astype(np.float32) / 255.0)
        if self.train:
            x = (x - 0.5) * self.rng.uniform(0.9, 1.1) + 0.5 + self.rng.uniform(-0.05, 0.05)
            x = x.clamp(0, 1)
        x = (x.unsqueeze(0).expand(3, s, s) - IMAGENET_MEAN) / IMAGENET_STD
        return x, torch.from_numpy(self.y[i]), self.rows[i]

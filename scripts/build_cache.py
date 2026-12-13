"""Pack the downscaled PNGs into one uint8 array, row order = Data_Entry_2017.csv.

Output data/nih256/images_u8.npy, shape (112120, 256, 256), about 7.3 GB.
Training reads it with numpy memory mapping, so no PNG decoding happens during training.
Usage: python scripts/build_cache.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr.data import DATA  # noqa: E402

import pandas as pd  # noqa: E402

names = pd.read_csv(DATA / "Data_Entry_2017.csv")["Image Index"].tolist()
missing = [n for n in names if not (DATA / "images" / n).exists()]
if missing:
    sys.exit(f"{len(missing)} images missing, e.g. {missing[:3]}; finish scripts/download_nih.py first")

out = np.lib.format.open_memmap(DATA / "images_u8.tmp.npy", mode="w+", dtype=np.uint8, shape=(len(names), 256, 256))
for i, n in enumerate(names):
    a = np.asarray(Image.open(DATA / "images" / n))
    assert a.shape == (256, 256) and a.dtype == np.uint8, (n, a.shape, a.dtype)
    out[i] = a
    if i % 10000 == 0:
        print(i, flush=True)
out.flush()
del out
(DATA / "images_u8.tmp.npy").replace(DATA / "images_u8.npy")
print("done", len(names))

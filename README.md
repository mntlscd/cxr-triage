# Chest X-Ray Finding Detection: a worklist-prioritisation aid

**ECE 6210 Machine Intelligence, Fall 2026, George Washington University: final project**
**Team:** Emil Abasov · Zakir Hasanov

**Recorded presentation:** _link to be added_

## Summary

We score each frontal chest X-ray for three findings (pneumonia, pneumothorax, cardiomegaly) so that a
clinic's review queue can be ordered by how likely an image is to contain a finding. Every image is
still read by a clinician; the model only changes the reading order.

We fine-tune two ImageNet-pretrained CNNs (ResNet18, DenseNet121) with a 3-output sigmoid head on
NIH ChestX-ray14 and compare them with a logistic-regression baseline on 32 × 32 pixels and with the
trivial baselines (always negative, random ranking). Data are split by patient; the official NIH test
list is held out and scored once at the end.

_Results table: to be added from `results/summary.md`._

## Repository layout

| Path | What it does |
|---|---|
| `scripts/download_nih.py` | Streams the Kaggle NIH archive and stores every image as a 256 × 256 grayscale PNG |
| `scripts/build_cache.py` | Packs the images into one uint8 array for fast training |
| `cxr/data.py` | Labels, patient-level train/val split, dataset and augmentation |
| `cxr/models.py` | ResNet18 / DenseNet121 with a 3-output head |
| `cxr/metrics.py` | ROC-AUC, PR-AUC, threshold metrics, patient-level bootstrap CIs |
| `baseline_logreg.py` | Logistic-regression baseline |
| `train.py` | CNN training (train and validation splits only) |
| `evaluate.py` | One-time test-set evaluation, tables and figures in `results/` |
| `benchmark.py` | Parameters, model size, CPU/GPU latency, throughput |

## How to get the data

1. Create a Kaggle account and an API token (`~/.kaggle/kaggle.json`).
2. `python scripts/download_nih.py --out data/nih256`
   Downloads the NIH ChestX-ray14 release from <https://www.kaggle.com/datasets/nih-chest-xrays/data>
   (about 45 GB transferred, about 3.4 GB written), resumable.
3. `python scripts/build_cache.py`

## Install

Python 3.13. With an NVIDIA GPU:

```
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Run

```
python baseline_logreg.py
python train.py --model resnet18
python train.py --model densenet121
python evaluate.py
python benchmark.py
```

## AI use disclosure

_To be completed._

## Data source and references

- Wang X. et al., "ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised
  classification and localization of common thorax diseases," CVPR 2017.

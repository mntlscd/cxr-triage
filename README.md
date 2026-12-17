# Chest X-Ray Finding Detection: a worklist-prioritisation aid

**ECE 6210 Machine Intelligence, Fall 2026, George Washington University: final project**
**Team:** Emil Abasov · Zakir Hasanov

**Recorded presentation:** <https://youtu.be/6MJBCqWgFOw>

## Summary

We score each frontal chest X-ray for three findings (pneumonia, pneumothorax, cardiomegaly) so that a
clinic's review queue can be ordered by how likely an image is to contain a finding. Every image is
still read by a clinician; the model only changes the reading order.

We fine-tune two ImageNet-pretrained CNNs (ResNet18, DenseNet121) with a 3-output sigmoid head on
NIH ChestX-ray14 and compare them with a logistic-regression baseline on 32 × 32 pixels and with the
trivial baselines (always negative, random ranking). Data are split by patient; the official NIH test
list is held out and scored once at the end.

**Report:** [`ECE6210_Final_Abasov_Hasanov.pdf`](ECE6210_Final_Abasov_Hasanov.pdf) · **Slides:** [`ECE6210_Final_Slides_Abasov_Hasanov.pdf`](ECE6210_Final_Slides_Abasov_Hasanov.pdf)

Test list (25,596 images, 2,797 patients, scored once; 95% CIs from a patient-level bootstrap). Sensitivity and
false-alarm rate are at the threshold fixed on validation for sensitivity >= 0.80. Full tables: `results/summary.md`,
`results/experiments.md`.

| Model | Finding | ROC-AUC [95% CI] | Sensitivity | False-alarm rate |
|---|---|---|---|---|
| Logistic regression | Pneumonia | 0.595 [0.568, 0.621] | 0.856 | 0.749 |
| | Pneumothorax | 0.610 [0.584, 0.634] | 0.860 | 0.781 |
| | Cardiomegaly | 0.736 [0.711, 0.759] | 0.820 | 0.508 |
| ResNet18 | Pneumonia | 0.638 [0.612, 0.663] | 0.868 | 0.739 |
| | Pneumothorax | 0.835 [0.817, 0.853] | 0.895 | 0.419 |
| | Cardiomegaly | 0.889 [0.872, 0.903] | 0.769 | 0.170 |
| DenseNet121 | Pneumonia | 0.667 [0.642, 0.694] | 0.865 | 0.698 |
| | Pneumothorax | 0.838 [0.817, 0.856] | 0.916 | 0.491 |
| | Cardiomegaly | 0.890 [0.873, 0.905] | 0.746 | 0.138 |

Reading the top 20% of the DenseNet121-sorted worklist reaches 64% of pneumothorax and 80% of cardiomegaly images
(20% in arrival order). Pneumonia is not usable at this level.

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
| `analysis_experiments.py` | Learning curves, data-size curve, ImageNet vs random init, leakage test, seeds, paired model comparison |
| `scripts/data_figures.py` | Split table and data figures |
| `scripts/run_training_chain.py` | Runs every training job in sequence (what we used) |
| `report/`, `slides/` | LaTeX sources of the report and slides (compiled with tectonic) |

## How to get the data

1. Create a Kaggle account and an API token (`~/.kaggle/kaggle.json`).
2. `python scripts/download_nih.py --out data/nih256`
   Downloads the NIH ChestX-ray14 release from <https://www.kaggle.com/datasets/nih-chest-xrays/data>
   (about 45 GB transferred, 3.2 GB of PNGs written), resumable.
3. `python scripts/build_cache.py` (writes a 7.3 GB uint8 array, `data/nih256/images_u8.npy`)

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
python train.py --model resnet18 --epochs 8
python train.py --model densenet121 --epochs 8
# experiments (ResNet18, same recipe)
python train.py --model resnet18 --epochs 8 --split image --out runs/r18_imagesplit
python train.py --model resnet18 --epochs 8 --train-frac 0.1 --out runs/r18_frac0.1   # also 0.25, 0.5
python train.py --model resnet18 --epochs 8 --seed 1 --out runs/r18_seed1             # also seed 2
python train.py --model resnet18 --epochs 8 --no-pretrain --out runs/r18_scratch
python evaluate.py              # scores the test list once
python analysis_experiments.py
python benchmark.py
python scripts/data_figures.py
```
Or run all training jobs in sequence with `python scripts/run_training_chain.py`. On our laptop (RTX 3060 Laptop GPU, 6 GB)
ResNet18 took 32 min and DenseNet121 83 min for 8 epochs, including pauses from a GPU temperature guard (`--hot 80 --cool 70`).

## AI use disclosure

We used Claude (Anthropic), through the Claude Code command-line tool, as a programming and writing assistant under our
supervision. It wrote most of the code, ran the experiments on our laptop, and drafted the report and slides. We defined the
problem and the evaluation design, reviewed the code, outputs and text, and decided what to keep. Every number in the report,
slides and this README is produced by the code in this repository.

## Data source and references

- Wang X. et al., "ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised
  classification and localization of common thorax diseases," CVPR 2017.
- He K. et al., "Deep residual learning for image recognition," CVPR 2016.
- Huang G. et al., "Densely connected convolutional networks," CVPR 2017.

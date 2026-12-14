"""Wait for the download, then: build cache -> ResNet18 -> DenseNet121 -> logistic baseline -> ResNet18 experiments.

Stops before evaluate.py on purpose: validation results are reviewed first, the test list is scored once afterwards.
Each step's output goes to logs/<step>.log; progress lines go to logs/chain.log.
Usage: python scripts/run_training_chain.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)
R18 = ["train.py", "--model", "resnet18", "--epochs", "8"]
RX = R18 + ["--workers", "2"]   # experiments: 2 loader workers (4 left too little RAM free; warden killed one at 03:05 on 12-14)
STEPS = [
    ("cache", ["scripts/build_cache.py"]),
    ("resnet18", R18),
    ("densenet121", ["train.py", "--model", "densenet121", "--epochs", "8"]),
    ("logreg", ["baseline_logreg.py"]),
    # experiments (all ResNet18, same recipe)
    ("r18_imagesplit", R18 + ["--split", "image", "--out", "runs/r18_imagesplit"]),
    ("r18_frac0.1", RX + ["--train-frac", "0.1", "--out", "runs/r18_frac0.1"]),
    ("r18_frac0.25", RX + ["--train-frac", "0.25", "--out", "runs/r18_frac0.25"]),
    ("r18_frac0.5", RX + ["--train-frac", "0.5", "--out", "runs/r18_frac0.5"]),
    ("r18_seed1", RX + ["--seed", "1", "--out", "runs/r18_seed1"]),
    ("r18_seed2", RX + ["--seed", "2", "--out", "runs/r18_seed2"]),
    ("r18_scratch", RX + ["--no-pretrain", "--out", "runs/r18_scratch"]),
]


def log(msg):
    with open(LOGS / "chain.log", "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


dl = ROOT / "data" / "download.log"
while "DONE" not in dl.read_text(errors="replace"):
    time.sleep(30)
log("download done: " + [ln for ln in dl.read_text().splitlines() if ln.startswith("DONE")][-1])

for name, cmd in STEPS:
    if name == "cache" and (ROOT / "data" / "nih256" / "images_u8.npy").exists():
        continue
    if name == "logreg" and (ROOT / "runs" / "logreg" / "chosen.json").exists():
        continue                                    # deterministic; a rerun only costs ~8 GB RAM
    if (LOGS / f"{name}.log").exists() and "TRAIN_END" in (LOGS / f"{name}.log").read_text(errors="replace"):
        continue                                    # finished in an earlier run of the chain
    log(f"start {name}")
    with open(LOGS / f"{name}.log", "w") as out:
        rc = subprocess.run([PY, "-u", *cmd], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                            creationflags=0x08000000).returncode
    log(f"end {name} rc={rc}")
    if rc != 0:
        log(f"STEP_FAILED {name}")
        if name == "cache":
            log("CHAIN_FAILED")
            sys.exit(rc)
log("CHAIN_DONE")

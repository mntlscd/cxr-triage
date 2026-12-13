"""Computation, memory and latency of the trained models on this machine.

Reports parameters, FP32 weight size, CPU batch-1 latency (median and p90 of 50 runs after 10 warm-up runs;
also median of 20 runs on a single CPU thread),
GPU batch-1 latency and GPU FP16 throughput at batch 64, plus training time and peak GPU memory from history.json.
Usage: python benchmark.py
Writes results/benchmark.json
"""
import io
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from cxr.models import build


def timed(fn, n, warm=10, sync=False):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        if sync:
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if sync:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return np.array(ts)


@torch.no_grad()
def main():
    torch.backends.cudnn.benchmark = True
    res = {"machine": dict(cpu=platform.processor(), torch_threads=torch.get_num_threads(),
                           gpu=torch.cuda.get_device_name(0), torch=torch.__version__)}
    for name in ("resnet18", "densenet121"):
        m = build(name, pretrained=False).eval()
        n_params = sum(p.numel() for p in m.parameters())
        buf = io.BytesIO(); torch.save(m.state_dict(), buf)
        x1 = torch.randn(1, 3, 224, 224)
        cpu = timed(lambda: m(x1), 50) * 1000
        nt = torch.get_num_threads()
        torch.set_num_threads(1)
        cpu1 = timed(lambda: m(x1), 20, warm=3) * 1000
        torch.set_num_threads(nt)
        g = m.cuda()
        x1g = x1.cuda()
        gpu1 = timed(lambda: g(x1g), 100, sync=True) * 1000
        x64 = torch.randn(64, 3, 224, 224, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            t64 = timed(lambda: g(x64), 30, sync=True)
        r = dict(params_millions=round(n_params / 1e6, 2), weights_fp32_mb=round(len(buf.getvalue()) / 1e6, 1),
                 cpu_batch1_ms_median=round(float(np.median(cpu)), 1), cpu_batch1_ms_p90=round(float(np.percentile(cpu, 90)), 1),
                 cpu_1thread_batch1_ms_median=round(float(np.median(cpu1)), 1),
                 gpu_batch1_ms_median=round(float(np.median(gpu1)), 2),
                 gpu_fp16_batch64_images_per_s=round(64 / float(np.median(t64))))
        h = Path("runs") / name / "history.json"
        if h.exists():
            hist = json.loads(h.read_text())
            r["train_seconds_per_epoch_median"] = float(np.median([e["train_seconds"] for e in hist]))
            r["train_peak_gpu_mb"] = max(e["peak_gpu_mb"] for e in hist)
            r["epochs"] = len(hist)
        res[name] = r
        del g; torch.cuda.empty_cache()
        print(name, r, flush=True)
    res["logreg"] = dict(params_millions=round((32 * 32 + 1) * 3 / 1e6, 4), note="32x32 pixels -> 3 logistic regressions")
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

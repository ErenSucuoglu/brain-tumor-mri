"""Parameters, GFLOPs and latency of all models: python -m btmri.efficiency

Classifiers are measured at 224 pixels (reports/efficiency.csv), segmentation models at 256
(reports/efficiency_segmentation.csv).

GFLOPs count one multiply-add as one operation, as in the model papers. Latency is the median time
for one image, so all models must be measured on the same machine. No weights are downloaded.
"""

import time
from functools import partial

import pandas as pd
import timm.layers
import torch
from torch.utils.flop_counter import FlopCounterMode

from btmri.config import load_config
from btmri.data import ROOT
from btmri.models import SEGMENTERS, build_classifier, build_segmenter
from btmri.utils import get_device


@torch.no_grad()
def measure(build, size: int, device, repeats: int = 50, warmup: int = 10) -> dict:
    x = torch.randn(1, 3, size, size)
    # The counter does not see inside fused attention, so it is off for counting only.
    timm.layers.set_fused_attn(False)
    with FlopCounterMode(display=False) as counter:
        build().eval()(x)
    timm.layers.set_fused_attn(True)
    model, x = build().eval().to(device), x.to(device)
    times = []
    for _ in range(warmup + repeats):
        start = time.perf_counter()
        model(x).cpu()  # copying the result back waits for the device
        times.append(time.perf_counter() - start)
    return {
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "gflops": counter.get_total_flops() / 2e9,
        "latency_ms": 1000 * float(pd.Series(times[warmup:]).median()),
    }


def main() -> None:
    device, data = get_device(), load_config("base")["data"]
    name = torch.cuda.get_device_name() if device.type == "cuda" else device.type
    for file, build, models, size in (
        ("efficiency", build_classifier, load_config("models"), data["image_size"]),
        ("efficiency_segmentation", build_segmenter, SEGMENTERS, data["seg_image_size"]),
    ):
        rows = [{"model": m, **measure(partial(build, m, pretrained=False), size, device)}
                for m in models]
        table = pd.DataFrame(rows).assign(device=name)
        table.to_csv(ROOT / f"reports/{file}.csv", index=False)
        print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

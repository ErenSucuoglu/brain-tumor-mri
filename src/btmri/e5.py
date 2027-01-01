"""E5, U-Net vs. SegFormer: python -m btmri.e5 [--hours 8] [--mirror DIR]

1. Pilot: 10 epochs, one separate seed, four learning rates per model; the better validation
   Dice decides, so no model loses just because of a bad learning rate.
2. Three seeds per model. Repeating the command continues a stopped session.
3. Tables for the validation patients.

The test patients are read only by `python -m btmri.e5 --final`, once, at the end of the project.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from btmri import experiments as ex
from btmri.images import load_split
from btmri.models import SEGMENTERS, build_segmenter
from btmri.seg_metrics import load_scores, mean_scores, summarize_scores
from btmri.segment import MaskDataset, score_table
from btmri.utils import get_device

SEEDS = (0, 1, 2)
RATES = (3e-5, 1e-4, 3e-4, 1e-3)
PILOT_SEED, PILOT_EPOCHS = 100, 10


def pilot_jobs() -> list[dict]:
    return [
        {"module": "btmri.segment", "experiment": "e5_pilot", "name": f"{m}_lr{lr:g}", "model": m,
         "lr": lr, "seed": PILOT_SEED, "epochs": PILOT_EPOCHS, "patience": PILOT_EPOCHS}
        for m in SEGMENTERS for lr in RATES
    ]


def choose(jobs: list[dict]) -> dict[str, float]:
    """Learning rate with the highest validation Dice of each model."""
    rows = [
        {"model": j["model"], "lr": j["lr"],
         "val_dice": pd.read_csv(ex.folder(j) / "history.csv")["val_dice"].max()}
        for j in jobs
    ]
    table = pd.DataFrame(rows).sort_values("val_dice", ascending=False)
    table.to_csv(ex.RUNS / "e5_pilot/pilot.csv", index=False)
    return table.drop_duplicates("model").set_index("model")["lr"].to_dict()


def main_jobs(rates: dict[str, float]) -> list[dict]:
    return [
        {"module": "btmri.segment", "keep": True, "experiment": "e5", "name": m, "model": m,
         "lr": rates[m], "seed": s}
        for s in SEEDS for m in SEGMENTERS
    ]


def report(part: str) -> None:
    folder = ex.RUNS / "e5"
    table, tests = summarize_scores(load_scores(folder, part))
    table.to_csv(folder / f"summary_{part}.csv", index=False)
    tests.to_csv(folder / f"tests_{part}.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(tests.round(4).to_string(index=False))


def final_test() -> None:
    device, data = get_device(), None
    for job in main_jobs(dict.fromkeys(SEGMENTERS, 0.0)):
        run = ex.folder(job)
        if not ex.finished(job):
            raise SystemExit(f"{run.name} is not finished")
        config = json.loads((run / "config.json").read_text())
        data = data or MaskDataset(
            load_split(config["split_file"], "test", final=True), size=config["size"]
        )
        model = build_segmenter(config["model"], pretrained=False)
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        scores = score_table(model.to(device), data, device)
        scores.to_csv(run / "test_scores.csv", index=False)
        (run / "test_metrics.json").write_text(json.dumps(mean_scores(scores), indent=2))
    report("test")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hours", type=float, default=8, help="start no new run after this time")
    p.add_argument("--mirror", type=Path, help="second folder for the finished runs")
    p.add_argument("--final", action="store_true", help="test patients (once, at the end)")
    args = p.parse_args()
    if args.final:
        return final_test()
    deadline, gpus = ex.start_session(args.hours, args.mirror)
    jobs = pilot_jobs()
    if not ex.run_all(jobs, deadline, gpus, args.mirror):
        raise SystemExit("The pilot is incomplete; run the same command again")
    rates = choose(jobs)
    print(rates, flush=True)
    if not ex.run_all(main_jobs(rates), deadline, gpus, args.mirror):
        raise SystemExit("E5 is incomplete; run the same command again")
    report("val")


if __name__ == "__main__":
    main()

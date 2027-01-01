"""E6, multi-task vs. single-task: python -m btmri.e6 [--hours 8] [--mirror DIR]

1. Lambda: 0.5, 1 and 2 for each encoder, 12 epochs, one separate seed. The mean of the validation
   macro-F1 (BDNeuro) and the validation Dice (figshare) decides.
2. ResNet-50 and Swin-T, each as multi-task and as single-task model, five seeds.
   Repeating the command continues a stopped session.
3. Tables for the validation images.

Training uses the recipe in configs/base.yaml, so the choices of E1 and E2 and the tuned learning
rate of both models must be written there first; otherwise this stops at once. Test images are read only by `python -m btmri.e6 --final`, once, at the end.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from btmri import experiments as ex
from btmri.config import load_config
from btmri.images import load_split
from btmri.multitask import MODELS, TASKS, JointDataset, evaluate, make_model, part_of
from btmri.seg_metrics import load_scores, summarize_scores
from btmri.summary import load_predictions, summarize
from btmri.utils import get_device

LAMBDAS = (0.5, 1.0, 2.0)
PILOT_SEED, PILOT_EPOCHS = 100, 12


def pilot_jobs() -> list[dict]:
    return [
        {"module": "btmri.multitask", "experiment": "e6_pilot", "name": f"{m}_lam{lam:g}",
         "model": m, "task": "multi", "lam": lam, "seed": PILOT_SEED, "epochs": PILOT_EPOCHS,
         "patience": PILOT_EPOCHS}
        for m in MODELS for lam in LAMBDAS
    ]


def choose(jobs: list[dict]) -> dict[str, float]:
    rows = []
    for job in jobs:
        result = json.loads((ex.folder(job) / "metrics.json").read_text())
        f1, dice = result["val"]["macro_f1"], result["val_masks"]["dice"]
        rows.append({"model": job["model"], "lam": job["lam"], "val_macro_f1": f1,
                     "val_dice": dice, "mean": (f1 + dice) / 2})
    table = pd.DataFrame(rows).sort_values("mean", ascending=False)
    table.to_csv(ex.RUNS / "e6_pilot/pilot.csv", index=False)
    return table.drop_duplicates("model").set_index("model")["lam"].to_dict()


def main_jobs(lams: dict[str, float]) -> list[dict]:
    return [
        {"module": "btmri.multitask", "keep": True, "experiment": "e6", "name": f"{m}_{task}",
         "model": m, "task": task, **({"lam": lams[m]} if task == "multi" else {}), "seed": s}
        for s in load_config("base")["seeds"] for m in MODELS for task in TASKS
    ]


def report(part: str) -> None:
    """Classification on BDNeuro and figshare, and masks. Finished E5 runs join the mask table."""
    folder = ex.RUNS / "e6"
    tables = {
        name: summarize(load_predictions(folder, name)) for name in (part, f"figshare_{part}")
    }
    masks = load_scores(folder, part) | load_scores(ex.RUNS / "e5", part)
    tables[f"masks_{part}"] = summarize_scores(masks)
    for name, (table, tests) in tables.items():
        table.to_csv(folder / f"summary_{name}.csv", index=False)
        tests.to_csv(folder / f"tests_{name}.csv", index=False)
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")


def final_test() -> None:
    jobs = main_jobs(dict.fromkeys(MODELS, 0.0))
    if missing := [ex.folder(j).name for j in jobs if not ex.finished(j)]:
        raise SystemExit(f"not finished: {missing}")
    device, parts = get_device(), None
    for run in map(ex.folder, jobs):
        config = json.loads((run / "config.json").read_text())
        if parts is None:
            df = load_split(config["split_file"], "test", final=True)
            parts = {d: JointDataset(part_of(df, d), size=config["size"])
                     for d in ("bdneuro", "figshare")}
        model = make_model(config, pretrained=False)
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        result = evaluate(model.to(device), parts, config, run, "test", device)
        (run / "test_metrics.json").write_text(json.dumps(result, indent=2))
    report("test")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hours", type=float, default=8, help="start no new run after this time")
    p.add_argument("--mirror", type=Path, help="second folder for the finished runs")
    p.add_argument("--final", action="store_true", help="test images (once, at the end)")
    args = p.parse_args()
    if args.final:
        return final_test()
    if missing := [m for m in MODELS if m not in load_config("base")["train"]["lr_by_model"]]:
        raise SystemExit(f"first write the tuned learning rate of {missing} to configs/base.yaml")
    deadline, gpus = ex.start_session(args.hours, args.mirror)
    jobs = pilot_jobs()
    if not ex.run_all(jobs, deadline, gpus, args.mirror):
        raise SystemExit("The pilot is incomplete; run the same command again")
    lams = choose(jobs)
    print(lams, flush=True)
    if not ex.run_all(main_jobs(lams), deadline, gpus, args.mirror):
        raise SystemExit("E6 is incomplete; run the same command again")
    report("val")


if __name__ == "__main__":
    main()

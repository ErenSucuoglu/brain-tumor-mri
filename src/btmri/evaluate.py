"""Test trained classifiers without retraining: python -m btmri.evaluate runs/e3 external_glioma ...

Works for E3 and E6. Of a multi-task model only the classifier is used.

Reads splits/<name>.csv and writes <name>_predictions.csv into each run. BDNeuro and figshare
test images are refused unless --final is given, which is for the last step of the project only.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from btmri.images import MRIDataset, load_split
from btmri.metrics import classification_metrics
from btmri.train import make_model, predict, prediction_table
from btmri.utils import get_device


def load_run(run: Path, device) -> tuple[torch.nn.Module, dict]:
    config = json.loads((run / "config.json").read_text())
    model = make_model(config | {"mode": "scratch"})  # weights come from the run itself
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if config.get("task") == "multi":
        part = "classifier."
        state = {k.removeprefix(part): v for k, v in state.items() if k.startswith(part)}
    model.load_state_dict(state)
    return model.to(device).eval(), config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("experiment", type=Path)
    p.add_argument("splits", nargs="+", help="file names in splits/ without .csv")
    p.add_argument("--part", default="external", help="value of the split column")
    p.add_argument("--final", action="store_true", help="allow the test set (once, at the end)")
    args = p.parse_args()
    # Several files, such as one per external class, are scored together as one set.
    df = pd.concat([load_split(s, args.part, args.final) for s in args.splits], ignore_index=True)
    name = args.part if args.part == "external" else f"{args.splits[0]}_{args.part}"
    runs = sorted(f.parent for f in args.experiment.glob("*/metrics.json"))
    if not runs:
        raise SystemExit(f"no finished runs in {args.experiment}")
    device, data = get_device(), None
    for run in runs:
        model, config = load_run(run, device)
        if data is None:
            data = MRIDataset(df, size=config["size"])
        probs = predict(model, data, device)
        prediction_table(data, probs, config["classes"]).to_csv(
            run / f"{name}_predictions.csv", index=False
        )
        m = classification_metrics(data.labels.numpy(), probs, config["classes"])
        (run / f"{name}_metrics.json").write_text(json.dumps(m, indent=2))
        print(f"{run.name}: accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

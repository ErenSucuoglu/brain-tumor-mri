"""Prepare experiments for Kaggle or Colab: python -m btmri.cloud kaggle --user <name> [--job e5]
or python -m btmri.cloud colab [--job e5]

The job is e1_e2 (default), e5 or e6. Kaggle: build/dataset (code, configs, split file and images of
the train and validation splits) and build/kernel (the notebook script); for E5 and E6 the same
below build/e5 and build/e6. Colab: build/colab with the zip file for notebooks/<job>_colab.ipynb. Test images are left out on purpose, so no experiment in the
cloud can touch them. This only prepares files; it sends nothing.
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from btmri.data import DATA, ROOT, SPLITS

CHECKS = (("resnet50", "finetune"), ("vit_b16", "linear"), ("efficientnet_b0", "finetune"))
JOBS = {
    "e1_e2": {
        "name": "btmri-e1-e2", "folder": "", "zip": "btmri.zip", "split": "bdneuro_patient",
        "module": "btmri.experiments",
        "checks": [["btmri.train", "--model", m, "--mode", mode] for m, mode in CHECKS],
        "after": [["btmri.summary", "runs/e1"], ["btmri.summary", "runs/e2"]],
    },
    "e5": {
        "name": "btmri-e5", "folder": "e5", "zip": "btmri_e5.zip", "split": "figshare",
        "module": "btmri.e5",
        "checks": [["btmri.segment", "--model", m] for m in ("unet", "segformer")],
        "after": [],
    },
    "e6": {
        "name": "btmri-e6", "folder": "e6", "zip": "btmri_e6.zip", "split": "combined",
        "module": "btmri.e6",
        "checks": [["btmri.multitask", "--model", m, "--task", "multi", "--lam", "1"]
                   for m in ("resnet50", "swin_t")],
        "after": [],
    },
}

RUNNER = '''"""Experiments on Kaggle. Finished runs from an attached earlier output are reused."""
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

INPUT, WORK, CODE = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/btmri")
packed = next(INPUT.rglob("btmri*.zip"), None)
if packed:
    zipfile.ZipFile(packed).extractall(CODE)
else:  # Kaggle unpacks uploaded zip files by itself
    config = next(p for p in INPUT.rglob("base.yaml") if p.parent.name == "configs")
    shutil.copytree(config.parents[1], CODE)
runs = WORK / "runs"
earlier = next((p for p in INPUT.rglob("runs") if any(p.glob("*/*/metrics.json"))), None)
if earlier:
    shutil.copytree(earlier, runs)
runs.mkdir(exist_ok=True)
(CODE / "runs").symlink_to(runs)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm==1.0.32",
                "segmentation-models-pytorch==0.6.0"], check=True)
import torch

print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
env = os.environ | {"PYTHONPATH": str(CODE / "src")}


def run(module, *options, **kwargs):
    subprocess.run([sys.executable, "-m", module, *options], cwd=CODE, env=env, **kwargs)


if not CHECK_ONLY:
    torch.ones(1).cuda() + 1  # stop at once if this GPU does not work
# Short runs with pretrained weights first, so a setup problem shows up in minutes.
for module, *options in CHECKS:
    run(module, "--experiment", "check", "--fraction", "0.05", "--epochs", "2", "--drop-weights",
        *options, check=True)
if CHECK_ONLY:  # no GPU: only see that the files, packages and pretrained weights work
    sys.exit()
run("MODULE", "--hours", "HOURS", check=True)
for module, *options in AFTER:
    run(module, *options)
'''


def pack(target: Path, split_file: str) -> None:
    """Code, configs and the train and validation images (and masks) in one zip file."""
    split = pd.read_csv(SPLITS / f"{split_file}.csv")
    split = split[split["split"].isin(["train", "val"])]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [*(ROOT / "src/btmri").glob("*.py"), *(ROOT / "configs").glob("*.yaml")]:
            z.write(f, f.relative_to(ROOT))
        z.writestr(f"splits/{split_file}.csv", split.to_csv(index=False))
        for column in ("path", "mask_path"):
            for path in split[column].dropna() if column in split else []:
                z.write(DATA / path, f"data/{path}")
    print(f"{len(split)} images, {target.stat().st_size / 1e6:.0f} MB in {target}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("target", choices=["kaggle", "colab"])
    p.add_argument("--job", choices=list(JOBS), default="e1_e2")
    p.add_argument("--user", help="Kaggle name")
    p.add_argument("--hours", type=float, default=8)
    p.add_argument("--check", action="store_true", help="short CPU notebook, uses no GPU quota")
    args = p.parse_args()
    job = JOBS[args.job]
    name = f"{job['name']}-check" if args.check else job["name"]
    if args.target == "colab":
        colab, notebook = ROOT / "build/colab", f"{args.job}_colab.ipynb"
        colab.mkdir(parents=True, exist_ok=True)
        pack(colab / job["zip"], job["split"])
        shutil.copyfile(ROOT / "notebooks" / notebook, colab / notebook)
        return
    if not args.user:
        p.error("kaggle needs --user")
    build = ROOT / "build" / job["folder"]
    for sub in ("dataset", "kernel"):
        shutil.rmtree(build / sub, ignore_errors=True)
        (build / sub).mkdir(parents=True)

    pack(build / "dataset" / job["zip"], job["split"])
    dataset = f"{args.user}/{job['name']}-input"
    (build / "dataset/dataset-metadata.json").write_text(json.dumps({
        "title": f"{job['name']}-input", "id": dataset, "licenses": [{"name": "other"}],
    }, indent=2))
    script = RUNNER
    for key, value in {"HOURS": args.hours, "CHECK_ONLY": args.check, "CHECKS": job["checks"],
                       "MODULE": job["module"], "AFTER": job["after"]}.items():
        script = script.replace(key, str(value))
    (build / "kernel/run.py").write_text(script)
    (build / "kernel/kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{name}", "title": name, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": str(not args.check).lower(),
        "enable_internet": "true", "dataset_sources": [dataset], "kernel_sources": [],
        "competition_sources": [], **({} if args.check else {"machine_shape": "NvidiaTeslaT4"}),
    }, indent=2))


if __name__ == "__main__":
    main()

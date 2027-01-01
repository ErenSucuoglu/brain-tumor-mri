"""Run E1 and E2 one after another on all GPUs: python -m btmri.experiments [--hours 8]

1. Pilot: 8 epochs, one separate seed. Picks the learning rate of every setting and the better
   CNN for E2, on validation data only, so no setting loses just because of a bad learning rate.
2. E1: ResNet-50 and ViT-B/16, each from scratch, as a linear probe and fully fine-tuned.
3. E2: the better CNN with three augmentation levels and with AdamW or SGD.

Finished runs are skipped, so the same command continues a stopped session. With --mirror every
finished run is also copied to a second folder (Google Drive on Colab) and fetched from there at
the start. The test set is never read.
"""

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import torch

from btmri.train import RUNS

SEEDS = (0, 1, 2)
PILOT_SEED, PILOT_EPOCHS = 100, 8
CNNS = ("resnet50", "efficientnet_b0")
RATES = {
    ("finetune", "adamw"): (3e-5, 1e-4, 3e-4, 1e-3),
    ("linear", "adamw"): (1e-3, 3e-3, 1e-2),
    ("scratch", "adamw"): (1e-4, 3e-4, 1e-3),
    ("finetune", "sgd"): (3e-3, 1e-2, 3e-2),
}


def pilot_jobs() -> list[dict]:
    settings = [(m, mode, "adamw") for m in ("resnet50", "vit_b16")
                for mode in ("finetune", "linear", "scratch")]
    settings += [("efficientnet_b0", "finetune", "adamw")]
    settings += [(m, "finetune", "sgd") for m in CNNS]
    return [
        {"experiment": "pilot", "name": f"{m}_{mode}_{opt}_lr{lr:g}", "model": m, "mode": mode,
         "optimizer": opt, "augment": "full", "lr": lr, "seed": PILOT_SEED,
         "epochs": PILOT_EPOCHS, "patience": PILOT_EPOCHS}
        for m, mode, opt in settings for lr in RATES[mode, opt]
    ]


def choose(jobs: list[dict]) -> dict:
    """Best learning rate per setting and best CNN: highest macro-F1, then lowest loss."""
    rows = []
    for job in jobs:
        history = pd.read_csv(folder(job) / "history.csv")
        best = history.sort_values(["val_macro_f1", "val_loss"], ascending=[False, True]).iloc[0]
        rows.append({k: job[k] for k in ("model", "mode", "optimizer", "lr")}
                    | {"val_macro_f1": best["val_macro_f1"], "val_loss": best["val_loss"]})
    table = pd.DataFrame(rows).sort_values(["val_macro_f1", "val_loss"], ascending=[False, True])
    table.to_csv(RUNS / "pilot/pilot.csv", index=False)
    top = table.drop_duplicates(["model", "mode", "optimizer"])
    lr = {f"{r.model}/{r.mode}/{r.optimizer}": r.lr for r in top.itertuples()}
    tuned = top[top["model"].isin(CNNS) & (top["mode"] == "finetune")]
    choice = {"lr": lr, "best_cnn": tuned[tuned["optimizer"] == "adamw"].iloc[0]["model"]}
    (RUNS / "pilot/choice.json").write_text(json.dumps(choice, indent=2))
    return choice


def main_jobs(choice: dict) -> list[dict]:
    def job(experiment, model, mode="finetune", optimizer="adamw", augment="full"):
        return [
            {"experiment": experiment, "name": f"{model}_{mode}_{augment}_{optimizer}",
             "model": model, "mode": mode, "optimizer": optimizer, "augment": augment,
             "lr": choice["lr"][f"{model}/{mode}/{optimizer}"], "seed": s}
            for s in SEEDS
        ]

    jobs = [j for m in ("resnet50", "vit_b16") for mode in ("finetune", "linear", "scratch")
            for j in job("e1", m, mode)]
    cnn = choice["best_cnn"]
    for augment in ("full", "geometric", "none"):
        jobs += job("e2", cnn, augment=augment)
    return jobs + job("e2", cnn, optimizer="sgd")


def folder(job: dict) -> Path:
    return RUNS / job["experiment"] / f"{job['name']}_s{job['seed']}"


def finished(job: dict) -> bool:
    return (folder(job) / "metrics.json").exists()


def mirror_run(job: dict, mirror: Path | None) -> None:
    """Copy a finished run; metrics.json goes last, because it marks the copy as complete."""
    if mirror is None:
        return
    source, target = folder(job), mirror / folder(job).relative_to(RUNS)
    target.mkdir(parents=True, exist_ok=True)
    for f in sorted(source.iterdir(), key=lambda f: f.name == "metrics.json"):
        shutil.copyfile(f, target / f.name)


def restore(mirror: Path) -> int:
    """Fetch the finished runs of earlier sessions."""
    done = [f.parent for f in mirror.glob("*/*/metrics.json")]
    for run in done:
        shutil.copytree(run, RUNS / run.relative_to(mirror), dirs_exist_ok=True)
    return len(done)


def launch(job: dict, gpu: int) -> int:
    """Start one run. `module` and `keep` describe the job itself; the rest are its options."""
    command = [sys.executable, "-m", job.get("module", "btmri.train")]
    if not job.get("keep"):
        command.append("--drop-weights")
    for key, value in job.items():
        if key in ("module", "keep"):
            continue
        command += [f"--{key}", str(value)]
    folder(job).mkdir(parents=True, exist_ok=True)
    with open(folder(job) / "log.txt", "a") as log:
        return subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT,
            env=os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)},
        ).returncode


def run_all(jobs: list[dict], deadline: float, gpus: int, mirror: Path | None = None) -> bool:
    """True if every job is finished. Nothing new starts after the deadline."""
    # The full/AdamW setting of E2 can be the same run as in E1; it is copied, not trained twice.
    twins = {j["name"] + str(j["seed"]): j for j in jobs if j["experiment"] == "e1"}
    copies = [j for j in jobs if j["experiment"] == "e2" and j["name"] + str(j["seed"]) in twins]
    waiting: queue.Queue = queue.Queue()
    for job in jobs:
        if not finished(job) and job not in copies:
            waiting.put(job)

    def work(gpu: int) -> None:
        while time.time() < deadline:
            try:
                job = waiting.get_nowait()
            except queue.Empty:
                return
            start = time.time()
            code = launch(job, gpu)
            if code == 0:
                mirror_run(job, mirror)
            state = "done" if code == 0 else f"FAILED ({code}), see log.txt"
            print(f"gpu {gpu} {job['experiment']}/{job['name']} s{job['seed']}: {state}, "
                  f"{(time.time() - start) / 60:.1f} min, {waiting.qsize()} waiting", flush=True)

    threads = [threading.Thread(target=work, args=(g,)) for g in range(gpus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for job in copies:
        twin = twins[job["name"] + str(job["seed"])]
        if finished(twin) and not finished(job):
            shutil.copytree(folder(twin), folder(job), dirs_exist_ok=True)
            mirror_run(job, mirror)
    missing = [f"{j['experiment']}/{folder(j).name}" for j in jobs if not finished(j)]
    print(f"{len(jobs) - len(missing)} of {len(jobs)} finished; missing: {missing}", flush=True)
    return not missing


def start_session(hours: float, mirror: Path | None) -> tuple[float, int]:
    """Deadline and number of GPUs; fetches the finished runs of earlier sessions."""
    if mirror:
        mirror.mkdir(parents=True, exist_ok=True)
        print(f"{restore(mirror)} finished runs fetched from {mirror}", flush=True)
    return time.time() + 3600 * hours, max(torch.cuda.device_count(), 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hours", type=float, default=8, help="start no new run after this time")
    p.add_argument("--mirror", type=Path, help="second folder for the finished runs")
    args = p.parse_args()
    deadline, gpus = start_session(args.hours, args.mirror)
    jobs = pilot_jobs()
    if not run_all(jobs, deadline, gpus, args.mirror):
        raise SystemExit("The pilot is incomplete; run the same command again")
    choice = choose(jobs)
    print(json.dumps(choice, indent=2), flush=True)
    if not run_all(main_jobs(choice), deadline, gpus, args.mirror):
        raise SystemExit("E1/E2 are incomplete; run the same command again")


if __name__ == "__main__":
    main()

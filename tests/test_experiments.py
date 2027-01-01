import json
import time

import pandas as pd

from btmri import experiments as ex


def fake_launch(job, gpu):
    out = ex.folder(job)
    out.mkdir(parents=True, exist_ok=True)
    good = job["lr"] in (1e-4, 3e-3) and job["model"] != "resnet50"
    pd.DataFrame({"val_macro_f1": [0.5, 0.9 if good else 0.8], "val_loss": [1, 0.3]}).to_csv(
        out / "history.csv", index=False
    )
    (out / "metrics.json").write_text("{}")
    return 0


def test_whole_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    monkeypatch.setattr(ex, "launch", fake_launch)
    jobs = ex.pilot_jobs()
    assert len(jobs) == 30 and len({ex.folder(j) for j in jobs}) == 30
    assert ex.run_all(jobs, time.time() + 60, 2)
    choice = ex.choose(jobs)
    assert choice == json.loads((tmp_path / "pilot/choice.json").read_text())
    assert choice["best_cnn"] == "efficientnet_b0" and len(choice["lr"]) == 9
    assert choice["lr"]["vit_b16/finetune/adamw"] == 1e-4
    main = ex.main_jobs(choice)
    assert len(main) == 18 + 12
    assert {j["seed"] for j in main} == {0, 1, 2}  # the pilot seed is not used again


def test_shared_setting_is_trained_once(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    started = []
    monkeypatch.setattr(ex, "launch", lambda j, g: started.append(j) or fake_launch(j, g))
    lr = {"/".join((j["model"], j["mode"], j["optimizer"])): j["lr"] for j in ex.pilot_jobs()}
    jobs = ex.main_jobs({"lr": lr, "best_cnn": "resnet50"})
    assert ex.run_all(jobs, time.time() + 60, 2) and len(started) == 27
    assert ex.run_all(jobs, time.time() + 60, 2) and len(started) == 27


def test_failures_and_deadline_leave_the_plan_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "RUNS", tmp_path)
    jobs = ex.pilot_jobs()
    monkeypatch.setattr(ex, "launch", lambda j, g: 1)
    assert not ex.run_all(jobs, time.time() + 60, 1)
    monkeypatch.setattr(ex, "launch", fake_launch)
    assert not ex.run_all(jobs, time.time() - 1, 1)
    assert not list(tmp_path.glob("*/*/metrics.json"))


def test_new_session_continues_from_the_mirror(tmp_path, monkeypatch):
    drive, started = tmp_path / "drive", []
    monkeypatch.setattr(ex, "RUNS", tmp_path / "one")
    monkeypatch.setattr(ex, "launch", fake_launch)
    jobs = ex.pilot_jobs()
    ex.run_all(jobs[:10], time.time() + 60, 1, drive)
    (drive / "pilot/broken").mkdir()  # a copy cut off by a disconnect has no metrics.json
    (drive / "pilot/broken/history.csv").write_text("")

    monkeypatch.setattr(ex, "RUNS", tmp_path / "two")
    monkeypatch.setattr(ex, "launch", lambda j, g: started.append(j) or fake_launch(j, g))
    assert ex.restore(drive) == 10
    assert ex.run_all(jobs, time.time() + 60, 1, drive)
    assert started == jobs[10:]
    assert len(list(drive.glob("pilot/*/metrics.json"))) == 30

import pytest
import torch

from btmri.config import load_config
from btmri.models import build_classifier
from btmri.smoke import run
from btmri.utils import set_seed


def test_config_matches_proposal():
    cfg, models = load_config("base"), load_config("models")
    assert len(cfg["classes"]) == 4
    assert len(cfg["seeds"]) == 5
    assert (cfg["data"]["image_size"], cfg["data"]["seg_image_size"]) == (224, 256)
    assert len(models) == 7
    assert {m["family"] for m in models.values()} == {
        "baseline", "cnn", "transformer", "hybrid", "mlp",
    }


@pytest.mark.parametrize("name", list(load_config("models")))
def test_classifier_output_shape(name):
    model = build_classifier(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 224, 224)).shape == (1, 4)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        build_classifier("nope")


def test_same_seed_same_numbers():
    set_seed(7)
    a = torch.randn(5)
    set_seed(7)
    assert torch.equal(a, torch.randn(5))


def test_smoke_run_learns_and_repeats():
    cpu = torch.device("cpu")
    first = run(device=cpu)
    assert first[-1] < first[0] / 2
    assert first == pytest.approx(run(device=cpu), rel=1e-4)

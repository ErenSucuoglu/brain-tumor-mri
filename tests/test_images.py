import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import tv_tensors

from btmri import images
from btmri.images import (
    build_transform, crop_to_square, head_box, load_split, prepare, remove_speckle,
)

HALF = [0.5] * 3


def head(height=120, width=100, top=20, left=30, h=60, w=40):
    a = np.zeros((height, width), np.uint8)
    a[top : top + h, left : left + w] = 180
    return a


def test_black_border_is_cut_and_noise_is_ignored():
    a = head()
    a[2, 3] = 255
    assert head_box(a) == (20, 80, 30, 70)
    assert head_box(np.full((50, 50), 90, np.uint8)) == (0, 50, 0, 50)
    assert head_box(np.zeros((50, 50), np.uint8)) == (0, 50, 0, 50)


def test_speckle_goes_and_structures_stay():
    clean = head(h=70, w=50)
    clean[40:44, 35:75] = 250  # a thin bright vessel
    noisy, rng = clean.copy(), np.random.default_rng(0)
    y, x = rng.integers(0, 120, 100), rng.integers(0, 100, 100)
    noisy[y, x] = np.where(noisy[y, x] < 100, 255, 0)
    wrong = lambda a: (np.abs(a.astype(int) - clean) > 40).sum()  # noqa: E731
    assert wrong(noisy) > 90
    # Only the perfectly square corners of the two shapes are rounded (3 pixels each).
    assert wrong(remove_speckle(clean)) == 8 * 3
    assert wrong(remove_speckle(noisy)) <= 8 * 3


def test_square_keeps_shape_of_the_head():
    square = crop_to_square(head(), (20, 80, 30, 70))
    assert square.shape == (60, 60) and (square > 0).sum() == 60 * 40
    assert (square[:, :10] == 0).all() and (square[:, 50:] == 0).all()


def test_mask_is_cut_like_the_image(tmp_path, monkeypatch):
    monkeypatch.setattr(images, "DATA", tmp_path)
    a = head()
    a[40:50, 40:55] = 255
    Image.fromarray(a).save(tmp_path / "i.png")
    Image.fromarray((a == 255).astype(np.uint8) * 255).save(tmp_path / "m.png")
    image, mask = prepare("i.png", 120, "m.png")
    assert image.shape == mask.shape == (120, 120)
    assert mask.sum() == 20 * 30
    # Despeckling rounds the 4 square corners: 4 x 3 pixels, doubled in both directions, is 48 of 600.
    assert (image[mask] > 210).sum() >= 600 - 48 and (image[~mask] < 230).mean() > 0.999


@pytest.mark.parametrize("augment", images.AUGMENTATIONS)
def test_image_and_mask_move_together(augment):
    torch.manual_seed(0)
    x = torch.zeros(3, 256, 256, dtype=torch.uint8)
    x[:, 60:120, 90:170] = 255
    transform = build_transform(augment, 224, [0.0] * 3, [1.0] * 3)
    for _ in range(5):
        a, m = transform(tv_tensors.Image(x), tv_tensors.Mask(x[0] > 0))
        assert a.shape == (3, 224, 224) and a.dtype == torch.float32 and m.dtype == torch.bool
        assert ((a[0] > 0.5) == m).float().mean() > 0.99


def test_no_augmentation_is_repeatable_and_normalized():
    x = tv_tensors.Image(torch.full((3, 256, 256), 255, dtype=torch.uint8))
    transform = build_transform("none", 224, HALF, HALF)
    assert torch.equal(transform(x), transform(x)) and torch.allclose(transform(x), torch.ones(1))


def test_test_set_is_locked():
    with pytest.raises(PermissionError):
        load_split("bdneuro_patient", "test")


def test_prepared_images_are_reused_until_something_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(images, "DATA", tmp_path)
    for name in "ab":
        Image.fromarray(head()).save(tmp_path / f"{name}.png")
    first = images.prepare_all(["a.png", "b.png"], 32)
    (tmp_path / "a.png").unlink()  # the second call must not need the file
    assert np.array_equal(images.prepare_all(["a.png", "b.png"], 32), first)
    assert images.prepare_all(["b.png"], 32).shape == (1, 32, 32)
    assert len(list((tmp_path / "processed/cache").iterdir())) == 2

import zipfile

import nibabel as nib
import numpy as np

from btmri.external_pituitary import choose_slices, read_volume, to_uint8, upright


def test_slices_stay_inside_the_tumor_and_apart():
    area = np.zeros(100)
    area[40:81] = 100
    area[35:40] = 10  # thin edge of the tumor, below half of the largest area
    assert choose_slices(area, 0.5) == [40, 50, 60, 70, 80]
    small = np.zeros(100)
    small[50:53] = [5, 9, 6]
    assert choose_slices(small, 0.5) == [51]


def test_upright_puts_front_up_and_patient_right_on_the_left():
    ras = np.zeros((4, 6))  # x grows to the patient's right, y grows to the front
    ras[3, 5] = 1
    assert np.argwhere(upright(ras)).tolist() == [[0, 0]]


def test_partial_read_equals_the_full_volume(tmp_path):
    volume = np.random.default_rng(0).normal(size=(5, 6, 7)).astype(np.float32)
    nib.save(nib.Nifti1Image(volume, np.eye(4)), tmp_path / "a.nii.gz")
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.write(tmp_path / "a.nii.gz", "a.nii.gz")
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        header, part = read_volume(z, "a.nii.gz", slices=3)
        _, full = read_volume(z, "a.nii.gz")
    assert header.get_data_shape() == (5, 6, 7)
    np.testing.assert_allclose(part, volume[:, :, :3])
    np.testing.assert_allclose(full, volume)


def test_to_uint8_uses_the_full_range():
    out = to_uint8(np.linspace(-50, 900, 10_000).reshape(100, 100))
    assert (out.min(), out.max()) == (0, 255)

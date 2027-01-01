import numpy as np
import pandas as pd
import pytest

from btmri.external_glioma import Unusable, order_candidates, upright


def test_rotated_mask_and_scan_meet_after_turning_upright():
    image = np.arange(12).reshape(3, 4)
    scan, corner = upright(image, [1, 0, 0, 0, 1, 0], [-10, -20, 5], [2, 1])
    # The same slice stored from the opposite corner, as in the published masks.
    turned, turned_corner = upright(
        image[::-1, ::-1], [-1, 0, 0, 0, -1, 0], [-10 + 3, -20 + 4, 5], [2, 1]
    )
    assert np.array_equal(scan, image) and np.array_equal(turned, image)
    assert np.allclose(corner, turned_corner)


def test_shifted_mask_does_not_meet_the_scan():
    image = np.zeros((3, 4))
    _, a = upright(image, [1, 0, 0, 0, 1, 0], [0, 0, 0], [1, 1])
    _, b = upright(image, [-1, 0, 0, 0, -1, 0], [3, 3, 0], [1, 1])
    assert not np.allclose(a, b, atol=0.1)


def test_other_planes_are_refused():
    with pytest.raises(Unusable):
        upright(np.zeros((3, 4)), [0, 1, 0, 0, 0, -1], [0, 0, 0], [1, 1])


def test_first_scan_of_each_patient_and_corrected_masks_first():
    def row(pid, study, modality, text, date):
        return {
            "collection_id": "upenn_gbm", "PatientID": pid, "StudyInstanceUID": study,
            "SeriesInstanceUID": f"{study}{modality}{text}", "SeriesDescription": text,
            "Modality": modality, "StudyDate": date, "crdc_series_uuid": text,
            "analysis_result_id": "bamf_aimi_annotations" if modality == "SEG" else None,
        }

    index = pd.DataFrame([
        row("A", "a1", "MR", "t1 axial stealth-post", "2001-01-01"),
        row("A", "a2", "MR", "t1 axial stealth-post", "2002-01-01"),
        row("A", "a1", "SEG", "AI segmentation", "2001-01-01"),
        row("A", "a2", "SEG", "AI segmentation", "2002-01-01"),
        row("B", "b1", "MR", "AX T1 POST", "2001-01-01"),
        row("B", "b1", "SEG", "AI segmentation", "2001-01-01"),
        row("B", "b1", "SEG", "radiologist 3 corrected segmentation", "2001-01-01"),
        row("C", "c1", "MR", "t1 axial", "2001-01-01"),
        row("C", "c1", "SEG", "AI segmentation", "2001-01-01"),
    ])
    pairs = order_candidates(index)
    assert pairs["PatientID"].tolist() == ["B", "A"]
    assert pairs["StudyInstanceUID"].tolist() == ["b1", "a1"]
    assert pairs["corrected"].tolist() == [True, False]

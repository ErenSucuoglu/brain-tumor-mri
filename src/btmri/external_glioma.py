"""Glioma part of the external test set: python -m btmri.external_glioma [--limit N]

Scans: UPENN-GBM, doi:10.7937/TCIA.709X-DN49, CC BY 4.0. Masks: BAMF AIMI annotations,
doi:10.5281/zenodo.8345959, CC BY 4.0 (drawn by AI, some corrected by radiologists).
Both are read from the public bucket of the NCI Imaging Data Commons. For each patient only the
mask, the first bytes of each slice file and the chosen slices are fetched, all in memory.
The tumor is the enhancing part plus the necrosis inside it, without the edema.

Writes data/processed/external/glioma/ and splits/external_glioma.csv
"""

import argparse
import io
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

from btmri.data import DATA, SPLITS
from btmri.external_pituitary import choose_slices, fetch, to_uint8

BUCKET = "https://idc-open-data.s3.amazonaws.com/"
OUT = DATA / "processed/external/glioma"
TARGET, SEED = 126, 0  # as many patients as the pituitary set
TUMOR_LABELS = {"Necrosis", "Enhancing Lesion"}


class Unusable(ValueError):
    """The patient has no usable mask and scan pair, so the next one is taken."""


def order_candidates(index: pd.DataFrame) -> pd.DataFrame:
    """One row per patient with a contrast T1 scan and masks; radiologist-corrected ones first."""
    upenn = index[index["collection_id"] == "upenn_gbm"]
    scans = upenn[
        (upenn["Modality"] == "MR")
        & upenn["SeriesDescription"].str.contains(r"\bt1\b.*post", case=False, na=False)
    ]
    # The earliest scan is the one before surgery.
    scans = scans.sort_values(["StudyDate", "SeriesInstanceUID"]).drop_duplicates("PatientID")
    masks = upenn[
        (upenn["Modality"] == "SEG") & (upenn["analysis_result_id"] == "bamf_aimi_annotations")
    ]
    pairs = scans.merge(masks, on=["PatientID", "StudyInstanceUID"], suffixes=("", "_mask"))
    pairs["corrected"] = pairs["SeriesDescription_mask"].str.contains("corrected")
    pairs = pairs.sort_values(
        ["corrected", "PatientID", "SeriesInstanceUID_mask"], ascending=[False, True, True]
    ).drop_duplicates("PatientID")
    shuffled = pairs.sort_values("PatientID").sample(frac=1, random_state=SEED)
    return shuffled.sort_values("corrected", ascending=False, kind="stable")


def list_keys(uuid: str) -> list[str]:
    listing = fetch(f"{BUCKET}?list-type=2&prefix={uuid}/").decode()
    if "<IsTruncated>false" not in listing:
        raise RuntimeError("file listing is incomplete")
    return re.findall("<Key>(.*?)</Key>", listing)


def sop_uid(key: str) -> tuple[str, str]:
    """Slice id from the first bytes of a DICOM file."""
    head = fetch(BUCKET + key, {"Range": "bytes=0-1023"})
    found = re.search(rb"\x02\x00\x03\x00UI..([0-9.]+)", head, re.DOTALL)
    if not found:
        raise RuntimeError(f"no slice id in {key}")
    return found[1].decode(), key


def tumor_slices(seg: pydicom.Dataset) -> list[dict]:
    """Tumor mask, position and source slice for every slice with tumor, from feet to head."""
    wanted = {s.SegmentNumber for s in seg.SegmentSequence if s.SegmentLabel in TUMOR_LABELS}
    pixels = seg.pixel_array.reshape(-1, seg.Rows, seg.Columns) > 0
    slices = {}
    for frame, info in zip(pixels, seg.PerFrameFunctionalGroupsSequence, strict=True):
        if info.SegmentIdentificationSequence[0].ReferencedSegmentNumber not in wanted:
            continue
        position = np.array(info.PlanePositionSequence[0].ImagePositionPatient, float)
        source = info.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID
        item = slices.setdefault(
            source, {"uid": source, "position": position, "mask": np.zeros_like(frame)}
        )
        item["mask"] |= frame
    return sorted((s for s in slices.values() if s["mask"].any()), key=lambda s: s["position"][2])


def upright(image: np.ndarray, orientation, position, spacing) -> tuple[np.ndarray, np.ndarray]:
    """Usual radiology view (front of the head up, patient's right on the left) and its corner.

    The masks are stored rotated by 180 degrees, so mask and scan are each turned on their own;
    they line up if the top left pixels then have the same position in the scanner.
    """
    orientation, corner = np.array(orientation, float), np.array(position, float)
    if min(abs(orientation[0]), abs(orientation[4])) < 0.9:
        raise Unusable("scan is not axial")
    if orientation[4] < 0:
        corner = corner + orientation[3:] * float(spacing[0]) * (image.shape[0] - 1)
        image = image[::-1]
    if orientation[0] < 0:
        corner = corner + orientation[:3] * float(spacing[1]) * (image.shape[1] - 1)
        image = image[:, ::-1]
    return image, corner


def process(row, pool: ThreadPoolExecutor) -> pd.DataFrame:
    pid = row.PatientID.rsplit("-", 1)[-1]
    done = OUT / f"rows/{pid}.csv"
    if done.exists():
        return pd.read_csv(done, dtype=str)
    seg = pydicom.dcmread(io.BytesIO(fetch(BUCKET + list_keys(row.crdc_series_uuid_mask)[0])))
    if seg.ReferencedSeriesSequence[0].SeriesInstanceUID != row.SeriesInstanceUID:
        raise Unusable("mask belongs to another scan")
    slices = tumor_slices(seg)
    if len(slices) < 2:
        raise Unusable("no tumor in the mask")
    spacing = np.diff([s["position"][2] for s in slices])
    chosen = choose_slices(np.array([s["mask"].sum() for s in slices]), float(spacing.min()))
    shared = seg.SharedFunctionalGroupsSequence[0]
    mask_orientation = shared.PlaneOrientationSequence[0].ImageOrientationPatient
    mask_spacing = shared.PixelMeasuresSequence[0].PixelSpacing
    keys = dict(pool.map(sop_uid, list_keys(row.crdc_series_uuid)))
    rows = []
    for k in chosen:
        item = slices[k]
        scan = pydicom.dcmread(io.BytesIO(fetch(BUCKET + keys[item["uid"]])))
        mask, mask_corner = upright(item["mask"], mask_orientation, item["position"], mask_spacing)
        image, corner = upright(
            scan.pixel_array.astype(np.float32),
            scan.ImageOrientationPatient, scan.ImagePositionPatient, scan.PixelSpacing,
        )
        if (
            image.shape != mask.shape
            or not np.allclose(scan.PixelSpacing, mask_spacing, atol=1e-3)
            or not np.allclose(corner, mask_corner, atol=0.1)
        ):
            raise Unusable("mask and scan do not line up")
        name = f"gli_{pid}_{k}.png"
        Image.fromarray(to_uint8(image)).save(OUT / "images" / name)
        Image.fromarray(mask.astype(np.uint8) * 255).save(OUT / "masks" / name)
        rows.append({
            "path": f"processed/external/glioma/images/{name}",
            "mask_path": f"processed/external/glioma/masks/{name}",
            "label": "glioma", "patient_id": f"gli_{pid}", "split": "external",
            "mask_source": "radiologist" if row.corrected else "ai",
        })
    df = pd.DataFrame(rows)
    df.to_csv(done, index=False)
    return df


def main() -> None:
    from idc_index import IDCClient

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=TARGET, help="number of patients")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for sub in ("images", "masks", "rows"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    waiting = list(order_candidates(IDCClient().index).itertuples())
    print(f"{len(waiting)} candidates, {sum(r.corrected for r in waiting)} with corrected masks")

    frames, skipped, failed = [], {}, {}
    with ThreadPoolExecutor(args.workers) as patients, ThreadPoolExecutor(24) as files:
        while waiting and len(frames) < args.limit and not failed:
            batch = waiting[: args.limit - len(frames)]
            waiting = waiting[len(batch) :]
            jobs = {r.PatientID: patients.submit(process, r, files) for r in batch}
            for pid, job in jobs.items():
                try:
                    frames.append(job.result())
                    print(f"[{len(frames)}/{args.limit}] {pid}: {len(frames[-1])}", flush=True)
                except Unusable as error:
                    skipped[pid] = str(error)
                    print(f"{pid} skipped: {error}", flush=True)
                except Exception as error:  # keep going; every failure is listed at the end
                    failed[pid] = repr(error)
                    print(f"{pid} FAILED: {error!r}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    print(f"{df['patient_id'].nunique()} patients, {len(df)} slices")
    print(df.drop_duplicates("patient_id")["mask_source"].value_counts().to_dict())
    print(f"skipped: {skipped}\nfailed: {failed}")
    if args.limit == TARGET and len(frames) == TARGET and not failed:
        df.to_csv(SPLITS / "external_glioma.csv", index=False)


if __name__ == "__main__":
    main()

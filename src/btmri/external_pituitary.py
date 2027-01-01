"""Pituitary part of the external test set: python -m btmri.external_pituitary [--limit N]

Source: Pandit et al. 2025, doi:10.6084/m9.figshare.27894084, CC BY 4.0, 136 patients, London.
The published zip is 47 GB. Only the tumor masks and the needed part of each contrast T1 scan are
read over the network, and only the chosen slices are kept. Finished patients are skipped, so an
interrupted run can simply be started again.

Writes data/processed/external/pituitary/ and splits/external_pituitary.csv
"""

import argparse
import gzip
import io
import json
import re
import ssl
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image

from btmri.data import DATA, SPLITS

ARTICLE = "https://api.figshare.com/v2/articles/27894084"
OUT = DATA / "processed/external/pituitary"
MAX_SLICES, MIN_GAP_MM, MIN_AREA = 5, 3.0, 0.5
TLS = ssl.create_default_context(cafile=certifi.where())


class Misaligned(ValueError):
    """The published mask and scan have different grids, so the patient is left out."""


def fetch(url: str, headers: dict | None = None, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(request, timeout=60, context=TLS) as r:
                if headers and r.status != 206:
                    raise RuntimeError("The server ignored the byte range")
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)


class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP byte ranges, so a remote zip can be opened in place."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        data = fetch(self.url, {"Range": f"bytes={self.pos}-{end}"})
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def choose_slices(area: np.ndarray, spacing_mm: float) -> list[int]:
    """Up to MAX_SLICES evenly spaced slices, all with at least half of the largest tumor area."""
    good = np.flatnonzero(area >= MIN_AREA * area.max())
    length_mm = (good[-1] - good[0]) * spacing_mm
    count = min(MAX_SLICES, 1 + int(length_mm // MIN_GAP_MM))
    if count == 1:
        return [int(area.argmax())]
    targets = np.linspace(good[0], good[-1], count)
    return sorted({int(good[np.abs(good - t).argmin()]) for t in targets})


def upright(axial: np.ndarray) -> np.ndarray:
    """R-A-S slice -> usual radiology view: front of the head up, patient's right on the left."""
    return axial.T[::-1, ::-1]


def to_uint8(image: np.ndarray) -> np.ndarray:
    lo, hi = image.min(), np.percentile(image, 99.9)
    return np.round(255 * np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)).astype(np.uint8)


def read_volume(archive: zipfile.ZipFile, name: str, slices: int | None = None):
    """Header and voxels; with `slices`, stop reading once that many axial slices are in."""
    with archive.open(name) as raw, gzip.GzipFile(fileobj=raw) as f:
        head = f.read(352)
        header = nib.Nifti1Header.from_fileobj(io.BytesIO(head), check=False)
        shape = header.get_data_shape()
        depth = shape[2] if slices is None else min(slices, shape[2])
        offset = int(header["vox_offset"])
        f.read(offset - 352)
        dtype = header.get_data_dtype()
        want = shape[0] * shape[1] * depth * dtype.itemsize
        data = f.read(want)
        if len(data) != want:
            raise EOFError(name)
    slope, inter = header.get_slope_inter()
    voxels = np.frombuffer(data, dtype).reshape((*shape[:2], depth), order="F").astype(np.float32)
    return header, voxels * (slope or 1) + (inter or 0)


def process(pid: str, masks: str, scan: str, url: str, size: int) -> pd.DataFrame:
    done = OUT / f"rows/{pid}.csv"
    if done.exists():
        return pd.read_csv(done, dtype=str)
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(url, size), 8 << 20)) as archive:
        header, mask = read_volume(archive, masks)
        mask = mask > 0
        if not mask.any():
            raise ValueError("empty mask")
        if nib.aff2axcodes(header.get_best_affine()) != ("R", "A", "S"):
            raise ValueError("scan is not stored in R-A-S order")
        chosen = choose_slices(mask.sum((0, 1)), float(header.get_zooms()[2]))
        t1_header, _ = read_volume(archive, scan, slices=0)
        if t1_header.get_data_shape() != mask.shape or not np.allclose(
            t1_header.get_best_affine(), header.get_best_affine(), atol=1e-2
        ):
            raise Misaligned("mask and scan do not line up")
        _, t1 = read_volume(archive, scan, slices=chosen[-1] + 1)
    rows = []
    for z in chosen:
        name = f"pit_{pid}_{z}.png"
        Image.fromarray(to_uint8(upright(t1[:, :, z]))).save(OUT / "images" / name)
        Image.fromarray(upright(mask[:, :, z]).astype(np.uint8) * 255).save(OUT / "masks" / name)
        rows.append({
            "path": f"processed/external/pituitary/images/{name}",
            "mask_path": f"processed/external/pituitary/masks/{name}",
            "label": "pituitary", "patient_id": f"pit_{pid}", "split": "external",
        })
    df = pd.DataFrame(rows)
    df.to_csv(done, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only the first N patients")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for sub in ("images", "masks", "rows"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    files = json.loads(fetch(ARTICLE))["files"]
    info = next(f for f in files if f["name"].endswith(".zip"))
    url, size = info["download_url"], info["size"]
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(url, size), 1 << 20)) as archive:
        names = [n for n in archive.namelist() if not n.startswith("__MACOSX")]
    scans = {m[1]: n for n in names if (m := re.fullmatch(r"(\d+)_T1\.nii\.gz", n))}
    masks = {m[1]: n for n in names if (m := re.fullmatch(r"(\d+)_tumor(?:_f)?\.nii\.gz", n))}
    patients = sorted(scans.keys() & masks.keys(), key=int)[: args.limit]

    frames, failed, excluded = [], {}, []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {p: pool.submit(process, p, masks[p], scans[p], url, size) for p in patients}
        for k, (pid, job) in enumerate(jobs.items(), 1):
            try:
                frames.append(job.result())
                print(f"[{k}/{len(jobs)}] patient {pid}: {len(frames[-1])} slices", flush=True)
            except Misaligned as error:
                excluded.append(pid)
                print(f"[{k}/{len(jobs)}] patient {pid} excluded: {error}", flush=True)
            except Exception as error:  # keep going; every failure is listed at the end
                failed[pid] = str(error)
                print(f"[{k}/{len(jobs)}] patient {pid} FAILED: {error}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    print(f"{df['patient_id'].nunique()} patients, {len(df)} slices")
    print(f"excluded because mask and scan do not line up: {excluded}")
    print(f"failed: {failed}")
    if args.limit is None and not failed:
        df.to_csv(SPLITS / "external_pituitary.csv", index=False)


if __name__ == "__main__":
    main()

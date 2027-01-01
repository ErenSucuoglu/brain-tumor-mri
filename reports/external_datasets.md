# Search for an independent external test set (29 Dec 2026)

Nickparvar cannot be the external test: only 19 of its tumor images are unrelated to our training data.
The two small sets in part A were downloaded and screened with `python -m btmri.screen`. Neither is
suitable. From part B, UPENN-GBM (126 patients, 604 slices) and the pituitary set (126 patients, 529 slices) are
extracted and screened: 0 copies or suspected copies of BDNeuro, figshare or Nickparvar images. The other sets in part B have not been downloaded.

## A. Small sets: screened and rejected
| Dataset | Images | Copies of our data | Verdict |
|---|---|---|---|
| [Multi-Class, Mendeley 82mtzd8x72 v3](https://data.mendeley.com/datasets/82mtzd8x72) | 1,137 (page says 1,200) | 793 (70%); 270 of 274 pituitary | Rejected: mostly the same public images |
| [DMCH, Mendeley h5gjxxfmrs v1](https://data.mendeley.com/datasets/h5gjxxfmrs/1) | 1,421 | 0 | Rejected: see below |

DMCH is independent of our data, but it does not fit:
- **No tumor types.** The folders are only Tumor (159) and No Tumor (1,262), although the page lists four classes.
- **Different images.** In the samples viewed, sequences are mixed and scanner text covers many scans.
- **Privacy.** Some scans show patient names. Do not upload, publish or show these images.

## B. Research datasets with known patients (stronger, more work)
| Class | Dataset | Facts found | Access |
|---|---|---|---|
| Pituitary | [Pandit et al. 2025](https://doi.org/10.6084/m9.figshare.27894084) | 136 patients, London, T1-CE with tumor masks, NIfTI, one 47 GB zip | Open, CC BY |
| Meningioma | [BraTS-MEN-RT](https://doi.org/10.1038/s41597-026-06649-x) | 570 T1-CE scans, 500 with tumor masks | Not confirmed |
| Meningioma | [BraTS-MEN](https://doi.org/10.1038/s41597-024-03350-9) | 1,141 public cases, six academic medical centers, includes T1-CE | Not confirmed |
| Glioma | [UPENN-GBM](https://www.cancerimagingarchive.net/collection/upenn-gbm/) | 630 patients; 494 have a T1-CE scan with a tumor mask | CC BY 4.0, no account |
| Glioma | [UCSF-PDGM](https://doi.org/10.7937/tcia.bdgf-8v37) | About 500 patients, includes T1-CE | On TCIA, license to confirm |
| No tumor | none found | No public set of normal brains with contrast T1 turned up | |

Limits of option B: it covers the three tumor classes only, and each class comes from a different source,
so source and class are mixed. Slices must be taken from 3D volumes, and some sets may be skull-stripped.

## Rejected
- [BRISC 2025](https://www.kaggle.com/datasets/briscdataset/brisc2025): collected from existing public datasets.
- [Mendeley b4jzyz8wss](https://data.mendeley.com/datasets/b4jzyz8wss/1): same 7,023 image and class counts as Nickparvar.
- [Unique Brain Tumor MRI 4-Class](https://www.kaggle.com/datasets/arifkhan118/unique-brain-tumor-mri-4class): merged from public datasets.
- Meningioma-SEG-CLASS (TCIA): restricted access, needs a signed agreement.

## C. How the external slices are made

- Up to 5 axial slices per patient, at least 3 mm apart, each with at least half of the patient's largest
  tumor area. Only these slices are stored; full scans are never saved to disk.
- **Pituitary** (`btmri.external_pituitary`): 10 of the 136 patients (2, 8, 9, 14, 16, 21, 73, 80, 87, 125) are
  excluded because the published mask and scan have different grids.
- **Glioma** (`btmri.external_glioma`): scans and masks come from the NCI Imaging Data Commons. 126 patients are
  taken from the 494 candidates: first the 48 with radiologist-corrected masks, then a random draw (seed 0).
  Other masks are drawn by AI only; `mask_source` in the split file records which. The tumor is the enhancing
  part plus necrosis, without edema ([masks](https://doi.org/10.5281/zenodo.8345959), CC BY 4.0).

Limits to state in the final report:

- Each class comes from a different source, so class and source cannot be separated in this test.
- UPENN-GBM scans have the face blanked out for privacy, which is visible in the lower slices.
- A few UPENN-GBM slices seem to show a gap in the skull, possibly from earlier surgery (our impression only).
- Some AI-drawn glioma masks are rough, so E7 should also be reported for radiologist-corrected masks alone.
- All slices are axial, while the training images also include coronal and sagittal views.
- No external "no tumor" set was found, so the test has three classes.

# Robust Brain Tumor MRI Analysis

Cross-dataset classification and tumor segmentation with CNN, Transformer, hybrid, MLP and
multi-task models. EEE 443/543 Neural Networks project, Fall 2026-27.

## Research questions
1. How do four model families compare under an identical training protocol?
2. Which family keeps its accuracy best on a de-duplicated external dataset?
3. Do Grad-CAM and attention maps fall on the true tumor region?
4. Does a shared segment-and-classify encoder generalize better than a classifier of the same size?

## Datasets
Data is **not** stored in this repo.

| Dataset | Role |
|---|---|
| [BDNeuro-MRI v9](https://doi.org/10.17632/zwr4ntf94j.9) | Train / val / test |
| Figshare (Cheng et al., 2015) | Segmentation, multi-task |
| [Nickparvar](https://doi.org/10.21227/1jny-g144) | Overlap study only: too few images left for an external test |
| [Other public scans](reports/external_datasets.md) | External test |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m btmri.smoke
```

## Data
1. **BDNeuro v9:** download `Brain_Tumor_MRI_Dataset_Final.zip` from
   [Mendeley Data](https://data.mendeley.com/datasets/zwr4ntf94j/9) in a browser (scripts are blocked)
   and save it as `data/archives/bdneuro_v9.zip`.
2. **Figshare:** unzip the four archives from
   [figshare 1512427](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) into `data/raw/figshare/mat/`.
3. **Nickparvar, version 1 (7,023 images):** Kaggle now serves version 2 (7,200 images) by default, so ask
   for `datasetVersionNumber=1`, and unzip into `data/raw/nickparvar/`.

Then build the manifests in `splits/`. Counts are checked against the proposal:
```bash
python -m btmri.data figshare nickparvar bdneuro
```

Find shared images, then open `data/review/review.html` to check flagged pairs by eye:
```bash
python -m btmri.signatures   # hashes and CNN features, a few minutes
python -m btmri.dedup        # reports/overlap.md and the patient-aware BDNeuro split
python -m btmri.review
python -m btmri.combined     # BDNeuro and figshare together for E6, without links between the splits
```
To build the external test slices (only the needed parts are streamed):
`python -m btmri.external_pituitary` and `python -m btmri.external_glioma`.

To check a new external dataset for copies: `python -m btmri.screen data/raw/<folder>`.

BDNeuro and Nickparvar turned out to share most of their images, see [the report](reports/overlap.md).

## Training and evaluation
```bash
python -m btmri.train --experiment e3 --model resnet50 --seed 0   # repeat the command to continue a stopped run
python -m btmri.summary runs/e3                                   # mean, std, 95% intervals, significance tests
python -m btmri.efficiency                                        # parameters, GFLOPs, latency
python -m btmri.evaluate runs/e3 external_glioma external_pituitary   # external test, step 9
```
Settings are in `configs/base.yaml`. Images are despeckled, cropped to the head, padded to a square and
resized, see [the notes](reports/preprocessing.md).

E1 and E2 run with one command, `python -m btmri.experiments`, which can be repeated after an interruption.
On Colab, use `notebooks/e1_e2_colab.ipynb` with the file from `python -m btmri.cloud colab`; for Kaggle,
`python -m btmri.cloud kaggle --user <name>` prepares a private dataset and notebook in `build/`.

E5 (U-Net vs. SegFormer on figshare) runs with `python -m btmri.e5`, or on Colab and Kaggle in the same way
with `--job e5` and `notebooks/e5_colab.ipynb`. Choices are explained in [the notes](reports/segmentation.md).
`python -m btmri.e5 --final` reads the test patients and is run once, at the end.

E6 (multi-task vs. single-task) works the same way with `python -m btmri.e6`, `--job e6` and
`notebooks/e6_colab.ipynb`, see [the notes](reports/multitask.md). It does not start until the tuned learning
rates are written to `configs/base.yaml`.

## Rules we follow
- The BDNeuro test set is used once, for the final evaluation. All choices use validation data, and
  the code refuses to read the test set without `--final`.
- Figshare is split by patient ID.
- Overlaps between datasets are removed before external testing, and the overlap rates are reported.

## Next task: run E1 and E2
Nothing to program, only a Google account with a free GPU.

1. Get `btmri.zip` from Eren. It contains images, so it is not in this repository. Put it, still zipped, into a folder
   named `btmri` in your Google Drive.
2. Open [the notebook in Colab](https://colab.research.google.com/github/ErenSucuoglu/brain-tumor-mri/blob/main/notebooks/e1_e2_colab.ipynb).
3. Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**, and allow access to Google Drive.
4. Tell the other one as soon as training starts, so that it does not run twice.
5. Keep the tab open; our estimate is 7 to 11 hours. After a disconnect choose **Run all** again, finished runs are skipped.
6. When the last cell prints "ALL DONE", upload `results.zip` from the Drive folder to [`results/e1_e2`](results/e1_e2).

## Plan and progress
We follow the approved proposal step by step and check the results together after each step.

| Step | What we do | Status |
|---|---|---|
| 1. Setup | Project, settings, install check | Done |
| 2. Data | Download the datasets, split by patient | Done |
| 3. De-duplication | Find scans shared between the datasets, [overlap report](reports/overlap.md) | Done, the team still has to check 120 flagged pairs by eye |
| 4. Pipeline | Preprocessing, training, metrics, statistics | Done |
| 5. E1 and E2 | Transfer learning (ResNet-50, ViT-B/16); augmentation, AdamW vs. SGD | Code ready, **needs a GPU** |
| 6. E3 | Compare 7 classifiers, 5 seeds each | Next, after E1 and E2 |
| 7. E5 | Draw the tumor: U-Net vs. SegFormer, 3 seeds each, [notes](reports/segmentation.md) | Code ready, needs a GPU |
| 8. E6 | One model that classifies and draws the tumor vs. one that only classifies, [notes](reports/multitask.md) | Code ready, waits for steps 5 and 6 |
| 9. E4 and E7 | Test on [scans from other sources](reports/external_datasets.md); do the heatmaps fall on the tumor? | Scans ready except meningioma, code not written |
| 10. Final | Test sets, once, then the report | Not started |

The long runs need a free GPU from Google Colab or Kaggle. They save every finished run and continue after an
interruption. Nobody should start an experiment that someone else is already running.

**What changed from the proposal**
- BDNeuro and Nickparvar share most of their images. After cleaning, Nickparvar has only 19 tumor images left, so
  the external test uses other public scans.
- The official BDNeuro split puts scans of the same patients into training and test, so we use our own split.

Research code for a course project; not for clinical use.

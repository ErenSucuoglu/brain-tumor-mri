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
| [Nickparvar](https://doi.org/10.21227/1jny-g144) | External test only |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m btmri.smoke
```

## Rules we follow
- The BDNeuro test set is used once, for the final evaluation. All choices use validation data.
- Figshare is split by patient ID.
- Overlaps between datasets are removed before external testing, and the overlap rates are reported.

## Progress
- [x] 1. Setup
- [ ] 2. Data download and splits
- [ ] 3. De-duplication and overlap report
- [ ] 4. Training and evaluation pipeline
- [ ] 5. E1 transfer learning, E2 ablations
- [ ] 6. E3 classification benchmark
- [ ] 7. E5 segmentation
- [ ] 8. E6 multi-task vs. single-task
- [ ] 9. E4 cross-dataset test, E7 heatmap quality
- [ ] 10. Final evaluation and report

Research code for a course project; not for clinical use.

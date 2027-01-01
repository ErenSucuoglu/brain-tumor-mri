# Multi-task notes (E6)

**Question.** Does a classifier generalize better if its encoder also learns to draw the tumor?

**Data.** The BDNeuro and figshare training images together: 4,144 + 2,053 for training, 509 + 400 for validation,
732 + 461 for the final test (`splits/combined.csv`). Each dataset was already split by patient, but 132 figshare
training slices were linked to BDNeuro validation or test images, and 18 figshare validation slices to test images.
Most of these links are look-alikes, not proven copies. All 150 are left out; the test sets are complete.
Many BDNeuro training images are copies of figshare training slices, so some scans are seen twice, once with a mask.

**Models.** ResNet-50 and Swin-T.

| | Single-task | Multi-task |
|---|---|---|
| ResNet-50 | 23.5 M | 23.5 M + 9.0 M decoder |
| Swin-T | 27.5 M | 27.5 M + 4.1 M decoder |

The single-task model is the E3 classifier. The multi-task model is the same classifier plus the U-Net decoder of E5,
which is not needed to classify, so the classifiers that are compared have the same size.

**Loss.** L = L_CE + lambda * m * (L_Dice + L_BCE), with m = 1 only for images with a mask. Both tasks get the same
images, order, augmentation, start weights and learning rate. A test checks that with lambda = 0 the multi-task model
trains exactly like the single-task model.

**Choices.**
- Lambda is 0.5, 1 or 2, chosen per encoder with a separate seed and 12 epochs. The mean of validation macro-F1
  (BDNeuro) and validation Dice (figshare) decides. Then five seeds per model and task: 6 + 20 runs.
- Early stopping uses macro-F1 on BDNeuro validation images, as in E3. The Dice value is therefore not at its own best
  epoch.
- Each encoder needs its own learning rate. In a short trial on 8% of the images (4 epochs, batch 8, one seed), the
  single-task ResNet-50 reached a macro-F1 of 0.45, 0.76, 0.80 and 0.73 with 1e-4, 3e-4, 1e-3 and 3e-3. Swin-T
  (multi-task) reached 0.86 with 1e-4. E6 does not start until both rates are in `configs/base.yaml`.
- The input is 224 pixels, as in E3, so that the classifiers can be compared. Masks are enlarged to 256 pixels and
  scored on the same true masks as in E5. E5 sees 256-pixel images and 132 more training slices, so its Dice is a
  reference, not a strictly fair opponent.
- E3 is trained on BDNeuro alone. The fair comparison for the effect of the masks is multi-task vs. single-task.

**Limit.** figshare has no "no tumor" images, so masks exist only for tumor classes and one source.

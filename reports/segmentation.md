# Segmentation notes (E5)

**Data.** Figshare, split by patient: 165 training patients (2,185 slices), 34 validation (418) and 34 test (461).
Every slice contains a tumor, so these results say nothing about false alarms on healthy scans.
Images are despeckled, cropped to the head and resized to 256 pixels; the mask is cut in the same way. In a random
sample of 500 training and validation slices the crop never removed a part of the tumor.

**Models.** U-Net with a ResNet-50 encoder (32.5 M parameters) and SegFormer with an MiT-B2 encoder (24.7 M).
Both encoders start from ImageNet-1k weights. The U-Net encoder uses the same weights as ResNet-50 in E3.

**Training.** Dice loss plus binary cross-entropy, the same loss as in E6. AdamW, cosine schedule with warm-up,
batch 16, at most 50 epochs, early stopping on validation Dice. A pilot with a separate seed picks one of four
learning rates per model (3e-5, 1e-4, 3e-4, 1e-3). Then three seeds per model.

**Metrics.** One value per slice, then the mean. A pixel is tumor if its probability is above 0.5; there is no
other post-processing.
- HD95 is the larger of the two directed 95th percentiles of the edge distances, in mm at the 256-pixel size.
  It uses 0.49 mm per pixel at 512 pixels. The few slices that are 256 pixels wide are assumed to show the same
  field of view.
- If a model finds nothing, HD95 is set to the image diagonal, and the number of such slices is reported.
- 95% intervals redraw whole patients. The two models are also compared with a paired interval over patients,
  because three seeds are few for a t-test, and Wilcoxon cannot go below p = 0.25 with three seeds.

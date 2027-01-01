# Preprocessing notes

Every image goes through the same steps: gray, speckle filter, crop to the head, pad to a square, resize,
ImageNet normalization. The speckle filter is an addition to the proposal.

**Why.** Some BDNeuro images contain isolated bright dots, probably added on purpose before publication.
The share differs by class, so a model could use the dots as a hint (training and validation images, more
than 8 isolated dots per 1,000 dark background pixels):

| Class | Images | Speckled | After the filter |
|---|---|---|---|
| Glioma | 1,675 | 54 (3.2%) | 0 |
| Meningioma | 1,147 | 27 (2.4%) | 0 |
| No tumor | 655 | 53 (8.1%) | 2 |
| Pituitary | 1,176 | 31 (2.6%) | 0 |

**How.** Groups of at most 6 connected pixels that differ from their 5x5 median by more than 40 gray levels
are replaced by that median. In a sample of 200 clean images this changes less than 0.4% of the pixels.

**What remains.** "No tumor" also contains more strongly sharpened images, CT and T2-like scans, arrows and
text. A filter cannot fix this. The shortcut checks in E4 are needed, and it belongs in the limitations.

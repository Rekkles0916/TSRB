# TSRB

Experimental Setup. We evaluate on SUIM and TrashCan . SUIM uses a fixed 746/83/276 train/dev/controlled evaluation split from the official train val pool (TEST unused). TrashCan uses the Instance version, with a 5,450/615 train/dev split of the official train set and the 1,147-image official validation set; annotations are converted to 23 semantic classes with cross-class overlaps ignored. All methods use DeepLabV3-MobileNetV3-Large at 512 × 512 for 100 epochs with AdamW (lr 10−3 , weight decay 10−4 , effective batch 8). For each dataset, enhanced inputs are precomputed by a frozen UIEB-trained UIEC2 -Net RGB front-end with cross-feature compensation and bounded detail residual. KD methods share this cache, a frozen seed-0 same-architecture teacher trained on the same enhanced domain (38.60/28.52 mIoU on SUIM/TrashCan), and seed-specific random Student initializations. SUIM selects by dev mIoU, whereas TrashCan uses epoch 100. KD baselines use fixed settings without evaluation retuning (PixelKD/CWD: T = 4, weights 1 and 3; CIRKD/DIST follow their official implementations).



## Additional Controlled Experiments

Segmentation metrics are reported as percentages. Differences (Δ) are in percentage points. All ± values denote sample standard deviations across seeds or, for paired gains, across within-seed differences.

### TrashCan — TSRB vs. no-transfer baseline (D0)

D0 and TSRB used the same reconstructed enhanced inputs, student architecture, initialization within each seed, and training schedule. Both methods were evaluated at epoch 100 on the official 1,147-image validation set. D0 trains the student on the same fixed enhanced inputs without relational transfer.

| Seed | D0 mIoU | TSRB mIoU | ΔmIoU | mDice (D0 → TSRB) | mAcc (D0 → TSRB) | PixelAcc (D0 → TSRB) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 35.08 | 37.85 | +2.77 | 46.48 → 48.97 | 39.86 → 43.12 | 93.91 → 94.59 |
| 1 | 39.42 | 40.41 | +0.99 | 50.56 → 51.49 | 44.96 → 47.83 | 94.78 → 94.98 |
| 2 | 38.56 | 41.07 | +2.51 | 50.02 → 52.53 | 45.59 → 49.43 | 94.15 → 94.59 |
| **Mean ± SD** | **37.69 ± 2.30** | **39.78 ± 1.70** | **+2.09 ± 0.96** | | | |

TSRB improved all four metrics in each of the three pairs. The seed-level ΔmIoU values shown here are calculated from the displayed scores. The 39.78% mean is from this supplemental matched experiment on reconstructed inputs. The 39.42% mean in Table 1 is from the original main experiment.

### SUIM — Teacher-derived margins vs. fixed margin

Both variants used the same teacher-correct pixel mask, uniform relational budget, class-macro averaging, and loss weight. The fixed-margin variant used a constant target of 0.20. The teacher-derived variant used the corresponding target-to-alternative margin from the teacher. Checkpoints were selected by inner-development mIoU and evaluated on the held-out SUIM split.

Across eight paired runs, teacher-derived margins improved mIoU by **+1.01 ± 0.84 percentage points**, with gains in **8/8 pairs**.

### SUIM — Full TSRB vs. pixelwise DKD

Both methods were trained under the same SUIM protocol with paired student initializations. Pixelwise DKD used T = 4, α = 1, β = 8, an overall distillation weight of 1, and a 20-epoch warmup.

| Seed | DKD mIoU | Full TSRB mIoU | ΔmIoU |
|---:|---:|---:|---:|
| 0 | 35.04 | 37.41 | +2.37 |
| 1 | 32.84 | 40.25 | +7.41 |
| 2 | 35.65 | 39.21 | +3.56 |
| 3 | 34.59 | 40.69 | +6.10 |
| 4 | 35.31 | 38.07 | +2.76 |
| **Mean ± SD** | **34.68 ± 1.10** | **39.12 ± 1.39** | **+4.44 ± 2.20** |

Full TSRB improved mIoU in **5/5 pairs**. Mean training time was **1.17 h** for TSRB and **1.05 h** for DKD. Offline TRP construction on SUIM took **34 s**.

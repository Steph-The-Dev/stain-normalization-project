# Experiments: domain shift on Camelyon17-WILDS

These notebooks measure what an unseen hospital costs a model and how much of that stain normalization (Macenko) and color augmentation (HED) recover. They are the basis of the talk *"Domain Shift & Datenqualität: Wie Bildstandardisierung KI-Modelle in der Praxis robuster macht"* (Domain shift and data quality: how image standardization makes AI models more robust in practice), tfz Medical Cluster, 24 November 2026.

It is a small-scale replication: one public dataset, one small standard network (ResNet-18), three runs. The results show trends, not generally valid effect sizes.

## Contents

| Notebook | Question | Needs |
| --- | --- | --- |
| `01_leave_one_center_out.ipynb` | How much accuracy does an unseen hospital cost? What do Macenko, HED augmentation and both together bring? | Download (about 10 GB), GPU recommended |
| `02_robustness_curve.ipynb` | At what artificial color shift does the model flip? Does it react more strongly to hematoxylin or eosin? | Models from notebook 1 |
| `03_measure_shift.ipynb` | How different are the hospitals in color, stain vectors and feature space, and does normalization reduce this? No diagnostic labels needed. | Stain parameters from notebook 1 |

- Training on hospitals 0, 3 and 4, testing on hospitals 1 and 2 (unseen) and on unseen slides of the training hospitals (seen).
- Macenko parameters are estimated per slide from 32 patches and need no labels.
- `stainlib.py`: Macenko (fit per slide, apply per patch, plausibility check), HED augmentation, controlled shifts, Lab statistics, MMD, hospital identifiability. NumPy, scikit-image and scikit-learn only.
- `trainlib.py`: dataset, split by hospital and slide, training, evaluation, feature extraction (PyTorch).
- `extras/`: diagnostic scripts for the corrupted stain vectors (see below).

## Setup and order

```bash
cd experiments
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

1. Run notebook 1. It downloads the dataset to `data/`, saves the split and stain parameters to `results/` and the models to `models/` (neither is in the repository).
2. Run notebooks 2 and 3 in any order.

Runs are selected in notebook 1 via `RUN_NAME`: `"standard"` (pretrained), `"scratch"` (from scratch), `"dark60"` and `"scratch60"` (the same with the dark-pixel filter, Macenko variants only) and `"tellez"` (from scratch, 10 epochs, HED σ = 0.2). Each run gets its own file name suffix; nothing is overwritten. Notebooks 2 and 3 use the corrected run with `MACENKO_DARK = 60` and the original one with `None`.

## Results

Accuracy in percent, mean over three runs. Macenko with the dark-pixel filter (threshold 60).

| Training | Variant | seen hospitals | hospital 1 | hospital 2 | unseen hospitals |
| --- | --- | --- | --- | --- | --- |
| from scratch, 5 epochs | no protection | 95.0 | 80.8 | 67.4 | 74.1 |
| | HED augmentation | 92.2 | 84.4 | 80.4 | 82.4 |
| | Macenko | 95.1 | 81.6 | 91.7 | 86.6 |
| | Macenko + HED | 94.3 | 83.6 | 91.7 | 87.6 |
| ImageNet-pretrained, 3 epochs | no protection | 85.7 | 88.3 | 89.0 | 88.7 |
| | HED augmentation | 93.2 | 90.4 | 91.1 | 90.8 |
| | Macenko | 91.9 | 87.4 | 95.3 | 91.4 |
| | Macenko + HED | 93.7 | 88.3 | 95.2 | 91.8 |

- Without pretraining, an unseen hospital costs 21 points. Macenko recovers 12.5 of them, almost all in hospital 2, the color outlier.
- With pretraining the gap disappears. Macenko adds 2.7 points on average: hospital 2 gains 6, hospital 1 loses just under one. In hospital 1, augmentation is better under both conditions.
- Stress test (notebook 2, pretrained, one run): with an artificial color shift of σ = 0.5, 17.1 % of decisions flip with no protection, 7.6 % with HED augmentation and 1.9 % with Macenko. From σ ≈ 0.3 on, Macenko is ahead of augmentation.
- Shift without labels (notebook 3): the mean color difference between two hospitals drops from ΔE 16.5 to 5.9; in hue alone from 12.7 to 2.9, the rest is lightness. The hospital remains 79 % identifiable from image features (raw 85 %, chance 20 %).

The full numbers are in `results/` (`nb1_all_conditions.csv` contains all runs, including the original ones without the filter).

## Corrupted stain vectors and the dark-pixel filter

In the original run, the Macenko vectors were corrupted in 16 of 50 slides: the hematoxylin vector lay almost on the gray axis (angle below 5°) or the H intensity was exactly 9.49, the value of a black pixel. The cause is very dark, barely colored pixels (`extras/check_black_level.py`, `results/check_dark_pixels.csv`):

| Hospital | Share of pixels with brightest channel < 60 | mean RGB | colorfulness |
| --- | --- | --- | --- |
| 0 | 0.5 % | 6 / 3 / 7 | 4.7 |
| 1 | 1.1 % | 37 / 23 / 35 | 15.2 |
| 2 | 0.08 % | 19 / 8 / 50 | 42.0 |
| 3 | 0.30 % | 45 / 16 / 52 | 36.2 |
| 4 | 0 % | – | – |

Dense nuclei (hospitals 2, 3) stay strongly blue-violet even when dark and cause no problems. Almost gray pixels lie close to the gray axis in density space and pull the hematoxylin vector towards it. What these pixels are in the tissue was not inspected.

Fix: `macenko_fit(..., dark_thresh=60)` ignores pixels whose brightest channel is below 60. After that, no slide is flagged any more. A filter at 30 was not enough: it missed hospital 1 and lowered its accuracy to 79 % (`extras/diagnose_hospital1.py`, `results/nb1_filter_comparison.csv`, `results/check_black_level_hospital1.csv`). The same filter is now part of the app's `MacenkoNormalizer` (`src/normalizers/macenko.py`, test in `tests/test_macenko_dark_pixels.py`).

## Limitations

- One dataset from five Dutch centers with similar protocols.
- Three runs, two test hospitals: differences of one to three points are not reliable.
- Modeled on Camelyon17-WILDS (Koh et al. 2021), not a reproduction: WILDS uses a DenseNet-121 and tests only on hospital 2.
- The stress test shifts color artificially; whether σ = 0.5 corresponds to a real difference between labs was not measured.

# CSCI1409 Final Project - Food Image Classification (Option A)

**Research Question:** How much better is a pretrained CNN (`ResNet18`) than a small CNN trained from scratch (`SmallCNN`) when tested on real phone photos?

## Dataset & Sources
- **Personal Test Set (`data/test/`):** **150 personal phone photos taken 2019–2026 on my iPhones (7, 11, 15 Pro)** across 6 classes (pushed before training and frozen):
  - `cake` (44 — 29.3%) — whole cakes, cheesecakes, tarts, pies, and sliced sheet cakes (sweet baked desserts served in slices; broader than the 5 Food-101 cake classes used for training)
  - `french_fries` (20 — 13.3%) — serving of french fries as the main object
  - `pizza` (24 — 16.0%) — whole pizza or pizza slices on a plate or in a box
  - `ramen` (28 — 18.7%) — noodle soup served in a bowl with visible broth and toppings
  - `sushi` (21 — 14.0%) — sushi rolls or nigiri as the main object
  - `waffles` (13 — 8.7%) — Belgian or Vienna waffles on a plate
  - **Test set frozen at commit:** `2dfd3f939ad2e627c548388df8f5e1f2adfe855d` (verified by `test_manifest.csv`, SHA-256).
  - **Why `macro-F1`:** The test set is imbalanced (`cake` 44 vs `waffles` 13, ~3.4× ratio), so `macro-F1` gives every class equal weight. 1 test photo ≈ `0.67%` accuracy.
- **Train & Validation Sets (downloaded at runtime):** Sampled from the full `food-101/images/` folder of **Food-101** (Bossard, Guillaumin, & Van Gool, *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014), combining both the official Food-101 train and test subsets (1,000 images per class, 5,000 combined for `cake`). Approved by the course instructor for training/validation only. Balanced splits: `data/train/` (250/class = 1,500) and `data/val/` (50/class = 300) with `SPLIT_SEED = 42`. Class `cake` combines 5 Food-101 classes (`chocolate_cake`, `cheesecake`, `red_velvet_cake`, `carrot_cake`, `strawberry_shortcake`).

## Labeling Rules & Examples
1. **Single primary dish:** Each photo contains one main dish occupying the center/majority of the frame (e.g., `cake/IMG_0340.jpg` — top-down view of a sliced cake; `sushi/IMG_0419.jpg` — close-up of sushi rolls on a plate).
2. **Two-dish photos & cropping rule:** If a photo contains secondary items outside the 6 classes (drinks, sauces, utensils), it is labeled by the primary dish. If a frame contains two target classes equally (e.g., sushi and ramen on one table), separate crops are made **before labeling** so each resulting image contains one primary dish (e.g., `sushi/IMG_7741.jpg` and `ramen/IMG_7741 Copy.jpg`, pHash distance = 26).
3. **Broad `cake` class note:** In this test set, `cake` includes cakes, cheesecakes, tarts, pies, and sliced sheet cakes (any sweet baked dessert served in slices). This is broader than the 5 Food-101 cake classes used for training, which directly explains why `cake` has the lowest recall (`0.34–0.55`) in error analysis.
4. **Data integrity & privacy:** Verified 0 exact MD5 duplicates and 0 pHash near-duplicates (Hamming ≤ 4) inside `data/test/`. No synthetic data, no recognizable faces or personal data. GPS location tags were stripped before training (0 / 150 GPS files); original files (`HEIC`/`JPG`/`PNG`) with full metadata are kept offline for defense verification.

## How to Reproduce Each Result
- **In Google Colab (recommended):**
  1. Open [food_classification.ipynb](https://colab.research.google.com/github/symbattad/food-classification-DL-by-Symbatik/blob/main/food_classification.ipynb) in Google Colab.
  2. Set **Runtime → Change runtime type → T4 GPU**.
  3. In Section 8 (`Run All 8 Experiments`), keep `RUN_ONLY = None` to reproduce all 8 runs, or set `RUN_ONLY = ["<experiment_name>"]` to reproduce one specific run:
     - `small_cnn_seed42`, `small_cnn_seed123`, `small_cnn_seed2026`
     - `resnet18_ft_seed42`, `resnet18_ft_seed123`, `resnet18_ft_seed2026`
     - `resnet18_frozen_seed42` (backbone frozen + BatchNorm in `eval`)
     - `resnet18_ft_no_aug_seed42` (no data augmentation ablation)
  4. Click **Runtime → Run all**. *(For an unattended `Run all` without pausing on the file upload prompt, set `UPLOAD_IN_COLAB = False` in Section 12.)*
- **Locally:**
  ```bash
  git clone https://github.com/symbattad/food-classification-DL-by-Symbatik.git
  cd food-classification-DL-by-Symbatik
  pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
  jupyter notebook food_classification.ipynb
  ```
- **Hardware & Runtime:** Google Colab **Tesla T4 GPU** (`Python 3.13`, `CUDA 13.0`, `PyTorch 2.14.1+cu130`). Each `SmallCNN` run (12 epochs) took ~2.9 min; each `ResNet18` run (8 epochs) took ~1.6–2.1 min (~19 min total for all 8 runs).
- **Reproducibility note:** Seeds, `CUBLAS_WORKSPACE_CONFIG`, and DataLoader `worker_init_fn` are fixed; small GPU floating-point differences (~±0.01) may still occur across different CUDA/hardware environments. Exact hardware, library versions, and training times are logged in `outputs/environment.json` and `outputs/experiment_log.csv`.

## Main Results (Personal Phone Test Set, N = 150)
| Model / Setup | Seeds | Best Val Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|---:|
| `SmallCNN` (from scratch, 12 ep, aug) | 42, 123, 2026 | 0.5529 (mean) | 0.3200 ± 0.0240 | **0.2864 ± 0.0443** |
| `ResNet18 Fine-Tuned` (8 ep, aug) | 42, 123, 2026 | 0.9190 (mean) | 0.6333 ± 0.0200 | **0.6439 ± 0.0226** |
| `ResNet18 Frozen` (BN eval, 8 ep, aug) | 42 | 0.8935 | 0.6333 | **0.6353** |
| `ResNet18 Fine-Tuned` (no aug, 8 ep) | 42 | 0.9134 | 0.6733 | **0.6806** |

- **Main gain (`ResNet18 FT - SmallCNN`):** **+0.3575** macro-F1 (per seed: `+0.3666` / `+0.3238` / `+0.3821`); 95% bootstrap CI (`seed=42`): `[0.2246, 0.3675]` vs `[0.5818, 0.7266]` (no overlap).
- **Error analysis (34 errors consistent across all 3 ResNet18 FT seeds):** `background` 15 (44.1%), `look_alike` 12 (35.3%), `other` (domain shift) 4 (11.8%), `angle` 2 (5.9%), `label_error` 1 (2.9%, `ramen/IMG_3004.jpg`).

## Trained Weights (GitHub Release `v1.0`)
- `resnet18_ft_seed42.pth`: https://github.com/symbattad/food-classification-DL-by-Symbatik/releases/download/v1.0/resnet18_ft_seed42.pth
- `small_cnn_seed42.pth`: https://github.com/symbattad/food-classification-DL-by-Symbatik/releases/download/v1.0/small_cnn_seed42.pth

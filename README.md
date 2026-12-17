# CSCI1409 Final Project - Food Image Classification (Option A)

**Research Question:** How much better is a pretrained CNN (`ResNet18`) than a small CNN trained from scratch (`SmallCNN`) when tested on real phone photos?

## Dataset & Sources
- **Personal Test Set (`data/test/`):** **150 personal phone photos taken 2019–2026 on my iPhones (7, 11, 15 Pro)** across 6 classes (pushed before training and frozen):
  - `cake` (44 — 29.3%) — whole cake or a slice of cake / cheesecake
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
3. **Data integrity & privacy:** Verified 0 exact MD5 duplicates and 0 pHash near-duplicates (Hamming ≤ 4) inside `data/test/`. No synthetic data, no recognizable faces or personal data. GPS location tags were stripped before training (0 / 150 GPS files); untouched original `.HEIC` files with full metadata are kept offline for defense verification.

## How to Reproduce Each Result
- **In Google Colab (recommended):**
  1. Open [food_classification.ipynb](https://colab.research.google.com/github/symbattad/food-classification-DL-by-Symbatik/blob/main/food_classification.ipynb) in Google Colab.
  2. Set **Runtime → Change runtime type → T4 GPU**.
  3. In Section 8 (`Run All 8 Experiments`), keep `RUN_ONLY = None` to reproduce all 8 runs, or set `RUN_ONLY = ["<experiment_name>"]` to reproduce one specific run:
     - `small_cnn_seed42`, `small_cnn_seed123`, `small_cnn_seed2026`
     - `resnet18_ft_seed42`, `resnet18_ft_seed123`, `resnet18_ft_seed2026`
     - `resnet18_frozen_seed42` (backbone frozen + BatchNorm in `eval`)
     - `resnet18_ft_no_aug_seed42` (no data augmentation ablation)
  4. Click **Runtime → Run all**.
- **Locally:**
  ```bash
  git clone https://github.com/symbattad/food-classification-DL-by-Symbatik.git
  cd food-classification-DL-by-Symbatik
  pip install -r requirements.txt
  jupyter notebook food_classification.ipynb
  ```
- **Reproducibility note:** Seeds, `CUBLAS_WORKSPACE_CONFIG`, and DataLoader `worker_init_fn` are fixed; small GPU floating-point differences (~±0.01) may still occur across different CUDA/hardware environments. Exact hardware, library versions, and training times are logged in `outputs/environment.json` and `outputs/experiment_log.csv`.

## Trained Weights
- `resnet18_ft_seed42.pth`: *(TODO: add GitHub Release / Google Drive link after Colab run)*
- `small_cnn_seed42.pth`: *(TODO: add GitHub Release / Google Drive link after Colab run)*

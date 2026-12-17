# food-classification-DL-by-Symbatik

we will classificate food from my gallery - i collected this photos for 5 years !

# CSCI1409 Final Project - Food Image Classification (Option A)

## Dataset & Classes
Own test set collected with smartphone camera (**150 images** across 6 classes in `data/test/`):
- `cake` (44) - whole cake or a slice of cake / cheesecake
- `french_fries` (20) - serving of french fries as the main object
- `pizza` (24) - whole pizza or pizza slices on a plate or in a box
- `ramen` (28) - noodle soup served in a bowl with visible broth and toppings
- `sushi` (21) - sushi rolls or nigiri as the main object
- `waffles` (13) - Belgian or Vienna waffles on a plate

Training (`data/train/`, 250 images per class = 1,500) and validation (`data/val/`, 50 images per class = 300) splits are built programmatically from [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) at runtime in `food_classification.ipynb` with `seed=42`.

## Labeling Rules & Examples
1. **Single primary dish:** Each photo contains one main dish occupying the center/majority of the frame (e.g., `cake/IMG_0340.jpg` - top-down view of a sliced cake; `sushi/IMG_0419.jpg` - close-up of sushi rolls on a plate).
2. **Unclear / background items:** If secondary food or drinks outside the 6 target classes (sauces, side snacks, beverages) appear in the background, the image is labeled by the primary dish. Images containing two target classes equally (e.g., burger and fries 50/50) were cropped or excluded.
3. **Data integrity & privacy:** No duplicates, no synthetic data, no recognizable faces or personal information. GPS location tags were removed from uploaded `.jpg` files for privacy; untouched original `.HEIC` files with full metadata are kept offline for defense verification.

## How to Run
1. Open `food_classification.ipynb` in Google Colab with **T4 GPU**.
2. Run all cells (`Runtime -> Run all`).
3. Outputs are saved to `outputs/` (`experiment_log.csv`, `predictions/*.csv`, `loss_curves.png`, `confusion_matrix.png`, `error_cases.csv`, `errors_to_inspect/`) and `requirements_colab.txt`.

## Trained Weights
- `resnet18_ft_seed42.pth`: *(link will be added after Colab training)*

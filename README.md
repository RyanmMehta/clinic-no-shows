# Clinic no-shows: should the clinic overbook this slot?

Classification tree that predicts whether an appointment will be a no-show, then uses the prediction to decide whether to overbook the slot or hold it.

## Data

- `data/clinic_appointments.csv`: 400 past appointments, one row per appointment, 91 no-shows (22.8%).

## How to reproduce every number

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python analysis.py
```

The 70/30 split uses a fixed random seed (42) and keeps the no-show rate the same in both parts, so every run gives the same numbers.

## What the script does

1. **Split:** 400 appointments into 280 training and 120 test, stratified on no-show.
2. **Fit:** one classification tree (v1) on the training appointments, all seven features, maximum depth 3, at least 10 appointments per leaf. The tree splits on prior no-shows (root), then SMS reminder, then prior no-shows again or age.
3. **Test fit:** baseline (predict "show" for everyone) vs v1 on the 120 test appointments: confusion matrix, accuracy, precision and recall on no-shows, plus v1's training vs test accuracy.
4. **Decision:** `overbook_or_hold(appointment)` returns `overbook` if v1 predicts a no-show, otherwise `hold`. Run on upcoming appointments D and E, with the leaf each lands in.
5. **Value:** cost table applied to each test confusion matrix (overbooked and came −$60, held and no-show −$120, otherwise $0): total, per appointment, and per year at an assumed 5,000 appointments (20 a day, 250 days). Change `APPOINTMENTS_PER_DAY` or `CLINIC_DAYS_PER_YEAR` at the top of the script to use a different volume.

## Outputs (`outputs/`)

| File | Contents |
|---|---|
| `analysis_output.txt` | Full printed output |
| `tree_rules.txt` | The tree as text rules |
| `test_fit_baseline_vs_v1.csv` | Confusion matrix, accuracy, precision, recall on test appointments |
| `v1_train_vs_test_accuracy.csv` | v1 accuracy on training vs test |
| `decisions_D_E.csv` | Leaf, path and decision for appointments D and E |
| `value_baseline_vs_v1.csv` | Total, per-appointment and per-year value of each plan |
| `tree_v1.png` | Picture of the v1 tree, leaves numbered 1 to 5 left to right |
| `confusion_matrices_baseline_vs_v1.png` | Chart: confusion matrices, baseline vs v1 |
| `value_per_appointment_baseline_vs_v1.png` | Chart: value per appointment, baseline vs v1 |
| `table_test_fit.png` | Table image: test confusion matrix and metrics |
| `table_train_vs_test.png` | Table image: v1 training vs test accuracy |
| `table_value.png` | Table image: value of each plan |
| `tree_v1_slide.png` | Compact tree for slides: each leaf's decision and no-show rate |
| `table_test_fit_slide.png`, `table_value_slide.png` | Narrower versions of the two tables, sized for slides |

All charts and table images are drawn by `analysis.py` (bottom of the file).

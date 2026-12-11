# Data Mining Project — Python Scripts Version

This is the same project as the notebooks in the parent folder, written as plain Python scripts in the style of the
lab code. The folder is **standalone**: it has its own copy of the data, so you can copy or zip just this folder.
Each script runs **independently**: no script imports another or needs another to run first.

| Script | Task | Dataset (in `data/`) |
|---|---|---|
| `1_regression_car_price.py` | Regression — Used Car Price Prediction | `car_details_v3.csv` |
| `2_classification_customer_churn.py` | Classification — Customer Churn Prediction | `telecom_churn.csv` (+ `telco_customer_churn.csv` for the appendix) |
| `3_association_rules_movies.py` | Association Rules — Movie Recommendation Patterns | `ml-latest-small/` |

## How to run

Install the packages once:

```powershell
pip install -r requirements.txt
```

Run any script. It finds its data relative to its own location, so you can run it from any folder:

```powershell
python 1_regression_car_price.py
```

* Each chart opens in a window; **close the window to continue** to the next step.
* To skip the windows and only save the charts, add `--no-show`:
  `python 2_classification_customer_churn.py --no-show`
* **Spyder:** open a script and press **F5** to run it all, or run it step by step with the `# %%` cells
  (**Ctrl+Enter** runs the current cell). Charts appear in the Plots pane.

The classification script takes the longest, mostly because of the SVM in cross-validation; the association rules
script finishes in seconds.

## What each script produces

* **Console report.** Section by section, A–G, it prints the dataset summary, every preprocessing decision, the
  cross-validation and test metrics, predictions for new values, and a conclusion.
* **`outputs/<task>/`** (created automatically):
  * every chart as a numbered PNG (`01_…png`, `02_…png`, …),
  * the results as CSV files: test metrics, cross-validation results, test-set predictions, and for task 3 the full
    list of rules plus their train-vs-test metrics.

The `outputs/` folder already holds the results of a full run. Running a script again overwrites them with the same
results, because every random step uses `random_state = 0`.

## Where each requirement is (A–G)

The `# %%` cell titles inside every script carry the requirement letter.

| Requirement | Regression (1) | Classification (2) | Association Rules (3) |
|---|---|---|---|
| **A** Own dataset | cell 1 | cell 1 | cell 1 |
| **B** Preprocessing | cells 3, 5 | cells 3, 5 | cell 3 |
| **C** Train/Test 80/20 + cross-validation | cells 4, 6 | cells 4, 6 | cell 4 (80/20 split of users) |
| **D** Predict new values | cell 9 | cell 9 | cell 8 |
| **E** Predicted vs. actual visualization | cell 8 | cell 8 | cell 7 |
| **F** Evaluation metrics | cell 7 — MSE, RMSE, R² | cell 7 — Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC | cells 5–6 — Support, Confidence, Lift |
| **G** Supporting visualizations | cells 2, 3, 5, 7, 8 | cells 2, 3, 5, 7, 8 | cells 2, 3, 6, 7 |

## Results (identical to the notebooks)

* **Regression:** Random Forest is best by cross-validation. Test R² is 0.92 on log price and 0.84 in rupees, with
  MAE ≈ 77,000 rupees and a median error of 11.8 %. Multiple Linear Regression gets R² 0.87 in rupees.
* **Classification:** the Decision Tree (best by cross-validated F1) reaches **98.4 % test accuracy**, above the
  required 85 % and the 85.5 % "always No" baseline, with precision 1.00, recall 0.89 and F1 0.94. Five of seven models
  pass 85 %. Section 11 shows the IBM Telco dataset stops at about 80 %.
* **Association rules:** 981 rules. 99.9 % still have lift > 1 on held-out users. The recommendations are correct
  32.8 % of the time, against 21.5 % for the most-popular baseline.

## Folder layout

```
python_scripts/
├── 1_regression_car_price.py
├── 2_classification_customer_churn.py
├── 3_association_rules_movies.py
├── data/
│   ├── car_details_v3.csv
│   ├── telecom_churn.csv
│   ├── telco_customer_churn.csv   (appendix only)
│   └── ml-latest-small/
├── outputs/            (charts + CSV results, created by the scripts)
│   ├── regression/
│   ├── classification/
│   └── association_rules/
├── requirements.txt
└── README.md
```

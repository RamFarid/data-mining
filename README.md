# Data Mining Project — Regression, Classification, Association Rules

Three tasks from `DM Tasks.pdf`, one Jupyter notebook each. Every notebook is already executed, so all tables and
charts are visible as soon as you open it. You only need to re-run if you change something.

| # | Task | Notebook | Dataset |
|---|---|---|---|
| 1 | Regression — Used Car Price Prediction | `1_Regression_Car_Price.ipynb` | CarDekho "Car details v3" (8,128 cars) |
| 2 | Classification — Customer Churn Prediction | `2_Classification_Customer_Churn.ipynb` | IBM Telco Customer Churn (7,043 customers) |
| 3 | Association Rules — Movie Recommendation Patterns | `3_Association_Rules_Movies.ipynb` | MovieLens Latest Small (100,836 ratings) |

**Prefer plain Python scripts?** The same project as `.py` scripts (Spyder-style, like the labs) is in the standalone
folder [`python_scripts/`](python_scripts/README.md). It has its own data copy, saves every chart and result table to
`outputs/`, and each script runs on its own.

## How to run

```powershell
pip install -r requirements.txt
jupyter notebook
```

Open a notebook and choose **Run → Run All Cells**. The notebooks read the data from the `data/` folder with relative
paths, so start Jupyter from this `Project` folder.

**Google Colab:** upload the notebook and the matching file(s) from `data/` (keep the `data/` folder name), and run
`!pip install apyori imbalanced-learn` first.

## Where each requirement is (A–G)

| Requirement | Regression (1) | Classification (2) | Association Rules (3) |
|---|---|---|---|
| **A** Own dataset | §1 | §1 | §1 |
| **B** Preprocessing | §3, §5 | §3, §5 | §3 |
| **C** Train/Test 80/20 + cross-validation | §4, §6 | §4, §6 | §4 (80/20 split of users) |
| **D** Predict new values | §9 | §9 | §8 |
| **E** Predicted vs. actual visualization | §8 | §8 | §7 |
| **F** Evaluation metrics | §7 MSE, RMSE, R² | §7 Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC | §5–6 Support, Confidence, Lift |
| **G** Supporting visualizations | §2, §3, §5, §7, §8 | §2, §3, §5, §7, §8 | §2, §3, §6, §7 |

### Preprocessing done in each task (B)

| Step | Regression | Classification | Association Rules |
|---|---|---|---|
| Remove duplicates | 1,202 duplicate listings | 22 duplicate customers | 5 movies stored under 2 IDs merged |
| Missing values | median / most-frequent imputation (`SimpleImputer`) | blank `TotalCharges` → 0 (new customers) | none found (checked) |
| Outliers | IQR: extreme `km_driven` removed, skewed price log-transformed | IQR + box plots: none found | IQR: 36 extreme "super-users" removed |
| Encoding | One-hot (nominal), ordinal (`owner`) | One-hot (`ColumnTransformer`), `LabelEncoder` for target | transactions as list of lists (Lab 8) + one-hot basket matrix |
| Feature selection | correlation + mutual information; `torque`, `name` dropped | chi-square test: `gender`, `PhoneService` dropped | min-support item pruning (Apriori property) |
| Feature scaling | `StandardScaler` (fit on train only) | `StandardScaler` (fit on train only) | not needed (explained) |
| Imbalance | not applicable to regression (explained) | SMOTE on the training set only | not applicable (explained) |

## Results summary

**Regression.** Five models from Lab 5 were compared: Multiple Linear, Polynomial, SVR, Decision Tree and Random
Forest. **Random Forest** has the best cross-validation score. On the test set its R² is 0.92 on log price and 0.84
in rupees, with MAE ≈ ₹77,000, and half of the cars are predicted within about 12 % of their real price. Linear
Regression gets the highest R² in rupees (0.87), because that score is dominated by a few luxury cars; the notebook
explains this.

**Classification.** Five models were compared: Logistic Regression, KNN, Decision Tree, Naïve Bayes and SVM.
**Logistic Regression** has the best F1 (0.62) and ROC-AUC (0.83), and catches 78 % of the customers who churn. SVM
has the highest accuracy but misses more churners, which is the accuracy paradox from the lecture.

**Association rules.** Apriori (`apyori`, Lab 8) with min support 0.15, min confidence 0.6 and min lift 1.5 found
981 rules. The strongest are about sequels (*Lord of the Rings*, *Star Wars*). On held-out users, 99.9 % of the
rules keep lift > 1. The rule-based recommendations are right 33 % of the time, against 22 % for "most popular movies".

## Data sources

* Telco Customer Churn — IBM sample data, <https://github.com/IBM/telco-customer-churn-on-icp4d> (also on Kaggle as "Telco Customer Churn").
* Car details v3 — CarDekho vehicle dataset from Kaggle ("Vehicle dataset", file `Car details v3.csv`), copy from <https://github.com/chandanverma07/DataSets>.
* MovieLens Latest Small — F. Maxwell Harper and Joseph A. Konstan, GroupLens Research, <https://grouplens.org/datasets/movielens/> (see `data/ml-latest-small/README.txt` for the usage licence).

## Folder layout

```
Project/
├── 1_Regression_Car_Price.ipynb
├── 2_Classification_Customer_Churn.ipynb
├── 3_Association_Rules_Movies.ipynb
├── data/
│   ├── car_details_v3.csv
│   ├── telco_customer_churn.csv
│   └── ml-latest-small/   (ratings.csv, movies.csv, ...)
├── python_scripts/        (standalone scripts version, see its README)
├── requirements.txt
├── README.md
└── DM Tasks.pdf
```

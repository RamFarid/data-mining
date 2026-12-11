# -*- coding: utf-8 -*-
"""
Task 2 - Classification: Customer Churn Prediction
==================================================

Goal    : predict whether a telecom customer will leave the service (Churn = Yes) or stay (Churn = No).
Dataset : IBM Telco Customer Churn (7,043 customers, 21 columns; also on Kaggle as "Telco Customer Churn"),
          file data/telco_customer_churn.csv

Requirements of DM Tasks.pdf covered by this script:
    A. Own dataset ............................ section 1
    B. Preprocessing .......................... sections 3 and 5
    C. Train/Test split 80/20 + cross-validation sections 4 and 6
    D. Predict new values ..................... section 9
    E. Predicted vs. actual visualization ..... section 8
    F. Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC ... section 7
    G. Supporting visualizations .............. sections 2, 3, 5, 7, 8

Run it from any folder:      python 2_classification_customer_churn.py
Without plot windows:        python 2_classification_customer_churn.py --no-show
In Spyder you can run it whole (F5) or cell by cell (# %% cells, Ctrl+Enter).
Every figure is saved to outputs/classification/ and the metrics to CSV files there.
"""

# %% 0. Importing the libraries
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ----- settings -------------------------------------------------------------
try:
    BASE_DIR = Path(__file__).resolve().parent      # folder of this script
except NameError:                                   # running single cells in Spyder
    BASE_DIR = Path.cwd()
DATA_FILE = BASE_DIR / 'data' / 'telco_customer_churn.csv'
OUTPUT_DIR = BASE_DIR / 'outputs' / 'classification'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SHOW_PLOTS = '--no-show' not in sys.argv
RANDOM_STATE = 0

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 30)
pd.set_option('display.width', 180)
_figure_number = 0


def finish_plot(name):
    """Save the current figure to outputs/ and show it (unless --no-show)."""
    global _figure_number
    _figure_number += 1
    plt.savefig(OUTPUT_DIR / f'{_figure_number:02d}_{name}.png', dpi=120, bbox_inches='tight')
    if SHOW_PLOTS and 'agg' not in matplotlib.get_backend().lower():
        plt.show()
    plt.close('all')


def section(title):
    print('\n' + '=' * 80 + f'\n{title}\n' + '=' * 80)


# %% 1. A - Importing the dataset
section('1. A - Importing the dataset')
dataset = pd.read_csv(DATA_FILE)
print('Shape (rows, columns):', dataset.shape)
print(dataset.head())
print()
dataset.info()

# Columns: customerID (identifier, dropped), demographics (gender, SeniorCitizen, Partner, Dependents),
# account (tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges),
# services (PhoneService, MultipleLines, InternetService, OnlineSecurity, ... StreamingMovies),
# TARGET: Churn (Yes / No).  Note: TotalCharges is read as TEXT -> fixed in section 3.

# %% 2. G - Exploring the data (visualizations)
section('2. G - Exploring the data')
counts = dataset['Churn'].value_counts()
print('Class counts:')
print(counts.to_string())
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(counts.index, counts.values, color=['#4C72B0', '#DD8452'])
axes[0].set_title('Number of customers per class')
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 50, f'{v} ({v / len(dataset):.1%})', ha='center')
axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%', colors=['#4C72B0', '#DD8452'])
axes[1].set_title('Churn share')
finish_plot('class_balance')
# Only ~27 % of customers churn -> the classes are IMBALANCED (Lab 4 uses subscription churn as its example).

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for ax, col in zip(axes, ['Contract', 'InternetService', 'PaymentMethod']):
    rate = dataset.groupby(col)['Churn'].apply(lambda s: (s == 'Yes').mean()).sort_values()
    ax.barh(rate.index, rate.values, color='#DD8452')
    ax.set_title(f'Churn rate by {col}')
    ax.set_xlim(0, 0.5)
    for i, v in enumerate(rate.values):
        ax.text(v + 0.005, i, f'{v:.0%}', va='center')
plt.tight_layout()
finish_plot('churn_rate_by_category')
# Month-to-month contracts, fiber-optic internet and electronic-check payment churn much more.

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(data=dataset, x='tenure', hue='Churn', bins=36, multiple='stack', ax=axes[0])
axes[0].set_title('Tenure (months) by churn')
sns.histplot(data=dataset, x='MonthlyCharges', hue='Churn', bins=36, multiple='stack', ax=axes[1])
axes[1].set_title('Monthly charges by churn')
finish_plot('tenure_and_charges')
# New customers (low tenure) and customers with high monthly charges churn the most.

# %% 3. B - Data preprocessing (cleaning)
section('3. B - Data preprocessing (cleaning)')

# ---- 3.1 Fixing data types and handling missing values ---------------------------
# TotalCharges is stored as text; blank strings ' ' hide the missing values.
dataset['TotalCharges'] = pd.to_numeric(dataset['TotalCharges'], errors='coerce')
print('Missing values per column:')
print(dataset.isnull().sum()[dataset.isnull().sum() > 0].to_string())
print(dataset[dataset['TotalCharges'].isnull()][['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']])
# All 11 missing TotalCharges belong to customers with tenure = 0 (joined this month, not billed yet).
# Domain knowledge (Data Preprocessing I - choosing an imputation technique): the correct value is 0,
# a mean/median fill would be wrong.
dataset['TotalCharges'] = dataset['TotalCharges'].fillna(0)
print('Missing values after filling:', dataset.isnull().sum().sum())

# ---- 3.2 Removing duplicates --------------------------------------------------
# customerID is unique for every row and hides duplicated records -> drop it first
dataset = dataset.drop(columns=['customerID'])
print('\nDuplicated rows:', dataset.duplicated().sum())
dataset = dataset.drop_duplicates().reset_index(drop=True)
print('Shape after removing duplicates:', dataset.shape)
# Identical rows add no information; a copy in both train and test would make the test score too optimistic.

# ---- 3.3 Outlier detection (IQR method + box plots) -------------------------------
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']


def iqr_outliers(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return ((series < lower) | (series > upper)).sum(), lower, upper


print()
for col in numeric_cols:
    n, lo, hi = iqr_outliers(dataset[col])
    print(f'{col:15s} lower={lo:9.2f}  upper={hi:9.2f}  outliers={n}')

fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
for ax, col in zip(axes, numeric_cols):
    sns.boxplot(x=dataset[col], ax=ax, color='#8FB0D9')
    ax.set_title(col)
finish_plot('outliers_boxplots')
# No value lies outside the IQR fences -> no outliers to remove. TotalCharges is skewed, but the tail is real.

# %% 4. C - Splitting the dataset into the Training set and Test set (80/20)
section('4. C - Train/Test split (80/20, stratified)')
# Split BEFORE every step that learns from data (feature selection, encoding, scaling, SMOTE):
# lecture Classification II - scaling parameters must be calculated on the training set only.
# stratify=y keeps the same churn ratio in both sets.
X = dataset.drop(columns=['Churn'])   # independent variables
y = dataset['Churn']                  # dependent variable

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
print('Training set:', X_train.shape, '  Test set:', X_test.shape)
print('Churn ratio  train: {:.3f}  test: {:.3f}'.format((y_train == 'Yes').mean(), (y_test == 'Yes').mean()))

# %% 5. B - Data preprocessing learned on the training set
section('5. B - Feature selection, encoding, scaling, imbalance')

# ---- 5.1 Feature selection: chi-square test (filter method) -----------------------
# Data Preprocessing I uses the chi-square test for correlation between nominal attributes;
# Data Preprocessing III calls this a FILTER method. If p-value > 0.05 the feature is independent of churn.
categorical_cols = [c for c in X_train.columns if c not in numeric_cols]
chi_rows = []
for col in categorical_cols:
    chi2, p, dof, _ = chi2_contingency(pd.crosstab(X_train[col], y_train))
    chi_rows.append({'feature': col, 'chi2': chi2, 'p_value': p})
chi_table = pd.DataFrame(chi_rows).sort_values('chi2', ascending=False).reset_index(drop=True)
chi_table['keep'] = chi_table['p_value'] <= 0.05
print('Chi-square test of each categorical feature vs. Churn (training set):')
print(chi_table.to_string(formatters={'chi2': '{:.1f}'.format, 'p_value': '{:.2e}'.format}))
chi_table.to_csv(OUTPUT_DIR / 'chi_square_feature_selection.csv', index=False)

plt.figure(figsize=(10, 5))
plt.barh(chi_table['feature'], chi_table['chi2'],
         color=['#4C72B0' if k else '#C44E52' for k in chi_table['keep']])
plt.gca().invert_yaxis()
plt.title('Chi-square score of each categorical feature vs. Churn (red = dropped, p > 0.05)')
plt.xlabel('chi-square statistic')
finish_plot('chi_square_scores')

corr = pd.concat([X_train[numeric_cols], (y_train == 'Yes').astype(int).rename('Churn')], axis=1).corr()
plt.figure(figsize=(5, 4))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1)
plt.title('Correlation of numeric features')
finish_plot('numeric_correlation')
# All numeric features are correlated with churn -> kept. TotalCharges ~ tenure x MonthlyCharges, but it still
# carries extra information about total spending -> kept.

dropped_features = chi_table.loc[~chi_table['keep'], 'feature'].tolist()
print('\nDropped features:', dropped_features)
categorical_cols = [c for c in categorical_cols if c not in dropped_features]
selected_features = categorical_cols + numeric_cols
X_train = X_train[selected_features]
X_test = X_test[selected_features]
print('Number of features kept:', len(selected_features))

# ---- 5.2 Encoding the independent variables (One-Hot Encoding, Lab 2&3) -------------
# All remaining categorical features are NOMINAL. drop='if_binary': Yes/No columns -> one 0/1 column,
# multi-category columns -> dummy variables. Numeric columns pass through.
ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(drop='if_binary'), categorical_cols)],
    remainder='passthrough')
X_train_enc = ct.fit_transform(X_train)      # fit on the training set only
X_test_enc = ct.transform(X_test)            # reuse the same encoding for the test set
feature_names = [n.replace('encoder__', '').replace('remainder__', '') for n in ct.get_feature_names_out()]
print('\nColumns after encoding:', len(feature_names))

# ---- 5.3 Encoding the dependent variable (Label Encoding) ---------------------------
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
print('Classes:', {cls: int(code) for cls, code in zip(le.classes_, le.transform(le.classes_))})

# ---- 5.4 Feature scaling (Standardization) ------------------------------------------
# KNN and SVM use distances: TotalCharges (up to 8,700) would dominate 0/1 columns. Fitted on training set only.
sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train_enc)
X_test_sc = sc.transform(X_test_enc)
print('\nScaled numeric columns (training set):')
print(pd.DataFrame(X_train_sc, columns=feature_names)[numeric_cols].describe().loc[['mean', 'std']].round(3))

# ---- 5.5 Handling the imbalanced classes (SMOTE, Lab 4) ------------------------------
# With 73 % "No", always predicting "No" already gives 73 % accuracy (accuracy paradox).
# SMOTE creates synthetic churners between existing ones and their k nearest neighbours.
# Applied to the TRAINING set only; the test set keeps the real class ratio.
smote = SMOTE(random_state=RANDOM_STATE)
X_train_bal, y_train_bal = smote.fit_resample(X_train_sc, y_train_enc)

before = pd.Series(y_train_enc).value_counts().sort_index()
after = pd.Series(y_train_bal).value_counts().sort_index()
print('\nTraining classes before SMOTE:', dict(zip(le.classes_, before.values.tolist())),
      '  after SMOTE:', dict(zip(le.classes_, after.values.tolist())))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, s, title in [(axes[0], before, 'Training set before SMOTE'), (axes[1], after, 'Training set after SMOTE')]:
    ax.bar(le.inverse_transform(s.index), s.values, color=['#4C72B0', '#DD8452'])
    ax.set_title(title)
    for i, v in enumerate(s.values):
        ax.text(i, v + 40, str(v), ha='center')
finish_plot('smote_balancing')

# %% 6. Training the classification models + C - cross-validation
section('6. Training the models + 5-fold stratified cross-validation')
# Classifiers from the lectures and labs: Logistic Regression (Lab 6), KNN (Lab 6 / Classification II),
# Decision Tree with entropy = information gain (ID3 lecture), Naive Bayes and SVM (Classification I/II).
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'KNN (k=15)': KNeighborsClassifier(n_neighbors=15, metric='minkowski', p=2),
    'Decision Tree': DecisionTreeClassifier(criterion='entropy', max_depth=6, min_samples_leaf=20,
                                            random_state=RANDOM_STATE),
    'Naive Bayes': GaussianNB(),
    # CalibratedClassifierCV gives the SVM probabilities (needed for ROC-AUC); it replaces SVC(probability=True)
    'SVM (RBF)': CalibratedClassifierCV(SVC(kernel='rbf', random_state=RANDOM_STATE), ensemble=False),
}

# SMOTE runs INSIDE each fold (imblearn Pipeline) so the validation fold never contains synthetic customers.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
metric_names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
cv_rows = []
for name, model in models.items():
    pipe = ImbPipeline([('smote', SMOTE(random_state=RANDOM_STATE)), ('model', model)])
    scores = cross_validate(pipe, X_train_sc, y_train_enc, cv=cv, scoring=metric_names)
    cv_rows.append({'Model': name, **{m: scores[f'test_{m}'].mean() for m in metric_names}})
cv_results = pd.DataFrame(cv_rows).set_index('Model')
print(cv_results.round(3))
cv_results.to_csv(OUTPUT_DIR / 'cross_validation_results.csv')

# Training each model on the whole balanced training set and predicting the test set
results, predictions, probabilities = [], {}, {}
for name, model in models.items():
    model.fit(X_train_bal, y_train_bal)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]
    predictions[name], probabilities[name] = y_pred, y_prob
    results.append({'Model': name,
                    'Accuracy': accuracy_score(y_test_enc, y_pred),
                    'Precision': precision_score(y_test_enc, y_pred),
                    'Recall': recall_score(y_test_enc, y_pred),
                    'F1-Score': f1_score(y_test_enc, y_pred),
                    'ROC-AUC': roc_auc_score(y_test_enc, y_prob)})
results = pd.DataFrame(results).set_index('Model')

# %% 7. F - Evaluation metrics on the Test set
section('7. F - Evaluation metrics on the Test set')
#  Accuracy  - share of correct predictions (misleading with imbalanced classes)
#  Precision - of the customers flagged as "will churn", how many really churn
#  Recall    - of the customers who really churn, how many we catch (matters most for a retention team)
#  F1-Score  - harmonic mean of precision and recall (recommended for imbalanced data, Lab 4)
#  ROC-AUC   - how well churners are ranked above non-churners at every threshold (0.5 random, 1 perfect)
print(results.round(3))
results.to_csv(OUTPUT_DIR / 'test_metrics.csv')

results.plot(kind='bar', figsize=(13, 4.5), rot=0, colormap='tab10')
plt.title('Test-set metrics of all models')
plt.ylim(0, 1)
plt.legend(loc='lower right', ncol=5)
finish_plot('test_metrics')

best_name = results['F1-Score'].idxmax()     # best balance of precision and recall
best_model = models[best_name]
y_pred_best = predictions[best_name]
print('\nBest model by F1-Score:', best_name)
print(classification_report(y_test_enc, y_pred_best, target_names=le.classes_, digits=3))

# Confusion matrices (Lab 6 style)
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test_enc, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_)
    ax.set_title(name)
    ax.set_xlabel('Predicted Values')
    ax.set_ylabel('Actual Values')
plt.tight_layout()
finish_plot('confusion_matrices')
print('Confusion matrix of the best model (rows = actual No/Yes, columns = predicted No/Yes):')
print(confusion_matrix(y_test_enc, y_pred_best))

# ROC curves
plt.figure(figsize=(7, 6))
for name, y_prob in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test_enc, y_prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc_score(y_test_enc, y_prob):.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random guess (AUC = 0.5)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC curves on the Test set')
plt.legend(loc='lower right')
finish_plot('roc_curves')

# %% 8. E - Visualizing the results: predicted vs. actual
section('8. E - Predicted vs. actual')
cm = confusion_matrix(y_test_enc, y_pred_best)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], xticklabels=le.classes_, yticklabels=le.classes_)
axes[0].set_title(f'Confusion matrix - {best_name}')
axes[0].set_xlabel('Predicted Values')
axes[0].set_ylabel('Actual Values')
compare = pd.DataFrame({'Actual': pd.Series(le.inverse_transform(y_test_enc)).value_counts(),
                        'Predicted': pd.Series(le.inverse_transform(y_pred_best)).value_counts()})
compare.plot(kind='bar', ax=axes[1], rot=0, color=['#4C72B0', '#DD8452'])
axes[1].set_title('Number of customers per class: actual vs. predicted')
plt.tight_layout()
finish_plot('best_model_actual_vs_predicted')
print('Customers per class, actual vs. predicted:')
print(compare)

prob_df = pd.DataFrame({'Predicted churn probability': probabilities[best_name],
                        'Actual': le.inverse_transform(y_test_enc)})
plt.figure(figsize=(10, 4))
sns.histplot(data=prob_df, x='Predicted churn probability', hue='Actual', bins=30, stat='density',
             common_norm=False, element='step')
plt.axvline(0.5, color='k', ls='--')
plt.title(f'{best_name}: predicted probability separated by the actual class')
finish_plot('probability_by_actual_class')

n = 40
fig, ax = plt.subplots(figsize=(14, 2.8))
ax.scatter(range(n), y_test_enc[:n], s=120, facecolors='none', edgecolors='#4C72B0', label='Actual', lw=2)
ax.scatter(range(n), y_pred_best[:n], s=30, color='#DD8452', label='Predicted')
ax.set_yticks([0, 1])
ax.set_yticklabels(le.classes_)
ax.set_xlabel('Test customer #')
ax.set_title(f'Actual vs. predicted churn for {n} test customers (filled dot inside the circle = correct)')
ax.legend(loc='center right')
finish_plot('actual_vs_predicted_customers')

side_by_side = pd.DataFrame({'Actual': le.inverse_transform(y_test_enc),
                             'Predicted': le.inverse_transform(y_pred_best),
                             'Churn probability': probabilities[best_name].round(3)})
print('\nFirst 10 test customers:')
print(side_by_side.head(10))
side_by_side.to_csv(OUTPUT_DIR / 'test_predictions.csv', index=False)

# %% 9. D - Predicting the output of new values
section('9. D - Predicting new customers')
# Three new customers; the same selected features, the same encoder and the same scaler are reused.
new_customers = pd.DataFrame([
    # 1) new customer, month-to-month, fiber optic, electronic check -> high-risk profile
    {'gender': 'Female', 'SeniorCitizen': 0, 'Partner': 'No', 'Dependents': 'No', 'tenure': 2,
     'PhoneService': 'Yes', 'MultipleLines': 'No', 'InternetService': 'Fiber optic',
     'OnlineSecurity': 'No', 'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': 'No',
     'StreamingTV': 'Yes', 'StreamingMovies': 'Yes', 'Contract': 'Month-to-month',
     'PaperlessBilling': 'Yes', 'PaymentMethod': 'Electronic check',
     'MonthlyCharges': 95.5, 'TotalCharges': 191.0},
    # 2) loyal customer on a two-year contract with automatic payment -> low-risk profile
    {'gender': 'Male', 'SeniorCitizen': 0, 'Partner': 'Yes', 'Dependents': 'Yes', 'tenure': 60,
     'PhoneService': 'Yes', 'MultipleLines': 'Yes', 'InternetService': 'DSL',
     'OnlineSecurity': 'Yes', 'OnlineBackup': 'Yes', 'DeviceProtection': 'Yes', 'TechSupport': 'Yes',
     'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': 'Two year',
     'PaperlessBilling': 'No', 'PaymentMethod': 'Bank transfer (automatic)',
     'MonthlyCharges': 65.0, 'TotalCharges': 3900.0},
    # 3) in between: one-year contract, one year with the company
    {'gender': 'Female', 'SeniorCitizen': 1, 'Partner': 'Yes', 'Dependents': 'No', 'tenure': 12,
     'PhoneService': 'Yes', 'MultipleLines': 'No', 'InternetService': 'Fiber optic',
     'OnlineSecurity': 'No', 'OnlineBackup': 'Yes', 'DeviceProtection': 'No', 'TechSupport': 'No',
     'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': 'One year',
     'PaperlessBilling': 'Yes', 'PaymentMethod': 'Credit card (automatic)',
     'MonthlyCharges': 80.0, 'TotalCharges': 960.0},
])


def prepare(raw):
    """Apply the exact preprocessing of the training set to raw customer rows."""
    df = raw.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df = df[selected_features]               # same selected features
    return sc.transform(ct.transform(df))    # same encoder, same scaler


new_X = prepare(new_customers)
output = new_customers[['tenure', 'Contract', 'InternetService', 'PaymentMethod', 'MonthlyCharges']].copy()
output['Predicted Churn'] = le.inverse_transform(best_model.predict(new_X))
output['Churn probability'] = best_model.predict_proba(new_X)[:, 1].round(3)
print('Model used:', best_name)
print(output.to_string(index=False))

# %% 10. Conclusion
section('10. Conclusion')
best = results.loc[best_name]
most_accurate = results['Accuracy'].idxmax()
print(f"""* Cleaning: blank TotalCharges fixed by domain knowledge (0), duplicates removed, no outliers found,
  chi-square filter dropped {dropped_features}, one-hot encoding, standardization, SMOTE on the training set only.
* Models are compared by F1-Score and ROC-AUC because the classes are imbalanced.
* Best model: {best_name}  ->  F1 = {best['F1-Score']:.3f}, ROC-AUC = {best['ROC-AUC']:.3f},
  recall = {best['Recall']:.3f} (share of real churners caught), precision = {best['Precision']:.3f}.
* Highest accuracy: {most_accurate} ({results.loc[most_accurate, 'Accuracy']:.3f}) but recall only
  {results.loc[most_accurate, 'Recall']:.3f} -> the accuracy paradox: accuracy alone would pick the wrong model.
* Figures and CSV results saved in: {OUTPUT_DIR}""")

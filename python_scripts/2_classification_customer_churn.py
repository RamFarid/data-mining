# -*- coding: utf-8 -*-
"""
Task 2 - Classification: Customer Churn Prediction
==================================================

Goal    : predict whether a telecom customer will leave the service (Churn = Yes) or stay (Churn = No).
Dataset : Telecom Churn (Orange / BigML "churn" dataset): 3,333 customers of a US telecom company with their
          plans, call usage and customer-service calls. File: data/telecom_churn.csv
Target  : test-set accuracy of 85 % or more. The appendix (section 11) shows why the IBM Telco dataset was not
          used: honest models on it stop at about 80 %.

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

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ----- settings -------------------------------------------------------------
try:
    BASE_DIR = Path(__file__).resolve().parent      # folder of this script
except NameError:                                   # running single cells in Spyder
    BASE_DIR = Path.cwd()
DATA_FILE = BASE_DIR / 'data' / 'telecom_churn.csv'
TELCO_FILE = BASE_DIR / 'data' / 'telco_customer_churn.csv'   # only used in the appendix
OUTPUT_DIR = BASE_DIR / 'outputs' / 'classification'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SHOW_PLOTS = '--no-show' not in sys.argv
RANDOM_STATE = 0
TARGET_ACCURACY = 0.85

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

# Simple column names; target values "True." / "False." -> Yes / No
dataset.columns = ['state', 'account_length', 'area_code', 'phone', 'intl_plan', 'vmail_plan', 'vmail_messages',
                   'day_mins', 'day_calls', 'day_charge', 'eve_mins', 'eve_calls', 'eve_charge',
                   'night_mins', 'night_calls', 'night_charge', 'intl_mins', 'intl_calls', 'intl_charge',
                   'custserv_calls', 'churn']
dataset['churn'] = dataset['churn'].str.strip('.').map({'True': 'Yes', 'False': 'No'})
print()
dataset.info()
# Columns: state, area_code, phone (identifier), account_length (days), intl_plan / vmail_plan (yes/no),
# vmail_messages, minutes / calls / charge for day, evening, night and international calls,
# custserv_calls (calls to customer service). TARGET: churn (Yes / No).

# %% 2. G - Exploring the data (visualizations)
section('2. G - Exploring the data')
counts = dataset['churn'].value_counts()
print('Class counts:')
print(counts.to_string())
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(counts.index, counts.values, color=['#4C72B0', '#DD8452'])
axes[0].set_title('Number of customers per class')
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 30, f'{v} ({v / len(dataset):.1%})', ha='center')
axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%', colors=['#4C72B0', '#DD8452'])
axes[1].set_title('Churn share')
finish_plot('class_balance')
# Only 14.5 % churn -> IMBALANCED classes (Lab 4).
# ACCURACY PARADOX: always answering "No" is already 85.5 % accurate while catching zero churners.
# A useful model must be clearly above 85.5 % AND have a good recall / F1 for churners (checked in section 7).

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
for ax, col, title in [(axes[0], 'intl_plan', 'international plan'), (axes[1], 'vmail_plan', 'voice-mail plan')]:
    rate = dataset.groupby(col)['churn'].apply(lambda s: (s == 'Yes').mean())
    ax.bar(rate.index, rate.values, color='#DD8452')
    ax.set_title(f'Churn rate by {title}')
    ax.set_ylim(0, 0.6)
    for i, v in enumerate(rate.values):
        ax.text(i, v + 0.01, f'{v:.0%}', ha='center')
rate = dataset.groupby('custserv_calls')['churn'].apply(lambda s: (s == 'Yes').mean())
axes[2].bar(rate.index.astype(str), rate.values, color='#C44E52')
axes[2].set_title('Churn rate by number of customer-service calls')
axes[2].set_xlabel('customer-service calls')
plt.tight_layout()
finish_plot('churn_rate_by_plan_and_service_calls')
print('\nChurn rate by international plan:', dataset.groupby('intl_plan')['churn'].apply(
    lambda s: round((s == 'Yes').mean(), 3)).to_dict())
# International plan: ~42 % churn vs ~11 %. From the 4th customer-service call the churn rate jumps from ~10 % to 45 %+.

total_charge = dataset[['day_charge', 'eve_charge', 'night_charge', 'intl_charge']].sum(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(data=dataset, x='day_mins', hue='churn', bins=40, multiple='stack', ax=axes[0])
axes[0].set_title('Day minutes by churn')
sns.histplot(x=total_charge, hue=dataset['churn'], bins=40, multiple='stack', ax=axes[1])
axes[1].set_title('Total charge (whole bill) by churn')
axes[1].set_xlabel('total charge ($)')
finish_plot('usage_by_churn')
print('Churn rate with total charge > $70: {:.1%}   <= $70: {:.1%}'.format(
    (dataset.loc[total_charge > 70, 'churn'] == 'Yes').mean(), (dataset.loc[total_charge <= 70, 'churn'] == 'Yes').mean()))

# %% 3. B - Data preprocessing (cleaning)
section('3. B - Data preprocessing (cleaning)')

# ---- 3.1 Missing values -----------------------------------------------------------
print('Missing values in the whole dataset:', dataset.isnull().sum().sum())
# none -> nothing to impute (otherwise SimpleImputer, Lab 2&3, fitted on the training set)

# ---- 3.2 Removing duplicates ---------------------------------------------------------
print('Phone numbers unique:', dataset['phone'].is_unique)
dataset = dataset.drop(columns=['phone'])       # an identifier: no predictive meaning, hides duplicates
print('Duplicated rows:', dataset.duplicated().sum())
dataset = dataset.drop_duplicates().reset_index(drop=True)
print('Shape after removing duplicates:', dataset.shape)

# ---- 3.3 Outlier detection (IQR method + box plots) -----------------------------------
numeric_cols = ['account_length', 'vmail_messages', 'day_mins', 'day_calls', 'day_charge', 'eve_mins',
                'eve_calls', 'eve_charge', 'night_mins', 'night_calls', 'night_charge', 'intl_mins',
                'intl_calls', 'intl_charge', 'custserv_calls']
rows = []
for col in numeric_cols:
    q1, q3 = dataset[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (dataset[col] < lower) | (dataset[col] > upper)
    rows.append({'column': col, 'lower fence': round(lower, 1), 'upper fence': round(upper, 1),
                 'outliers': int(mask.sum()),
                 'churn rate of outliers': f"{(dataset.loc[mask, 'churn'] == 'Yes').mean():.0%}" if mask.any() else '-'})
print('\nOutliers per column (IQR rule):')
print(pd.DataFrame(rows).to_string(index=False))

fig, axes = plt.subplots(3, 5, figsize=(20, 9))
for ax, col in zip(axes.ravel(), numeric_cols):
    sns.boxplot(x=dataset['churn'], y=dataset[col], ax=ax, hue=dataset['churn'], legend=False,
                palette=['#4C72B0', '#DD8452'], fliersize=2)
    ax.set_title(col)
    ax.set_xlabel('')
plt.tight_layout()
finish_plot('outliers_boxplots')
# The flagged values are physically possible, not errors. The "outliers" of custserv_calls (4+ calls) have a churn
# rate of ~50 %: they are the strongest churn signal. Decision: DETECT AND KEEP them. Standardization (5.4) limits
# their effect on distance-based models; tree models are not affected by extreme values.

# ---- 3.4 Feature construction: total charge (Data Preprocessing II - Feature Engineering) ----
# Customers react to the WHOLE bill -> new attribute total_charge = day + evening + night + international charge.
# Row-by-row calculation, so it can be done before the split without leaking information.
dataset['total_charge'] = dataset[['day_charge', 'eve_charge', 'night_charge', 'intl_charge']].sum(axis=1)
numeric_cols.append('total_charge')
print('\nConstructed total_charge:')
print(dataset[['day_charge', 'eve_charge', 'night_charge', 'intl_charge', 'total_charge']].head())

# %% 4. C - Splitting the dataset into the Training set and Test set (80/20)
section('4. C - Train/Test split (80/20, stratified)')
# Split BEFORE every step that learns from data (feature selection, encoding, scaling, SMOTE):
# lecture Classification II - scaling parameters must be calculated on the training set only.
X = dataset.drop(columns=['churn'])   # independent variables
y = dataset['churn']                  # dependent variable
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
print('Training set:', X_train.shape, '  Test set:', X_test.shape)
print('Churn ratio  train: {:.3f}  test: {:.3f}'.format((y_train == 'Yes').mean(), (y_test == 'Yes').mean()))

# %% 5. B - Data preprocessing learned on the training set
section('5. B - Feature selection, encoding, scaling, imbalance')

# ---- 5.1 Feature selection step 1: redundant features (correlation, Data Preprocessing I) ----
usage_cols = ['day_mins', 'day_charge', 'eve_mins', 'eve_charge', 'night_mins', 'night_charge',
              'intl_mins', 'intl_charge']
plt.figure(figsize=(8, 6.5))
sns.heatmap(X_train[usage_cols].corr(), annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1)
plt.title('Correlation between minutes and charges (training set)')
finish_plot('minutes_vs_charges_correlation')
# Each charge = minutes x a fixed price (correlation 1.00) -> the 4 charge columns are redundant and dropped;
# their information is kept in total_charge.
redundant = ['day_charge', 'eve_charge', 'night_charge', 'intl_charge']
X_train = X_train.drop(columns=redundant)
X_test = X_test.drop(columns=redundant)
numeric_cols = [c for c in numeric_cols if c not in redundant]
categorical_cols = ['state', 'area_code', 'intl_plan', 'vmail_plan']
print('Dropped redundant charge columns:', redundant)

# ---- 5.2 Feature selection step 2: statistical tests (filter methods, Data Preprocessing III) ----
# categorical -> chi-square test of independence ; numeric -> ANOVA F-test ; drop if p-value > 0.05
rows = []
for col in categorical_cols:
    chi2, p, _, _ = chi2_contingency(pd.crosstab(X_train[col], y_train))
    rows.append({'feature': col, 'test': 'chi-square', 'statistic': chi2, 'p_value': p})
f_values, p_values = f_classif(X_train[numeric_cols], y_train)
for col, f, p in zip(numeric_cols, f_values, p_values):
    rows.append({'feature': col, 'test': 'ANOVA F', 'statistic': f, 'p_value': p})
selection = pd.DataFrame(rows).sort_values('p_value').reset_index(drop=True)
selection['keep'] = selection['p_value'] <= 0.05
print('\nFilter feature selection (training set):')
print(selection.to_string(formatters={'statistic': '{:.1f}'.format, 'p_value': '{:.2e}'.format}))
selection.to_csv(OUTPUT_DIR / 'feature_selection_tests.csv', index=False)

plot_df = selection.sort_values('p_value', ascending=False)
plt.figure(figsize=(10, 6))
plt.barh(plot_df['feature'], -np.log10(plot_df['p_value'].clip(lower=1e-300)),
         color=['#4C72B0' if k else '#C44E52' for k in plot_df['keep']])
plt.axvline(-np.log10(0.05), color='k', ls='--', label='p = 0.05')
plt.xscale('symlog')
plt.xlabel('-log10(p-value)   (bigger = stronger relation with churn)')
plt.title('Filter feature selection (red = dropped, p > 0.05)')
plt.legend()
finish_plot('feature_selection_tests')

dropped_by_filter = selection.loc[~selection['keep'], 'feature'].tolist()
print('\nDropped by the statistical filter:', dropped_by_filter)
numeric_cols = [c for c in numeric_cols if c not in dropped_by_filter]
categorical_cols = [c for c in categorical_cols if c not in dropped_by_filter]
# The number of calls, night_mins, account_length and area_code are not related to churn;
# the constructed total_charge is the strongest numeric feature.


# ---- 5.3 Feature selection step 3: wrapper check for state (cross-validation) ----
# state passes the chi-square test but has 51 categories -> 51 sparse one-hot columns with ~50 training customers
# each (curse of dimensionality, Classification II). Wrapper method (Data Preprocessing III): keep it only if a
# model really does better with it -> 5-fold CV accuracy of a Decision Tree with / without state (training set only).
def cv_accuracy(cat_cols, num_cols):
    pre = ColumnTransformer([('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore'), cat_cols)],
                            remainder='passthrough')
    pipe = ImbPipeline([('pre', pre), ('smote', SMOTE(random_state=RANDOM_STATE)),
                        ('model', DecisionTreeClassifier(criterion='entropy', max_depth=6, min_samples_leaf=20,
                                                         random_state=RANDOM_STATE))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_score(pipe, X_train[cat_cols + num_cols], y_train, cv=cv, scoring='accuracy').mean()


with_state = cv_accuracy(categorical_cols, numeric_cols)
without_state = cv_accuracy([c for c in categorical_cols if c != 'state'], numeric_cols)
print(f'\nCV accuracy with state   : {with_state:.4f}')
print(f'CV accuracy without state: {without_state:.4f}')
if without_state >= with_state:
    categorical_cols = [c for c in categorical_cols if c != 'state']
    print('-> state is dropped (the simpler model is at least as accurate)')
else:
    print('-> state is kept')

selected_features = categorical_cols + numeric_cols
X_train = X_train[selected_features]
X_test = X_test[selected_features]
print('Final features:', selected_features)

# ---- 5.4 Encoding + feature scaling ----------------------------------------------------
# intl_plan / vmail_plan (yes/no) -> OneHotEncoder(drop='if_binary') = one 0/1 column each (Lab 2&3)
# target churn -> LabelEncoder (No = 0, Yes = 1)
# StandardScaler -> mean 0, std 1, so KNN / SVM / Logistic Regression are not dominated by large numbers
ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(drop='if_binary'), categorical_cols)],
    remainder='passthrough')
X_train_enc = ct.fit_transform(X_train)
X_test_enc = ct.transform(X_test)
feature_names = [n.replace('encoder__', '').replace('remainder__', '') for n in ct.get_feature_names_out()]

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
print('\nClasses:', {cls: int(code) for cls, code in zip(le.classes_, le.transform(le.classes_))})

sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train_enc)
X_test_sc = sc.transform(X_test_enc)
print('Scaled training features (mean / std):')
print(pd.DataFrame(X_train_sc, columns=feature_names).describe().loc[['mean', 'std']].round(3))

# ---- 5.5 Handling the imbalanced classes (SMOTE, Lab 4) -------------------------------
# Synthetic churners between existing churners and their nearest neighbours. TRAINING set only:
# the test set keeps the real 14.5 % churn ratio, so the reported accuracy is accuracy on real customers.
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
        ax.text(i, v + 30, str(v), ha='center')
finish_plot('smote_balancing')

# %% 6. Training the classification models + C - cross-validation
section('6. Training the models + 5-fold stratified cross-validation')
# Logistic Regression and KNN (Lab 6), Decision Tree with entropy = information gain (ID3, Classification I),
# Naive Bayes (Classification I), SVM (Classification II), Random Forest (named in Lab 6) and Gradient Boosting:
# ensembles of decision trees (many trees vote / trees built one after another, each fixing the previous errors).
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'KNN (k=7)': KNeighborsClassifier(n_neighbors=7, metric='minkowski', p=2),
    'Decision Tree': DecisionTreeClassifier(criterion='entropy', max_depth=6, min_samples_leaf=20,
                                            random_state=RANDOM_STATE),
    'Naive Bayes': GaussianNB(),
    # CalibratedClassifierCV gives the SVM probabilities (needed for ROC-AUC); it replaces SVC(probability=True)
    'SVM (RBF)': CalibratedClassifierCV(SVC(kernel='rbf', random_state=RANDOM_STATE), ensemble=False),
    'Random Forest': RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                            random_state=RANDOM_STATE),
    'Gradient Boosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
}

# SMOTE runs INSIDE each fold so the validation fold never contains synthetic customers.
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

# Final model chosen by the CROSS-VALIDATED F1 (balance of recall and precision); the test set is not used for it.
best_name = cv_results['f1'].idxmax()
print('\nBest model by cross-validated F1:', best_name,
      f"(cross-validated accuracy {cv_results.loc[best_name, 'accuracy']:.3f})")

# Training every model on the whole balanced training set and predicting the test set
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
best_model = models[best_name]
y_pred_best = predictions[best_name]

# %% 7. F - Evaluation metrics on the Test set
section('7. F - Evaluation metrics on the Test set')
#  Accuracy  - share of correct predictions; compare with the 85.5 % "always No" baseline
#  Precision - of the customers flagged as "will churn", how many really churn
#  Recall    - of the customers who really churn, how many we catch
#  F1-Score  - harmonic mean of precision and recall (Lab 4, imbalanced data)
#  ROC-AUC   - how well churners are ranked above non-churners (0.5 random, 1 perfect)
baseline_accuracy = (y_test_enc == 0).mean()
report = results.copy()
report['>= 85 %'] = np.where(report['Accuracy'] >= TARGET_ACCURACY, 'yes', 'NO')
print(report.round(3).to_string())
results.to_csv(OUTPUT_DIR / 'test_metrics.csv')

print(f'\nTarget accuracy                          : {TARGET_ACCURACY:.1%}')
print(f'"Always No" baseline accuracy (test set) : {baseline_accuracy:.1%}  (recall = 0, F1 = 0)')
print(f'{best_name} accuracy (test set)   : {results.loc[best_name, "Accuracy"]:.1%}')
print(f'Models with accuracy >= {TARGET_ACCURACY:.0%}: {(results["Accuracy"] >= TARGET_ACCURACY).sum()} of {len(results)}')
print()
print(classification_report(y_test_enc, y_pred_best, target_names=le.classes_, digits=3))
# Tree models (Decision Tree, Random Forest, Gradient Boosting) clearly beat the 85 % target and the 85.5 % baseline
# AND catch most churners. Churn here depends on thresholds and combinations ("bill above $70", "4+ service calls",
# "international plan AND many international minutes"): trees capture them, a linear model (one straight boundary)
# or Naive Bayes (features treated as independent) cannot.

ax = results.plot(kind='bar', figsize=(15, 5), rot=0, colormap='tab10')
ax.axhline(TARGET_ACCURACY, color='red', ls='--', lw=1.5, label='85 % accuracy target')
ax.axhline(baseline_accuracy, color='gray', ls=':', lw=1.5, label='"always No" baseline accuracy')
plt.title('Test-set metrics of all models')
plt.ylim(0, 1.05)
plt.legend(loc='lower right', ncol=4, fontsize=9)
finish_plot('test_metrics')

# Confusion matrices (Lab 6 style)
fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
for ax, (name, y_pred) in zip(axes.ravel(), predictions.items()):
    cm = confusion_matrix(y_test_enc, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_)
    ax.set_title(f'{name}\naccuracy {accuracy_score(y_test_enc, y_pred):.1%}')
    ax.set_xlabel('Predicted Values')
    ax.set_ylabel('Actual Values')
axes.ravel()[-1].axis('off')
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
plt.legend(loc='lower right', fontsize=9)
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

if hasattr(best_model, 'feature_importances_'):
    imp = pd.Series(best_model.feature_importances_, index=feature_names).sort_values()
    plt.figure(figsize=(8, 4.5))
    plt.barh(imp.index, imp.values, color='#4C72B0')
    plt.title(f'Feature importances - {best_name}')
    finish_plot('feature_importances')
    print('\nFeature importances of the best model:')
    print(imp.sort_values(ascending=False).round(3).to_string())

# %% 9. D - Predicting the output of new values
section('9. D - Predicting new customers')
# Three new customers; total_charge is built the same way, then the same features, encoder and scaler are reused.
new_customers = pd.DataFrame([
    # 1) heavy day user with a high bill and 4 complaints to customer service -> high-risk profile
    {'state': 'NY', 'account_length': 120, 'area_code': 415, 'intl_plan': 'no', 'vmail_plan': 'no',
     'vmail_messages': 0, 'day_mins': 290.0, 'day_calls': 110, 'day_charge': 49.30, 'eve_mins': 220.0,
     'eve_calls': 100, 'eve_charge': 18.70, 'night_mins': 210.0, 'night_calls': 95, 'night_charge': 9.45,
     'intl_mins': 10.0, 'intl_calls': 4, 'intl_charge': 2.70, 'custserv_calls': 4},
    # 2) average user with a voice-mail plan and one support call -> low-risk profile
    {'state': 'TX', 'account_length': 90, 'area_code': 408, 'intl_plan': 'no', 'vmail_plan': 'yes',
     'vmail_messages': 25, 'day_mins': 170.0, 'day_calls': 100, 'day_charge': 28.90, 'eve_mins': 190.0,
     'eve_calls': 100, 'eve_charge': 16.15, 'night_mins': 200.0, 'night_calls': 100, 'night_charge': 9.00,
     'intl_mins': 9.0, 'intl_calls': 4, 'intl_charge': 2.43, 'custserv_calls': 1},
    # 3) international plan with many international minutes but only 2 international calls
    {'state': 'CA', 'account_length': 75, 'area_code': 510, 'intl_plan': 'yes', 'vmail_plan': 'no',
     'vmail_messages': 0, 'day_mins': 180.0, 'day_calls': 95, 'day_charge': 30.60, 'eve_mins': 200.0,
     'eve_calls': 105, 'eve_charge': 17.00, 'night_mins': 190.0, 'night_calls': 98, 'night_charge': 8.55,
     'intl_mins': 15.5, 'intl_calls': 2, 'intl_charge': 4.19, 'custserv_calls': 1},
])


def prepare(raw):
    """Apply the exact preprocessing of the training set to raw customer rows."""
    df = raw.copy()
    df['total_charge'] = df[['day_charge', 'eve_charge', 'night_charge', 'intl_charge']].sum(axis=1)
    df = df[selected_features]               # same selected features
    return sc.transform(ct.transform(df))    # same encoder, same scaler


new_X = prepare(new_customers)
output = new_customers[['intl_plan', 'vmail_plan', 'day_mins', 'intl_mins', 'intl_calls', 'custserv_calls']].copy()
output['total_charge'] = new_customers[['day_charge', 'eve_charge', 'night_charge', 'intl_charge']].sum(axis=1)
output['Predicted Churn'] = le.inverse_transform(best_model.predict(new_X))
output['Churn probability'] = best_model.predict_proba(new_X)[:, 1].round(3)
print('Model used:', best_name)
print(output.to_string(index=False))

# %% 10. Conclusion
section('10. Conclusion')
best = results.loc[best_name]
print(f"""* Preprocessing: no missing values; phone (an ID) dropped; no duplicates; outliers detected with the IQR rule
  and kept on purpose (4+ customer-service calls = strongest churn signal); total_charge constructed;
  redundant charge columns removed (correlation 1.00); chi-square / ANOVA filter dropped {dropped_by_filter};
  wrapper check on state; binary encoding, label encoding, standardization, SMOTE on the training set only.
* Best model (chosen by cross-validated F1): {best_name}
    test accuracy  = {best['Accuracy']:.1%}   (target {TARGET_ACCURACY:.0%}, "always No" baseline {baseline_accuracy:.1%})
    precision      = {best['Precision']:.1%}
    recall         = {best['Recall']:.1%}   (share of real churners caught)
    F1-Score       = {best['F1-Score']:.3f}
    ROC-AUC        = {best['ROC-AUC']:.3f}
* Models that reach the 85 % target on the test set: {', '.join(results.index[results['Accuracy'] >= TARGET_ACCURACY])}
* Figures and CSV results saved in: {OUTPUT_DIR}""")

# %% 11. Appendix - Why not the IBM Telco Customer Churn dataset?
section('11. Appendix - why not the IBM Telco dataset')
# With the same honest method (80/20 split, test set never used for training) the best models on IBM Telco
# (7,043 customers) stop at about 80 % accuracy, below the required 85 %. The only ways to push it higher are
# invalid (evaluating on oversampled test data, leaking test data into training).
if TELCO_FILE.exists():
    telco = pd.read_csv(TELCO_FILE)
    telco['TotalCharges'] = pd.to_numeric(telco['TotalCharges'], errors='coerce').fillna(0)
    telco = telco.drop(columns='customerID').drop_duplicates()
    tX, ty = telco.drop(columns='Churn'), (telco['Churn'] == 'Yes').astype(int)
    t_cat = [c for c in tX.columns if c not in ('tenure', 'MonthlyCharges', 'TotalCharges')]
    tX_tr, tX_te, ty_tr, ty_te = train_test_split(tX, ty, test_size=0.2, random_state=RANDOM_STATE, stratify=ty)
    for name, model in {'Logistic Regression': LogisticRegression(max_iter=2000),
                        'Random Forest': RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                                                random_state=RANDOM_STATE),
                        'Gradient Boosting': GradientBoostingClassifier(random_state=RANDOM_STATE)}.items():
        pipe = ImbPipeline([('pre', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), t_cat)],
                                                      remainder='passthrough')),
                            ('sc', StandardScaler(with_mean=False)), ('model', model)])
        pipe.fit(tX_tr, ty_tr)
        print(f'IBM Telco, {name:20s} test accuracy: {accuracy_score(ty_te, pipe.predict(tX_te)):.1%}')
else:
    print('data/telco_customer_churn.csv not found - appendix skipped')

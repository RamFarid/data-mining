# -*- coding: utf-8 -*-
"""
Task 1 - Regression: Used Car Price Prediction
==============================================

Goal    : estimate the resale price (selling_price, Indian Rupees) of a used car.
Dataset : CarDekho Vehicle Dataset - "Car details v3" (8,128 cars, Kaggle), file data/car_details_v3.csv

Requirements of DM Tasks.pdf covered by this script:
    A. Own dataset ............................ section 1
    B. Preprocessing .......................... sections 3 and 5
    C. Train/Test split 80/20 + cross-validation sections 4 and 6
    D. Predict new values ..................... section 9
    E. Predicted vs. actual visualization ..... section 8
    F. MSE / RMSE and R2 ...................... section 7
    G. Supporting visualizations .............. sections 2, 3, 5, 7, 8

Run it from any folder:      python 1_regression_car_price.py
Without plot windows:        python 1_regression_car_price.py --no-show
In Spyder you can run it whole (F5) or cell by cell (# %% cells, Ctrl+Enter).
Every figure is saved to outputs/regression/ and the metrics to CSV files there.
"""

# %% 0. Importing the libraries
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ----- settings -------------------------------------------------------------
try:
    BASE_DIR = Path(__file__).resolve().parent      # folder of this script
except NameError:                                   # running single cells in Spyder
    BASE_DIR = Path.cwd()
DATA_FILE = BASE_DIR / 'data' / 'car_details_v3.csv'
OUTPUT_DIR = BASE_DIR / 'outputs' / 'regression'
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

# Columns: name, year, selling_price (TARGET), km_driven, fuel, seller_type, transmission, owner,
# mileage ("23.4 kmpl"), engine ("1248 CC"), max_power ("74 bhp"), torque ("190Nm@ 2000rpm"), seats.
# mileage / engine / max_power / torque are numbers stored as TEXT WITH UNITS -> cleaned in section 3.

# %% 2. G - Exploring the data (visualizations)
section('2. G - Exploring the data')
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(dataset['selling_price'] / 1e5, bins=60, ax=axes[0], color='#4C72B0')
axes[0].set_title('Selling price (lakh = 100,000 rupees)')
axes[0].set_xlabel('selling price (lakh)')
sns.histplot(np.log1p(dataset['selling_price']), bins=60, ax=axes[1], color='#DD8452')
axes[1].set_title('log(1 + selling price)')
finish_plot('price_distribution')
print('Skewness of price: {:.2f}   skewness of log(price): {:.2f}'.format(
    dataset['selling_price'].skew(), np.log1p(dataset['selling_price']).skew()))
# The price is strongly right-skewed (few luxury cars). A log transformation (lecture Data Preprocessing II,
# "Mathematical Transformation") makes it almost symmetric -> used for the target in section 5.

fig, axes = plt.subplots(1, 3, figsize=(17, 4))
sns.boxplot(data=dataset, x='fuel', y='selling_price', ax=axes[0])
sns.boxplot(data=dataset, x='transmission', y='selling_price', ax=axes[1])
sns.boxplot(data=dataset, x='seller_type', y='selling_price', ax=axes[2])
for ax, title in zip(axes, ['fuel type', 'transmission', 'seller type']):
    ax.set_yscale('log')
    ax.set_ylabel('selling price (log scale)')
    ax.set_title(f'Price by {title}')
plt.tight_layout()
finish_plot('price_by_category')

plt.figure(figsize=(12, 4))
sns.boxplot(data=dataset, x='year', y='selling_price', color='#8FB0D9', fliersize=2)
plt.yscale('log')
plt.xticks(rotation=90)
plt.title('Selling price by manufacturing year (newer cars are worth more)')
finish_plot('price_by_year')

# %% 3. B - Data preprocessing (cleaning)
section('3. B - Data preprocessing (cleaning)')

# ---- 3.1 Removing duplicates -------------------------------------------------
print('Duplicated rows:', dataset.duplicated().sum())
dataset = dataset.drop_duplicates().reset_index(drop=True)
print('Shape after removing duplicates:', dataset.shape)
# Duplicated listings would get double weight, and a copy in both train and test would inflate the test score.


# ---- 3.2 Converting text columns with units into numbers (feature engineering) ---
def first_number(series):
    """Extract the first number from text such as '23.4 kmpl', '1248 CC' or '74 bhp'."""
    return pd.to_numeric(series.astype(str).str.extract(r'(\d+\.?\d*)')[0], errors='coerce')


dataset['mileage'] = first_number(dataset['mileage'])      # kmpl (km/kg for CNG/LPG cars)
dataset['engine'] = first_number(dataset['engine'])        # CC
dataset['max_power'] = first_number(dataset['max_power'])  # bhp
dataset['mileage'] = dataset['mileage'].replace(0, np.nan)  # a mileage of 0 is impossible -> missing

dataset['brand'] = dataset['name'].str.split().str[0]      # brand = first word of the name
REFERENCE_YEAR = dataset['year'].max() + 1                 # data collected in 2020
dataset['car_age'] = REFERENCE_YEAR - dataset['year']

# torque has many inconsistent formats and repeats engine/max_power; name is replaced by brand, year by car_age
dataset = dataset.drop(columns=['torque', 'name', 'year'])
print('\nAfter converting the text columns:')
print(dataset.head())

# ---- 3.3 Detecting missing values ----------------------------------------------
missing = dataset.isnull().sum()
missing = missing[missing > 0]
print('\nMissing values per column:')
print(missing)
plt.figure(figsize=(7, 3))
plt.bar(missing.index, missing.values, color='#C44E52')
plt.title('Missing values per column')
finish_plot('missing_values')
# ~3 % of the cars have no technical details. They are IMPUTED (Lab 2&3, SimpleImputer) inside the
# preprocessing of section 5: median for numeric columns, most frequent value for seats.
# The imputer is fitted on the training set only.


# ---- 3.4 Outlier detection (IQR method + box plots) -----------------------------
def iqr_bounds(series, k=1.5):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


check_cols = ['selling_price', 'km_driven', 'mileage', 'engine', 'max_power', 'car_age']
rows = []
for col in check_cols:
    lo, hi = iqr_bounds(dataset[col].dropna())
    lo3, hi3 = iqr_bounds(dataset[col].dropna(), k=3)
    rows.append({'column': col,
                 'outliers (1.5 IQR)': ((dataset[col] < lo) | (dataset[col] > hi)).sum(),
                 'extreme outliers (3 IQR)': ((dataset[col] < lo3) | (dataset[col] > hi3)).sum(),
                 'max': dataset[col].max()})
print('\nOutliers per column:')
print(pd.DataFrame(rows).to_string(index=False))

fig, axes = plt.subplots(1, 6, figsize=(20, 3.5))
for ax, col in zip(axes, check_cols):
    sns.boxplot(y=dataset[col], ax=ax, color='#8FB0D9', fliersize=2)
    ax.set_title(col)
plt.tight_layout()
finish_plot('outliers_boxplots')

# Decisions:
#  * selling_price: high prices are real luxury cars -> keep them, log-transform the target instead.
#  * km_driven: values like 1,500,000 km are not realistic -> remove the extreme outliers (> Q3 + 3*IQR).
#  * other columns: genuine cars (big SUV engines, old cars) -> keep.
_, km_upper = iqr_bounds(dataset['km_driven'], k=3)
n_before = len(dataset)
dataset = dataset[dataset['km_driven'] <= km_upper].reset_index(drop=True)
print(f'\nkm_driven upper fence (3 IQR): {km_upper:,.0f} km')
print(f'Removed {n_before - len(dataset)} extreme km_driven outliers -> {len(dataset)} cars remain')

# %% 4. C - Splitting the dataset into the Training set and Test set (80/20)
section('4. C - Train/Test split (80/20)')
# Split BEFORE fitting the imputer, encoder and scaler: they must learn from the training set only
# (lecture Classification II: scaling parameters are calculated on the training set only).
X = dataset.drop(columns=['selling_price'])   # independent variables
y = dataset['selling_price']                  # dependent variable

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
print('Training set:', X_train.shape, '  Test set:', X_test.shape)

# %% 5. B - Data preprocessing learned on the training set
section('5. B - Feature selection, encoding, imputation, scaling')

# ---- 5.1 Feature selection: correlation + mutual information (filter methods, Data Preprocessing III) ---
numeric_cols = ['km_driven', 'mileage', 'engine', 'max_power', 'seats', 'car_age']
nominal_cols = ['fuel', 'seller_type', 'transmission', 'brand']
ordinal_cols = ['owner']

train_view = X_train.copy()
train_view['log_price'] = np.log1p(y_train)
plt.figure(figsize=(8, 6))
sns.heatmap(train_view[numeric_cols + ['log_price']].corr(), annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1)
plt.title('Correlation matrix (training set)')
finish_plot('correlation_matrix')

mi_X = X_train[numeric_cols + nominal_cols + ordinal_cols].copy()
for col in nominal_cols + ordinal_cols:
    mi_X[col] = mi_X[col].astype('category').cat.codes      # integer codes, for scoring only
mi_X[numeric_cols] = mi_X[numeric_cols].fillna(mi_X[numeric_cols].median())
discrete = [col in nominal_cols + ordinal_cols for col in mi_X.columns]
mi = pd.Series(mutual_info_regression(mi_X, np.log1p(y_train), discrete_features=discrete,
                                      random_state=RANDOM_STATE), index=mi_X.columns).sort_values()
plt.figure(figsize=(8, 4.5))
plt.barh(mi.index, mi.values, color=['#C44E52' if v < 0.02 else '#4C72B0' for v in mi.values])
plt.axvline(0.02, color='k', ls='--', lw=1)
plt.title('Mutual information with log(price)  (red = below 0.02, dropped)')
finish_plot('mutual_information')
print('Mutual information with log(price):')
print(mi.sort_values(ascending=False).round(3).to_string())

dropped_features = mi[mi < 0.02].index.tolist()
print('\nDropped features (mutual information < 0.02):', dropped_features)
numeric_cols = [c for c in numeric_cols if c not in dropped_features]
nominal_cols = [c for c in nominal_cols if c not in dropped_features]
ordinal_cols = [c for c in ordinal_cols if c not in dropped_features]
selected_features = numeric_cols + nominal_cols + ordinal_cols
print('Selected features:', selected_features)
# All remaining features pass the filter; the useless/redundant columns (torque, name, year) were already
# removed in section 3.2. max_power and engine are correlated (~0.7) but each adds information -> both kept.

# ---- 5.2 Encoding + 5.3 missing values + scaling ---------------------------------
#  * nominal (fuel, seller_type, transmission, brand) -> One-Hot Encoding (dummy variables);
#    brands with < 10 cars are grouped as "infrequent" (also handles unknown brands at prediction time)
#  * ordinal (owner) -> ordinal / label encoding: Test Drive Car=0, First=1, ..., Fourth & Above=4
#  * numeric -> SimpleImputer(median) + StandardScaler ; seats -> SimpleImputer(most_frequent) + StandardScaler
owner_order = {'Test Drive Car': 0, 'First Owner': 1, 'Second Owner': 2,
               'Third Owner': 3, 'Fourth & Above Owner': 4}


def encode_owner(df):
    df = df.copy()
    if 'owner' in df.columns:
        df['owner'] = df['owner'].map(owner_order)
    return df


numeric_pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')),
                             ('scaler', StandardScaler())])
seats_pipeline = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                           ('scaler', StandardScaler())])
transformers = [
    ('num', numeric_pipeline, [c for c in numeric_cols if c != 'seats'] + ordinal_cols),
    ('nominal', OneHotEncoder(min_frequency=10, handle_unknown='infrequent_if_exist',
                              sparse_output=False), nominal_cols),
]
if 'seats' in numeric_cols:
    transformers.insert(1, ('seats', seats_pipeline, ['seats']))
preprocessor = ColumnTransformer(transformers)

X_train_prep = preprocessor.fit_transform(encode_owner(X_train[selected_features]))  # fit on training set
X_test_prep = preprocessor.transform(encode_owner(X_test[selected_features]))        # apply to test set
feature_names = [n.split('__', 1)[1] for n in preprocessor.get_feature_names_out()]
print('\nNumber of columns after encoding:', len(feature_names))
print('Missing values left in training set:', int(np.isnan(X_train_prep).sum()))
print(pd.DataFrame(X_train_prep, columns=feature_names).iloc[:5, :10].round(3))

# ---- 5.4 Transforming the dependent variable (log) ---------------------------------
# The models learn log(1 + price); predictions are converted back with exp(x) - 1.
# All metrics in section 7 are computed in rupees.
y_train_log = np.log1p(y_train)

# ---- 5.5 Imbalance ---------------------------------------------------------------
# Imbalance (Lab 4) is a CLASSIFICATION problem (rare classes). Regression has no classes, so SMOTE does
# not apply; the regression equivalent (a skewed target) is handled by the log transformation above.

# %% 6. Training the regression models + C - cross-validation
section('6. Training the models + 5-fold cross-validation')
# The regression models listed in Lab 5
models = {
    'Multiple Linear Regression': LinearRegression(),
    'Polynomial Regression (deg 2)': Pipeline([('poly', PolynomialFeatures(degree=2, include_bias=False)),
                                               ('lr', LinearRegression())]),
    'SVR (RBF)': SVR(kernel='rbf', C=10, epsilon=0.05),
    'Decision Tree': DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=RANDOM_STATE),
    'Random Forest': RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                           random_state=RANDOM_STATE),
}

cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rows = []
for name, model in models.items():
    scores = cross_validate(model, X_train_prep, y_train_log, cv=cv,
                            scoring=['r2', 'neg_root_mean_squared_error'])
    cv_rows.append({'Model': name, 'CV R2 (log price)': scores['test_r2'].mean(),
                    'CV R2 std': scores['test_r2'].std(),
                    'CV RMSE (log price)': -scores['test_neg_root_mean_squared_error'].mean()})
cv_results = pd.DataFrame(cv_rows).set_index('Model')
print(cv_results.round(4))
cv_results.to_csv(OUTPUT_DIR / 'cross_validation_results.csv')

# Training each model on the whole training set and predicting the test set (back in rupees)
results, predictions = [], {}
for name, model in models.items():
    model.fit(X_train_prep, y_train_log)
    y_pred = np.expm1(model.predict(X_test_prep))
    predictions[name] = y_pred
    mse = mean_squared_error(y_test, y_pred)
    results.append({'Model': name, 'MSE': mse, 'RMSE': np.sqrt(mse),
                    'MAE': mean_absolute_error(y_test, y_pred), 'R2 Score': r2_score(y_test, y_pred),
                    'R2 (log price)': r2_score(np.log1p(y_test), np.log1p(y_pred))})
results = pd.DataFrame(results).set_index('Model')

# %% 7. F - Evaluation metrics on the Test set
section('7. F - Evaluation metrics on the Test set')
#  MSE  - mean of squared errors (rupees^2), punishes big errors
#  RMSE - square root of MSE, in rupees: typical size of an error
#  MAE  - mean absolute error in rupees (extra, easy to read)
#  R2   - share of the price variation explained by the model (1 = perfect, 0 = predicting the mean)
#  R2 (log price) - same score on the log scale the models were trained on (relative / percentage errors)
print(results.to_string(formatters={'MSE': '{:.3e}'.format, 'RMSE': '{:,.0f}'.format,
                                    'MAE': '{:,.0f}'.format, 'R2 Score': '{:.4f}'.format,
                                    'R2 (log price)': '{:.4f}'.format}))
results.to_csv(OUTPUT_DIR / 'test_metrics.csv')

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
results['R2 Score'].sort_values().plot(kind='barh', ax=axes[0], color='#4C72B0')
axes[0].set_title('R2 Score on the Test set (higher is better)')
axes[0].set_xlim(0, 1)
for i, v in enumerate(results['R2 Score'].sort_values()):
    axes[0].text(v + 0.01, i, f'{v:.3f}', va='center')
(results['RMSE'] / 1e5).sort_values(ascending=False).plot(kind='barh', ax=axes[1], color='#DD8452')
axes[1].set_title('RMSE on the Test set in lakh rupees (lower is better)')
plt.subplots_adjust(wspace=0.7)
finish_plot('test_metrics')

# Why do R2 in rupees and R2 on the log scale disagree? The rupee MSE is dominated by a handful of very
# expensive cars (one 10,000,000-rupee car outweighs hundreds of ordinary ones) and every model
# under-predicts them because they are rare in the training data.
print('\nLargest 3 errors of each model (actual -> predicted, lakh) and R2 without those 3 cars:')
for name, y_pred in predictions.items():
    err = np.abs(y_test.values - y_pred)
    top3 = np.argsort(-err)[:3]
    keep = np.setdiff1d(np.arange(len(err)), top3)
    worst = ', '.join(f'{y_test.values[i] / 1e5:.0f} -> {y_pred[i] / 1e5:.0f}' for i in top3)
    print(f'  {name:30s} {worst:32s} R2 = {r2_score(y_test.values[keep], y_pred[keep]):.4f}')

# The final model is chosen by CROSS-VALIDATION, not by the test set (the test set is only for the final
# evaluation; choosing on it would tune the choice to these particular cars).
best_name = cv_results['CV R2 (log price)'].idxmax()
best_model = models[best_name]
y_pred_best = predictions[best_name]
print('\nBest model by cross-validation:', best_name)
print(f"Test set:  R2 = {results.loc[best_name, 'R2 Score']:.4f}   "
      f"R2 (log price) = {results.loc[best_name, 'R2 (log price)']:.4f}   "
      f"RMSE = {results.loc[best_name, 'RMSE']:,.0f}   MAE = {results.loc[best_name, 'MAE']:,.0f}")

# %% 8. E - Visualizing the results: predicted vs. actual
section('8. E - Predicted vs. actual')
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
for ax, name in zip(axes, ['Multiple Linear Regression', best_name]):
    ax.scatter(y_test / 1e5, predictions[name] / 1e5, s=10, alpha=0.5, color='#4C72B0')
    lim = [0.2, max(y_test.max(), predictions[name].max()) / 1e5 * 1.3]
    ax.plot(lim, lim, 'r--', label='perfect prediction (predicted = actual)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel('Actual price (lakh, log scale)')
    ax.set_ylabel('Predicted price (lakh, log scale)')
    ax.set_title(f'{name}\nR2 = {r2_score(y_test, predictions[name]):.3f}   '
                 f'R2 (log) = {r2_score(np.log1p(y_test), np.log1p(predictions[name])):.3f}')
    ax.legend(loc='upper left')
plt.tight_layout()
finish_plot('predicted_vs_actual_scatter')

residuals = y_test - y_pred_best
pct_error = residuals.abs() / y_test * 100
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
axes[0].scatter(y_pred_best / 1e5, residuals / 1e5, s=10, alpha=0.5, color='#55A868')
axes[0].axhline(0, color='r', ls='--')
axes[0].set_xlabel('Predicted price (lakh)')
axes[0].set_ylabel('Residual = actual - predicted (lakh)')
axes[0].set_title(f'Residual plot - {best_name}')
sns.histplot(pct_error.clip(upper=100), bins=50, ax=axes[1], color='#8172B2')
axes[1].set_xlabel('Absolute error as % of the actual price (clipped at 100 %)')
axes[1].set_title(f'Half of the test cars are within {pct_error.median():.1f} % of their real price')
plt.tight_layout()
finish_plot('residuals')
print(f'Median absolute percentage error: {pct_error.median():.1f} %')

# Actual vs. predicted for the first 25 test cars (Lab 5 "Actual VS. prediction")
n = 25
comparison = pd.DataFrame({'Actual price': y_test.values[:n],
                           'Predicted price': y_pred_best[:n].round(-3)})
comparison['Error'] = comparison['Actual price'] - comparison['Predicted price']
ax = (comparison[['Actual price', 'Predicted price']] / 1e5).plot(
    kind='bar', figsize=(15, 4.5), color=['#4C72B0', '#DD8452'], rot=0)
ax.set_xlabel('Test car #')
ax.set_ylabel('lakh rupees')
ax.set_title(f'Actual vs. predicted price for {n} test cars - {best_name}')
finish_plot('actual_vs_predicted_bars')
print('\nActual vs. predicted (first 10 test cars):')
print(comparison.head(10).to_string(formatters={c: '{:,.0f}'.format for c in comparison.columns}))
pd.DataFrame({'actual': y_test.values, 'predicted': y_pred_best.round(0)}).to_csv(
    OUTPUT_DIR / 'test_predictions.csv', index=False)

if hasattr(best_model, 'feature_importances_'):
    imp = pd.Series(best_model.feature_importances_, index=feature_names).sort_values().tail(15)
    plt.figure(figsize=(8, 5))
    plt.barh(imp.index, imp.values, color='#4C72B0')
    plt.title(f'Top 15 feature importances - {best_name}')
    finish_plot('feature_importances')

# %% 9. D - Predicting the output of new values
section('9. D - Predicting new cars')
# Three cars not in the dataset; they go through the same cleaning and the SAME fitted preprocessor.
new_cars = pd.DataFrame([
    {'name': 'Maruti Swift VXI', 'year': 2017, 'km_driven': 45000, 'fuel': 'Petrol',
     'seller_type': 'Individual', 'transmission': 'Manual', 'owner': 'First Owner',
     'mileage': '21.21 kmpl', 'engine': '1197 CC', 'max_power': '81.80 bhp', 'seats': 5},
    {'name': 'Toyota Fortuner 2.8 4WD AT', 'year': 2019, 'km_driven': 30000, 'fuel': 'Diesel',
     'seller_type': 'Dealer', 'transmission': 'Automatic', 'owner': 'First Owner',
     'mileage': '12.9 kmpl', 'engine': '2755 CC', 'max_power': '174.5 bhp', 'seats': 7},
    {'name': 'Hyundai i10 Magna', 'year': 2010, 'km_driven': 120000, 'fuel': 'Petrol',
     'seller_type': 'Individual', 'transmission': 'Manual', 'owner': 'Second Owner',
     'mileage': '19.81 kmpl', 'engine': '1086 CC', 'max_power': None, 'seats': 5},  # missing max_power on purpose
])


def prepare(raw):
    """Apply the cleaning of section 3 and the fitted preprocessing of section 5 to raw car rows."""
    df = raw.copy()
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = first_number(df[col])
    df['mileage'] = df['mileage'].replace(0, np.nan)
    df['brand'] = df['name'].str.split().str[0]
    df['car_age'] = REFERENCE_YEAR - df['year']
    return preprocessor.transform(encode_owner(df[selected_features]))


new_pred = np.expm1(best_model.predict(prepare(new_cars)))
output = new_cars[['name', 'year', 'km_driven', 'fuel', 'transmission', 'owner']].copy()
output['Predicted price'] = new_pred.round(-3)
print('Model used:', best_name)
print(output.to_string(index=False, formatters={'Predicted price': '{:,.0f}'.format,
                                                'km_driven': '{:,}'.format}))

# %% 10. Conclusion
section('10. Conclusion')
print(f"""* Cleaning: duplicates removed, text columns with units converted to numbers, unrealistic km_driven
  values removed (IQR), missing technical values imputed (median / most frequent).
* Encoding: one-hot for nominal features, ordinal encoding for owner, standardization, log-transformed price.
* {best_name} has the best cross-validation score: test R2 (log price) = {results.loc[best_name, 'R2 (log price)']:.3f},
  MAE = {results.loc[best_name, 'MAE']:,.0f} rupees, median error {pct_error.median():.1f} % of the real price.
* Multiple Linear Regression (Lab 5) is a strong baseline: R2 in rupees = {results.loc['Multiple Linear Regression', 'R2 Score']:.3f}.
  Rupee-scale MSE/R2 are very sensitive to a few luxury cars, so several metrics are reported.
* Figures and CSV results saved in: {OUTPUT_DIR}""")

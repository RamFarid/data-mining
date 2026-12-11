# -*- coding: utf-8 -*-
"""
Task 3 - Association Rules: Movie Recommendation Patterns
=========================================================

Goal    : find movies that are commonly watched together and use the rules to recommend movies.
Dataset : MovieLens Latest Small (GroupLens Research): 100,836 ratings by 610 users on 9,742 movies,
          files data/ml-latest-small/ratings.csv and movies.csv.
          A rating means the user WATCHED the movie -> each user's movies = one transaction (basket),
          each movie = one item.

Requirements of DM Tasks.pdf covered by this script:
    A. Own dataset ............................ section 1
    B. Preprocessing .......................... section 3
    C. Train/Test split 80/20 (by users) ...... section 4
    D. Predict new values (recommendations) ... section 8
    E. Predicted vs. actual visualization ..... section 7
    F. Support, Confidence, Lift .............. sections 5 and 6
    G. Supporting visualizations .............. sections 2, 3, 6, 7

Modelling follows Lab 8: Apriori from the apyori library (pip install apyori), transactions as a list of
lists of strings, rules sorted by lift.

Run it from any folder:      python 3_association_rules_movies.py
Without plot windows:        python 3_association_rules_movies.py --no-show
In Spyder you can run it whole (F5) or cell by cell (# %% cells, Ctrl+Enter).
Every figure is saved to outputs/association_rules/ and the rules to CSV files there.
"""

# %% 0. Importing the libraries
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from apyori import apriori

# ----- settings -------------------------------------------------------------
try:
    BASE_DIR = Path(__file__).resolve().parent      # folder of this script
except NameError:                                   # running single cells in Spyder
    BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / 'data' / 'ml-latest-small'
OUTPUT_DIR = BASE_DIR / 'outputs' / 'association_rules'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SHOW_PLOTS = '--no-show' not in sys.argv
RANDOM_STATE = 0
try:
    sys.stdout.reconfigure(encoding='utf-8')        # movie titles may contain non-English characters
except (AttributeError, ValueError):                # e.g. Spyder/IPython console: already Unicode
    pass

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 30)
pd.set_option('display.width', 200)
pd.set_option('display.max_colwidth', 70)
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
ratings = pd.read_csv(DATA_DIR / 'ratings.csv')
movies = pd.read_csv(DATA_DIR / 'movies.csv')
print('ratings:', ratings.shape, '  movies:', movies.shape)
print('users:', ratings['userId'].nunique(), '  rated movies:', ratings['movieId'].nunique())
print(ratings.head())
print(movies.head())

# %% 2. G - Exploring the data (visualizations)
section('2. G - Exploring the data')
watched_per_user = ratings.groupby('userId').size()
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.countplot(x=ratings['rating'], ax=axes[0], color='#4C72B0')
axes[0].set_title('Distribution of ratings')
sns.histplot(watched_per_user, bins=60, ax=axes[1], color='#DD8452')
axes[1].set_title('Number of movies watched per user (basket size)')
axes[1].set_xlabel('movies watched')
finish_plot('ratings_and_basket_size')
print('Movies watched per user:')
print(watched_per_user.describe().round(1).to_string())

top_watched = ratings.merge(movies, on='movieId')['title'].value_counts().head(20)
plt.figure(figsize=(10, 6))
plt.barh(top_watched.index[::-1], top_watched.values[::-1] / ratings['userId'].nunique(), color='#4C72B0')
plt.title('20 most watched movies (share of users who watched each = support)')
plt.xlabel('support')
finish_plot('most_watched_movies')

genres = movies['genres'].str.split('|').explode().value_counts()
plt.figure(figsize=(10, 4))
plt.bar(genres.index, genres.values, color='#55A868')
plt.xticks(rotation=60, ha='right')
plt.title('Number of movies per genre')
finish_plot('genres')

# %% 3. B - Data preprocessing
section('3. B - Data preprocessing')

# ---- 3.1 Missing values ----------------------------------------------------------
print('Missing values in ratings:', ratings.isnull().sum().sum())
print('Missing values in movies :', movies.isnull().sum().sum())
print('Ratings whose movieId is not in movies.csv:', (~ratings['movieId'].isin(movies['movieId'])).sum())
# -> nothing to impute or drop

# ---- 3.2 Removing duplicates ------------------------------------------------------
print('\nDuplicated (user, movie) ratings:', ratings.duplicated(['userId', 'movieId']).sum())
print('Movies listed twice under the same title:', movies['title'].duplicated().sum())
print(movies[movies['title'].duplicated(keep=False)].sort_values('title').to_string(index=False))
# Five movies are stored twice with two movieIds (duplicated records, Data Preprocessing I). Keeping both IDs
# would split one movie into two items and divide its support -> map each duplicate ID to the first ID of the
# same title, then remove the duplicate (user, movie) pairs this creates.
first_id = movies.groupby('title')['movieId'].transform('min')
id_map = dict(zip(movies['movieId'], first_id))
ratings['movieId'] = ratings['movieId'].map(id_map)
movies = movies[movies['movieId'] == first_id].reset_index(drop=True)
before = len(ratings)
ratings = ratings.drop_duplicates(['userId', 'movieId']).reset_index(drop=True)
print(f'Removed {before - len(ratings)} duplicate (user, movie) rows; movies left: {len(movies)}')

# ---- 3.3 Outlier detection: users with abnormally large baskets (IQR) ---------------
# A few users rated thousands of movies; their basket contains almost every popular movie, which makes EVERY
# pair of popular movies look "watched together". Remove the extreme outliers (> Q3 + 3*IQR).
watched_per_user = ratings.groupby('userId').size()
q1, q3 = watched_per_user.quantile([0.25, 0.75])
iqr = q3 - q1
upper_15, upper_3 = q3 + 1.5 * iqr, q3 + 3 * iqr
print(f'\nQ1 = {q1:.0f}, Q3 = {q3:.0f}, IQR = {iqr:.0f}')
print(f'Outliers   (> Q3 + 1.5 IQR = {upper_15:.0f} movies): {(watched_per_user > upper_15).sum()} users')
print(f'Extreme    (> Q3 + 3 IQR   = {upper_3:.0f} movies): {(watched_per_user > upper_3).sum()} users')

plt.figure(figsize=(12, 2.8))
sns.boxplot(x=watched_per_user, color='#8FB0D9', fliersize=3)
plt.axvline(upper_3, color='r', ls='--', label=f'removal fence Q3 + 3 IQR = {upper_3:.0f}')
plt.title('Movies watched per user')
plt.legend()
finish_plot('basket_size_outliers')

heavy_users = watched_per_user[watched_per_user > upper_3].index
ratings = ratings[~ratings['userId'].isin(heavy_users)].reset_index(drop=True)
print('Users kept:', ratings['userId'].nunique(), '  ratings kept:', len(ratings))

# ---- 3.4 Encoding the data as transactions (Lab 8) ---------------------------------
# apyori needs a list of transactions; each transaction is a list of strings (the titles one user watched)
watched = ratings.merge(movies[['movieId', 'title']], on='movieId')
baskets = watched.groupby('userId')['title'].apply(list)
print('\nNumber of transactions:', len(baskets))
print('Example transaction (first 5 movies of user', baskets.index[0], '):', baskets.iloc[0][:5])

# One-hot basket matrix (users x movies, 1 = watched): used to check the metrics by hand and for heatmaps
basket_matrix = pd.crosstab(watched['userId'], watched['title']).clip(upper=1)
print('Basket matrix shape (users, movies):', basket_matrix.shape)

# ---- 3.5 Item selection (the "feature selection" of association rules) ---------------
# Apriori property: a pair can never be more frequent than its least frequent movie, so every movie with
# support below min_support is pruned automatically. The plot shows how few movies survive.
movie_support = basket_matrix.mean().sort_values(ascending=False)
thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
plt.figure(figsize=(8, 3.5))
plt.bar([str(t) for t in thresholds], [(movie_support >= t).sum() for t in thresholds], color='#4C72B0')
plt.title(f'Movies that can appear in a rule, out of {len(movie_support):,}')
plt.xlabel('min_support')
plt.ylabel('number of movies')
finish_plot('item_selection_by_support')
for t in thresholds:
    print(f'min_support {t:.2f}: {(movie_support >= t).sum():4d} movies can appear in a rule')

# ---- 3.6 Scaling and imbalance -------------------------------------------------------
# Feature scaling is not needed: Apriori only counts co-occurrences, it uses no distances.
# Imbalance is a classification concept (rare classes); there is no target class here.

# %% 4. C - Splitting the users into a Training set and a Test set (80/20)
section('4. C - Train/Test split of the users (80/20)')
# Rules are mined on 80 % of the users and re-measured on the other 20 % (users the rules never saw).
user_ids = baskets.index.to_numpy()
rng = np.random.default_rng(RANDOM_STATE)
test_users = rng.choice(user_ids, size=int(0.2 * len(user_ids)), replace=False)
train_users = np.setdiff1d(user_ids, test_users)
train_transactions = baskets.loc[train_users].tolist()
train_matrix = basket_matrix.loc[train_users]
test_matrix = basket_matrix.loc[test_users]
print('Training users:', len(train_users), '  Test users:', len(test_users))

# %% 5. Training the Apriori model (Lab 8)
section('5. Training the Apriori model')
# min_support = 0.15  -> watched together by at least 15 % of the users (~70 training users)
# min_confidence = 0.6 -> at least 60 % of the people who watched the LHS also watched the RHS
# min_lift = 1.5       -> at least 1.5x more likely than chance (lift ~ 1 just means both are popular)
# min_length = 2, max_length = 3 -> rules with 2 or 3 movies in total
#
# Support(A -> B)    = users who watched A and B / all users
# Confidence(A -> B) = Support(A u B) / Support(A)      (probability of B given A)
# Lift(A -> B)       = Confidence(A -> B) / Support(B)  (> 1 = positive association)
rules = apriori(transactions=train_transactions, min_support=0.15, min_confidence=0.6,
                min_lift=1.5, min_length=2, max_length=3)
results = list(rules)
print('Number of frequent itemsets with rules:', len(results))
print('First record:', results[0])


def inspect(results):
    """Put the apyori results in a DataFrame (Lab 8). Every RelationRecord can hold several rules
    (ordered_statistics); Lab 8 reads only the first, here all of them are kept."""
    rows = []
    for record in results:
        for stat in record.ordered_statistics:
            if len(stat.items_base) == 0:   # skip rules with an empty left-hand side
                continue
            rows.append({'Watched (LHS)': ' + '.join(sorted(stat.items_base)),
                         'Also watches (RHS)': ' + '.join(sorted(stat.items_add)),
                         'lhs_items': frozenset(stat.items_base),
                         'rhs_items': frozenset(stat.items_add),
                         'Support': record.support,
                         'Confidence': stat.confidence,
                         'Lift': stat.lift})
    return pd.DataFrame(rows)


rules_df = inspect(results)
show_cols = ['Watched (LHS)', 'Also watches (RHS)', 'Support', 'Confidence', 'Lift']
print('\nNumber of rules:', len(rules_df))
print('Rules with 1 movie on the left:', (rules_df['lhs_items'].apply(len) == 1).sum(),
      '  with 2 movies on the left:', (rules_df['lhs_items'].apply(len) == 2).sum())
rules_df.sort_values('Lift', ascending=False)[show_cols].to_csv(OUTPUT_DIR / 'association_rules.csv', index=False)

# %% 6. F - Evaluation metrics: Support, Confidence and Lift
section('6. F - Support, Confidence and Lift')
fmt = {'Support': '{:.3f}'.format, 'Confidence': '{:.3f}'.format, 'Lift': '{:.2f}'.format}
print('Top 15 rules sorted by descending lift (Lab 8):')
print(rules_df.nlargest(n=15, columns='Lift')[show_cols].to_string(index=False, formatters=fmt))
print('\nTop 10 rules by confidence:')
print(rules_df.nlargest(n=10, columns='Confidence')[show_cols].to_string(index=False, formatters=fmt))

# Checking one rule by hand from the training basket matrix
top_rule = rules_df.nlargest(1, 'Lift').iloc[0]
has_lhs = train_matrix[list(top_rule['lhs_items'])].all(axis=1)
has_rhs = train_matrix[list(top_rule['rhs_items'])].all(axis=1)
n_users = len(train_matrix)
both = (has_lhs & has_rhs).sum()
confidence = both / has_lhs.sum()
print('\nChecking the top rule by hand:')
print('  Rule:', top_rule['Watched (LHS)'], ' -> ', top_rule['Also watches (RHS)'])
print(f'  users: {n_users}, watched LHS: {has_lhs.sum()}, watched RHS: {has_rhs.sum()}, watched both: {both}')
print(f'  Support    = {both} / {n_users} = {both / n_users:.4f}   (apyori: {top_rule.Support:.4f})')
print(f'  Confidence = {both} / {has_lhs.sum()} = {confidence:.4f}   (apyori: {top_rule.Confidence:.4f})')
print(f'  Lift       = {confidence:.4f} / {has_rhs.sum() / n_users:.4f} = '
      f'{confidence / (has_rhs.sum() / n_users):.4f}   (apyori: {top_rule.Lift:.4f})')

# Visualizing the rules
plt.figure(figsize=(9, 6))
points = plt.scatter(rules_df['Support'], rules_df['Confidence'], c=rules_df['Lift'], cmap='viridis',
                     s=25 + 25 * (rules_df['lhs_items'].apply(len) - 1), alpha=0.8)
plt.colorbar(points, label='Lift')
plt.xlabel('Support')
plt.ylabel('Confidence')
plt.title('All rules: support vs. confidence, coloured by lift (bigger dots = 2 movies on the left)')
finish_plot('rules_support_confidence_lift')


def short_title(text, width=38):
    return text if len(text) <= width else text[:width - 1] + '…'


top15 = rules_df.nlargest(15, 'Lift').iloc[::-1]
labels = [' + '.join(short_title(t) for t in sorted(l)) + '  ->  ' + ' + '.join(short_title(t) for t in sorted(r))
          for l, r in zip(top15['lhs_items'], top15['rhs_items'])]
positions = np.arange(len(top15))
plt.figure(figsize=(11, 8))
plt.barh(positions, top15['Lift'], color='#4C72B0')
plt.yticks(positions, labels, fontsize=8)
for pos, lift, conf in zip(positions, top15['Lift'], top15['Confidence']):
    plt.text(lift + 0.03, pos, f'conf {conf:.2f}', va='center', fontsize=8)
plt.xlim(0, top15['Lift'].max() * 1.15)
plt.title('Top 15 rules by lift')
plt.xlabel('Lift')
finish_plot('top15_rules_by_lift')
# The strongest rules are about SEQUELS: whoever watched one Lord of the Rings film very likely watched the others.

# Lift between pairs of the 15 most watched movies
top_movies = train_matrix.mean().sort_values(ascending=False).head(15).index
sub = train_matrix[top_movies]
pair_support = (sub.T @ sub) / len(sub)
single = sub.mean()
lift_matrix = pair_support / np.outer(single, single)
lift_matrix = lift_matrix.where(~np.eye(len(lift_matrix), dtype=bool))   # hide the diagonal
short = [short_title(t, 32) for t in top_movies]
plt.figure(figsize=(11, 9))
sns.heatmap(lift_matrix, annot=True, fmt='.1f', cmap='YlOrRd', xticklabels=short, yticklabels=short,
            cbar_kws={'label': 'lift'})
plt.title('Lift between the 15 most watched movies (lift > 1 = watched together more than chance)')
finish_plot('lift_heatmap_top15_movies')
# Star Wars IV & V (lift 2.3), The Matrix with Fight Club and Star Wars V (1.9), and a group of 1990s
# blockbusters (Jurassic Park, Terminator 2, Braveheart, Apollo 13: 1.7-2.0) stand out.

# %% 7. E - Predicted vs. actual: do the rules hold for the Test users?
section('7. E - Predicted vs. actual on the test users')
# A rule "predicts" that people who watched the LHS also watch the RHS with probability = confidence.
# We measure the ACTUAL support, confidence and lift of every rule on the 20 % test users.


def measure(rule_row, matrix):
    lhs = matrix[list(rule_row['lhs_items'])].all(axis=1)
    rhs = matrix[list(rule_row['rhs_items'])].all(axis=1)
    support = (lhs & rhs).sum() / len(matrix)
    conf = (lhs & rhs).sum() / lhs.sum() if lhs.sum() else np.nan
    lift = conf / rhs.mean() if rhs.mean() else np.nan
    return pd.Series({'Test Support': support, 'Test Confidence': conf, 'Test Lift': lift})


test_metrics = rules_df.apply(measure, axis=1, matrix=test_matrix)
evaluation = pd.concat([rules_df[show_cols], test_metrics], axis=1)
evaluation.to_csv(OUTPUT_DIR / 'rules_train_vs_test.csv', index=False)
print('Mean |train - test| difference:')
for metric in ['Support', 'Confidence', 'Lift']:
    print(f"  {metric:10s} {np.mean(np.abs(evaluation[metric] - evaluation['Test ' + metric])):.3f}")
share_lift = (evaluation['Test Lift'] > 1).mean()
print(f'Rules that still have lift > 1 on the test users: {share_lift:.1%}')

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, metric in zip(axes, ['Support', 'Confidence', 'Lift']):
    ax.scatter(evaluation[metric], evaluation[f'Test {metric}'], s=15, alpha=0.6, color='#4C72B0')
    lo = min(evaluation[metric].min(), evaluation[f'Test {metric}'].min())
    hi = max(evaluation[metric].max(), evaluation[f'Test {metric}'].max())
    ax.plot([lo, hi], [lo, hi], 'r--', label='test = train')
    ax.set_xlabel(f'{metric} on training users (predicted)')
    ax.set_ylabel(f'{metric} on test users (actual)')
    ax.set_title(f'{metric}: predicted vs. actual')
    ax.legend()
plt.tight_layout()
finish_plot('rules_predicted_vs_actual')


def recommend(watched_titles, rules, top_n=5):
    """Recommend movies from rules whose LHS was fully watched and whose RHS was not watched yet."""
    watched_titles = set(watched_titles)
    applicable = rules[rules['lhs_items'].apply(lambda lhs: lhs <= watched_titles)]
    scores = {}
    for _, rule in applicable.iterrows():
        for movie in rule['rhs_items'] - watched_titles:
            # keep the best (highest-confidence) rule for each recommended movie
            if movie not in scores or rule['Confidence'] > scores[movie][0]:
                scores[movie] = (rule['Confidence'], rule['Lift'], rule['Watched (LHS)'])
    ranked = sorted(scores.items(), key=lambda kv: (kv[1][0], kv[1][1]), reverse=True)[:top_n]
    return pd.DataFrame([{'Recommended movie': m, 'Confidence': c, 'Lift': l, 'Because you watched': why}
                         for m, (c, l, why) in ranked])


# Recommendation test: hide 30 % of each test user's movies, recommend up to 5 from the other 70 %,
# a HIT = a recommended movie the user really watched (hidden). Baseline = the most popular unseen movies.
popularity = train_matrix.mean().sort_values(ascending=False)
eval_rng = np.random.default_rng(RANDOM_STATE)
rows = []
for user in test_users:
    titles = np.array(baskets.loc[user])
    hidden_mask = eval_rng.random(len(titles)) < 0.3
    visible, hidden = set(titles[~hidden_mask]), set(titles[hidden_mask])
    if not hidden:
        continue
    recs = recommend(visible, rules_df)
    rule_recs = list(recs['Recommended movie']) if len(recs) else []
    pop_recs = [m for m in popularity.index if m not in visible][:max(len(rule_recs), 1)]
    rows.append({'user': user, 'rule_recs': len(rule_recs),
                 'rule_hits': len(set(rule_recs) & hidden),
                 'pop_recs': len(pop_recs) if rule_recs else 0,
                 'pop_hits': len(set(pop_recs) & hidden)})
rec_eval = pd.DataFrame(rows)
covered = rec_eval[rec_eval['rule_recs'] > 0]
rule_precision = covered['rule_hits'].sum() / covered['rule_recs'].sum()
pop_precision = covered['pop_hits'].sum() / covered['pop_recs'].sum()
print(f'\nTest users who received at least one rule-based recommendation: {len(covered)} of {len(rec_eval)}')
print(f'Precision of rule-based recommendations : {rule_precision:.1%}  (share of recommendations really watched)')
print(f'Precision of "most popular" baseline    : {pop_precision:.1%}')

plt.figure(figsize=(7, 4))
bars = plt.bar(['Association rules', 'Most-popular baseline'], [rule_precision, pop_precision],
               color=['#4C72B0', '#C44E52'])
for b, v in zip(bars, [rule_precision, pop_precision]):
    plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.1%}', ha='center')
plt.ylabel('precision (recommended & actually watched)')
plt.title('Recommended movies vs. movies the test users actually watched (hidden)')
plt.ylim(0, max(rule_precision, pop_precision) * 1.25)
finish_plot('recommendation_precision')

# %% 8. D - Predicting for new values: recommendations for a new viewer
section('8. D - Recommendations for new viewers')
new_viewer = ['Star Wars: Episode IV - A New Hope (1977)',
              'Star Wars: Episode V - The Empire Strikes Back (1980)',
              'Lord of the Rings: The Fellowship of the Ring, The (2001)',
              'Matrix, The (1999)']
print('New viewer watched:')
for t in new_viewer:
    print('  -', t)
print(recommend(new_viewer, rules_df).to_string(index=False, formatters=fmt))

second_viewer = ['Pulp Fiction (1994)', 'Fight Club (1999)']
print('\nSecond new viewer watched:', second_viewer)
print(recommend(second_viewer, rules_df).to_string(index=False, formatters=fmt))

# %% 9. Conclusion
section('9. Conclusion')
print(f"""* Preprocessing: no missing values; 5 movies stored under two IDs merged (duplicates); {len(heavy_users)} users
  with abnormally large baskets removed (IQR outliers); data encoded as transactions (Lab 8) + one-hot matrix.
* Apriori (min support 0.15, min confidence 0.6, min lift 1.5) found {len(rules_df)} rules; the strongest are about
  sequels and trilogies (Lord of the Rings, Star Wars, The Matrix).
* The rules generalize: {share_lift:.1%} of them still have lift > 1 on test users they never saw.
* Recommendations: {rule_precision:.1%} of the rule-based recommendations were really watched by the test users,
  against {pop_precision:.1%} for "most popular movies". Each one comes with "because you watched ...".
* Figures and CSV results saved in: {OUTPUT_DIR}""")

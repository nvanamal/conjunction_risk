"""JSSE-D-26-00229: reconstructed snapshot versus history comparison.
Requires Phase 1 train_history_features.csv and test_history_features.csv.
Python 3.8, scikit-learn 1.3.2. Does not overwrite original pipeline results.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, average_precision_score

BASE = Path(__file__).resolve().parent
OUT = BASE / 'project2a_reviewer1_results'
OUT.mkdir(exist_ok=True)
SEED = 42
BOOTSTRAPS = 2000
train = pd.read_csv(OUT / 'train_history_features.csv')
test = pd.read_csv(OUT / 'test_history_features.csv')
assert train.event_id.is_unique and test.event_id.is_unique
assert (train.time_to_tca >= 2).all() and (test.time_to_tca >= 2).all()
assert len(train) == 11942 and len(test) == 2167
snapshot = ['time_to_tca','mission_id','risk','max_risk_estimate','max_risk_scaling','miss_distance','relative_speed','relative_position_r','relative_position_t','relative_position_n','relative_velocity_r','relative_velocity_t','relative_velocity_n','c_object_type','mahalanobis_distance','t_position_covariance_det','c_position_covariance_det','t_sigma_r','c_sigma_r','t_sigma_t','c_sigma_t','t_sigma_n','c_sigma_n','t_sigma_rdot','c_sigma_rdot','t_sigma_tdot','c_sigma_tdot','t_sigma_ndot','c_sigma_ndot','t_weighted_rms','c_weighted_rms','t_obs_available','c_obs_available','t_obs_used','c_obs_used','t_j2k_sma','c_j2k_sma','t_j2k_ecc','c_j2k_ecc','t_j2k_inc','c_j2k_inc','F10','F3M','SSN','AP']
history = sorted(c for c in train.columns if '_hist_' in c or c == 'history_count')
assert history and all(c in test.columns for c in snapshot + history)
y = train.target_final_risk.to_numpy()
y_test = test.target_final_risk.to_numpy()
train_idx, valid_idx = train_test_split(np.arange(len(train)), test_size=.2, random_state=SEED)

def prepare(df, cols):
    x = df[cols].copy()
    for c in cols:
        if c == 'c_object_type':
            continue
        a = pd.to_numeric(x[c], errors='coerce').replace([np.inf, -np.inf], np.nan).clip(-1e300, 1e300)
        x[c] = np.sign(a) * np.log1p(np.abs(a))
    return x

def model(cols):
    num = [c for c in cols if c != 'c_object_type']
    prep = ColumnTransformer([
        ('num', SimpleImputer(strategy='median', add_indicator=True), num),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                          ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), ['c_object_type'])
    ])
    return Pipeline([('preprocessor', prep), ('model', ExtraTreesRegressor(
        n_estimators=100, min_samples_leaf=4, max_features=.8, random_state=SEED, n_jobs=-1))])

def metrics(actual, pred):
    return {'MAE': float(mean_absolute_error(actual, pred)),
            'RMSE': float(np.sqrt(mean_squared_error(actual, pred))),
            'R2': float(r2_score(actual, pred))}

predictions = {}
rows = []
for name, cols in [('Snapshot Extra Trees', snapshot), ('History Extra Trees', snapshot + history)]:
    print('Training', name, flush=True)
    x, xt = prepare(train, cols), prepare(test, cols)
    m = model(cols)
    m.fit(x.iloc[train_idx], y[train_idx])
    val = metrics(y[valid_idx], m.predict(x.iloc[valid_idx]))
    m = model(cols)
    m.fit(x, y)
    pred = m.predict(xt)
    predictions[name] = pred
    rows.append({'Model': name, 'Split': 'validation', **val})
    rows.append({'Model': name, 'Split': 'official_test', **metrics(y_test, pred)})

pd.DataFrame(rows).to_csv(OUT / 'phase2_model_comparison.csv', index=False)
s = predictions['Snapshot Extra Trees']
h = predictions['History Extra Trees']
es = np.abs(y_test - s)
eh = np.abs(y_test - h)
diff = es - eh
rng = np.random.default_rng(SEED)
boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOTSTRAPS)])
low, high = np.quantile(boot, [.025, .975])
threshold = float(np.quantile(y, .9))
labels = (y_test >= threshold).astype(int)
pd.DataFrame({'event_id': test.event_id, 'actual_final_risk': y_test,
              'snapshot_prediction': s, 'history_prediction': h,
              'snapshot_absolute_error': es, 'history_absolute_error': eh,
              'paired_error_difference': diff, 'higher_risk_label': labels}).to_csv(
                  OUT / 'phase2_paired_predictions.csv', index=False)
pd.DataFrame({'iteration': np.arange(1, BOOTSTRAPS+1), 'mae_improvement': boot}).to_csv(
    OUT / 'phase2_bootstrap_distribution.csv', index=False)
rank = []
for name, pred in predictions.items():
    for fraction in [.05, .10, .20, .30]:
        n = int(np.ceil(fraction * len(pred)))
        selected = np.argsort(pred, kind='stable')[-n:]
        hits = int(labels[selected].sum())
        positives = int(labels.sum())
        rank.append({'model': name, 'budget_fraction': fraction, 'selected_events': n,
                     'higher_risk_events': positives, 'selected_higher_risk_events': hits,
                     'precision': hits/n, 'recall': hits/positives if positives else 0.,
                     'false_negatives': positives-hits})
pd.DataFrame(rank).to_csv(OUT / 'phase2_ranking_budget_analysis.csv', index=False)
summary = {'analysis': 'Reconstructed snapshot versus history comparison, not exact original notebook reproduction',
           'training_events': len(train), 'official_test_events': len(test),
           'snapshot_features': len(snapshot), 'additional_history_features': len(history),
           'model_configuration': {'n_estimators': 100, 'min_samples_leaf': 4, 'max_features': .8, 'random_state': SEED},
           'results': rows, 'absolute_mae_improvement': float(diff.mean()),
           'relative_mae_improvement_percent': float(100*diff.mean()/es.mean()),
           'bootstrap_iterations': BOOTSTRAPS, 'bootstrap_95_ci': [float(low), float(high)],
           'higher_risk_threshold_log10': threshold, 'higher_risk_event_count': int(labels.sum()),
           'snapshot_average_precision': float(average_precision_score(labels, s)),
           'history_average_precision': float(average_precision_score(labels, h)),
           'caveat': 'Bootstrap is conditional on fitted models and held-out events; test set used for evaluation only.'}
(OUT / 'phase2_reviewer1_summary.json').write_text(json.dumps(summary, indent=2))
print('\nPHASE 2 COMPLETED SUCCESSFULLY')
print(pd.DataFrame(rows).to_string(index=False))
print('MAE improvement (snapshot minus history):', summary['absolute_mae_improvement'])
print('95% paired bootstrap CI:', summary['bootstrap_95_ci'])
print('Results folder:', OUT)

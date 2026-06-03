"""
VisionScreen Pro — Model Training Pipeline
Trains Linear Regression, Random Forest (regressor + classifier), and Neural
Network. Includes SHAP explainability, ensemble prediction intervals, and
age-stratified subgroup analysis.

All data variables are loaded from data/preprocessed_splits.pkl (output of
preprocess.py) — no undefined references.

Terminology note (plan.md Fix #8):
  Uncertainty quantification uses RF tree variance (frequentist bootstrap-like),
  NOT Bayesian inference. Labelled as "Ensemble Prediction Intervals" throughout.
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_absolute_error, r2_score,
                             accuracy_score, classification_report)
import scipy.stats as stats
from sklearn.model_selection import KFold, cross_val_score, LeaveOneOut
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FEATURE_COLS, RANDOM_STATE, UNCERTAINTY_REFERRAL_THRESHOLD

# ── Load preprocessed data ────────────────────────────────────────────────────
splits = joblib.load('data/preprocessed_splits.pkl')
X_train        = splits['X_train']
X_test         = splits['X_test']
X_train_scaled = splits['X_train_scaled']
X_test_scaled  = splits['X_test_scaled']
y_reg_train    = splits['y_reg_train']
y_reg_test     = splits['y_reg_test']
y_cls_train    = splits['y_cls_train']
y_cls_test     = splits['y_cls_test']

print(f"Loaded preprocessed splits: train={X_train_scaled.shape}, test={X_test_scaled.shape}")

os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)

results = {}


def compute_ci(scores: np.ndarray, confidence: float = 0.95) -> tuple:
    """95% CI via t-distribution. Appropriate for small N (e.g. N=50 real participants)."""
    n  = len(scores)
    se = stats.sem(scores)
    h  = se * stats.t.ppf((1 + confidence) / 2, df=n - 1)
    return float(scores.mean()), float(h)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1: Linear Regression (Baseline)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 1: Linear Regression (Baseline)")
print("=" * 60)

lr = LinearRegression()
lr.fit(X_train_scaled, y_reg_train)
y_pred_lr = np.round(lr.predict(X_test_scaled) * 4) / 4
mae_lr = mean_absolute_error(y_reg_test, y_pred_lr)
r2_lr = r2_score(y_reg_test, y_pred_lr)
results['Linear Regression'] = {'MAE': mae_lr, 'R2': r2_lr}
joblib.dump(lr, 'models/linear_regression.pkl')
print(f"Linear Regression — MAE: {mae_lr:.3f} D, R²: {r2_lr:.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2: Random Forest Regressor
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 2: Random Forest Regressor")
print("=" * 60)

rf_reg = RandomForestRegressor(
    n_estimators=200, random_state=RANDOM_STATE,
    n_jobs=-1, max_features='sqrt'
)
rf_reg.fit(X_train_scaled, y_reg_train)
y_pred_rf = rf_reg.predict(X_test_scaled)
y_pred_rf_snapped = np.round(y_pred_rf * 4) / 4
mae_rf = mean_absolute_error(y_reg_test, y_pred_rf_snapped)
r2_rf = r2_score(y_reg_test, y_pred_rf_snapped)
results['Random Forest'] = {'MAE': mae_rf, 'R2': r2_rf}
joblib.dump(rf_reg, 'models/random_forest_regressor.pkl')
print(f"Random Forest — MAE: {mae_rf:.3f} D, R²: {r2_rf:.3f}")

# ── Cross-validation (adapts to dataset size) ─────────────────────────────────
splits_meta = joblib.load('data/preprocessed_splits.pkl')
mode = splits_meta.get('mode', 'synthetic_only')

if mode == 'combined':
    # Real test set is small — report LOO-CV on real participants
    print("\nMode: combined (real test set). Reporting LOO-CV for paper tables.")
    loo = LeaveOneOut()
    loo_errors = []
    for tr_idx, te_idx in loo.split(X_test_scaled):
        X_loo_train = np.vstack([X_train_scaled, X_test_scaled[tr_idx]])
        y_loo_train = np.concatenate([y_reg_train, y_reg_test[tr_idx]])
        rf_loo = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE,
                                        n_jobs=-1, max_features='sqrt')
        rf_loo.fit(X_loo_train, y_loo_train)
        pred = rf_loo.predict(X_test_scaled[te_idx])
        loo_errors.append(abs(y_reg_test[te_idx[0]] - pred[0]))
    loo_mae_mean, loo_mae_h = compute_ci(np.array(loo_errors))
    print(f"LOO-CV MAE (real participants): {loo_mae_mean:.3f} ± {loo_mae_h:.3f} D (95% CI)")
    results['Random Forest']['LOO_MAE']    = loo_mae_mean
    results['Random Forest']['LOO_MAE_CI'] = loo_mae_h
else:
    # Synthetic only — 5-fold CV
    cv_scores = cross_val_score(
        rf_reg, X_train_scaled, y_reg_train,
        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring='neg_mean_absolute_error', n_jobs=-1
    )
    cv_mae_mean, cv_mae_h = compute_ci(-cv_scores)
    print(f"RF 5-fold CV MAE: {cv_mae_mean:.3f} ± {cv_mae_h:.3f} D (95% CI)")
    results['Random Forest']['CV_MAE']    = cv_mae_mean
    results['Random Forest']['CV_MAE_CI'] = cv_mae_h

# ── SHAP Explainability [NOVEL CONTRIBUTION 4] ───────────────────────────────
print("\nComputing SHAP values...")
explainer = shap.TreeExplainer(rf_reg)
shap_values = explainer.shap_values(X_test_scaled)

# Figure 5a: SHAP summary plot (beeswarm)
plt.figure()
shap.summary_plot(shap_values, X_test_scaled,
                  feature_names=FEATURE_COLS, show=False)
plt.tight_layout()
plt.savefig('figures/shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: figures/shap_summary.png")

# Figure 5b: SHAP dependence plot for latency_slope
# Note: x-axis in standardized units since data is scaled (plan.md Fix #7)
latency_idx = FEATURE_COLS.index('latency_slope')
plt.figure()
shap.dependence_plot(latency_idx, shap_values, X_test_scaled,
                     feature_names=FEATURE_COLS, show=False)
plt.xlabel(f'{FEATURE_COLS[latency_idx]} (standardized units)')
plt.tight_layout()
plt.savefig('figures/shap_latency_slope_dependence.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: figures/shap_latency_slope_dependence.png")

# Save mean absolute SHAP values
mean_shap = np.abs(shap_values).mean(axis=0)
shap_df = pd.DataFrame({'feature': FEATURE_COLS, 'mean_abs_shap': mean_shap})
shap_df = shap_df.sort_values('mean_abs_shap', ascending=False)
shap_df.to_csv('results/shap_feature_importance.csv', index=False)
print("Saved: results/shap_feature_importance.csv")
print(shap_df.to_string(index=False))

# ── Ensemble Prediction Intervals [NOVEL CONTRIBUTION 5] ─────────────────────
# Note: This is RF tree variance (frequentist), NOT Bayesian (plan.md Fix #8)
print("\nComputing ensemble prediction intervals...")


def predict_with_uncertainty(rf_model, X_scaled, confidence=0.90):
    """
    Use variance across RF trees to compute prediction intervals.
    Label: "Ensemble Prediction Intervals (Random Forest tree variance)"
    """
    tree_preds = np.array([
        tree.predict(X_scaled) for tree in rf_model.estimators_
    ])  # shape: (n_trees, n_samples)

    mean_pred = tree_preds.mean(axis=0)
    alpha = (1 - confidence) / 2
    lower = np.percentile(tree_preds, alpha * 100, axis=0)
    upper = np.percentile(tree_preds, (1 - alpha) * 100, axis=0)
    interval = upper - lower

    # Snap mean to nearest 0.25 D
    mean_snapped = np.round(mean_pred * 4) / 4

    # Flag high-uncertainty predictions for referral
    refer_flag = (interval > UNCERTAINTY_REFERRAL_THRESHOLD).astype(int)

    return pd.DataFrame({
        'predicted_sphere': mean_snapped,
        'lower_bound': np.round(lower * 4) / 4,
        'upper_bound': np.round(upper * 4) / 4,
        'interval_width': interval,
        'refer_to_optom': refer_flag,
    })


uncertainty_df = predict_with_uncertainty(rf_reg, X_test_scaled)
uncertainty_df['actual_sphere'] = y_reg_test
uncertainty_df.to_csv('results/uncertainty_predictions.csv', index=False)
print("Saved: results/uncertainty_predictions.csv")

refer_rate = uncertainty_df['refer_to_optom'].mean()
print(f"High-uncertainty referral rate: {refer_rate:.1%}")

within = ((uncertainty_df['actual_sphere'] >= uncertainty_df['lower_bound']) &
          (uncertainty_df['actual_sphere'] <= uncertainty_df['upper_bound']))
print(f"90% interval coverage: {within.mean():.1%}  (target ≥ 90%)")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2b: Random Forest Classifier
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 2b: Random Forest Classifier")
print("=" * 60)

rf_cls = RandomForestClassifier(
    n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
)
rf_cls.fit(X_train_scaled, y_cls_train)
y_pred_cls = rf_cls.predict(X_test_scaled)
print(classification_report(y_cls_test, y_pred_cls,
                            target_names=['Normal', 'Hyperopia']))
joblib.dump(rf_cls, 'models/random_forest_classifier.pkl')

# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3: Neural Network
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 3: Neural Network")
print("=" * 60)

model = keras.Sequential([
    keras.layers.Input(shape=(X_train_scaled.shape[1],)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1),
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='huber',
    metrics=['mae'],
)

early_stop = keras.callbacks.EarlyStopping(
    monitor='val_mae', patience=15, restore_best_weights=True
)
history = model.fit(
    X_train_scaled, y_reg_train,
    validation_split=0.2, epochs=150, batch_size=32,
    callbacks=[early_stop], verbose=1,
)

y_pred_nn = np.round(model.predict(X_test_scaled).flatten() * 4) / 4
mae_nn = mean_absolute_error(y_reg_test, y_pred_nn)
r2_nn = r2_score(y_reg_test, y_pred_nn)
results['Neural Network'] = {'MAE': mae_nn, 'R2': r2_nn}
model.save('models/nn_hyperopia.keras')
print(f"Neural Network — MAE: {mae_nn:.3f} D, R²: {r2_nn:.3f}")

# Save NN training history for loss curve plotting
history_df = pd.DataFrame(history.history)
history_df.to_csv('results/nn_training_history.csv', index=False)

# ══════════════════════════════════════════════════════════════════════════════
# AGE-STRATIFIED SUBGROUP ANALYSIS [NOVEL CONTRIBUTION 6]
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("AGE-STRATIFIED SUBGROUP ANALYSIS")
print("=" * 60)

test_df_full = pd.DataFrame(X_test, columns=FEATURE_COLS)
test_df_full['actual_sphere'] = y_reg_test
test_df_full['predicted_sphere'] = y_pred_rf_snapped

age_bands = [
    (15, 39, 'Young (15-39)'),
    (40, 54, 'Mid-age (40-54)'),
    (55, 70, 'Older (55-70)'),
]

subgroup_results = []
for low, high, label in age_bands:
    mask = (test_df_full['age'] >= low) & (test_df_full['age'] <= high)
    sub = test_df_full[mask]
    if len(sub) == 0:
        continue
    sub_mae = mean_absolute_error(sub['actual_sphere'], sub['predicted_sphere'])
    sub_r2 = r2_score(sub['actual_sphere'], sub['predicted_sphere'])
    # Dead code removed (plan.md Fix #9): n_presbyopia_risk = mask.sum()
    subgroup_results.append({
        'Age Band': label, 'N': len(sub),
        'MAE (D)': round(sub_mae, 3), 'R²': round(sub_r2, 3),
    })
    print(f"{label}: N={len(sub)}, MAE={sub_mae:.3f}D, R²={sub_r2:.3f}")

subgroup_df = pd.DataFrame(subgroup_results)
subgroup_df.to_csv('results/age_stratified_results.csv', index=False)
print("Saved: results/age_stratified_results.csv")

# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
for name, m in results.items():
    print(f"  {name}: MAE={m['MAE']:.3f}D  R²={m['R2']:.3f}")

results_df = pd.DataFrame(results).T
results_df.to_csv('results/results_summary.csv')
print("\nSaved: results/results_summary.csv")
print("All models trained and saved successfully.")

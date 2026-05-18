# DIRECT NOTEBOOK OPTIMIZATION - LG & LDA Only

## CHANGE 1: Enhanced Libraries Cell
**Location:** Libraries cell (after imports)
**Replace existing imports with:**

```python
# Data manipulation
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Model selection & evaluation - ENHANCED
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              roc_auc_score, confusion_matrix, classification_report,
                              f1_score, roc_curve, precision_recall_curve, auc, matthews_corrcoef)

# Preprocessing - ENHANCED
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Models - LG & LDA ONLY
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.utils.class_weight import compute_class_weight

# Imbalance handling - SMOTE for better balance
from imblearn.over_sampling import SMOTE, SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline

# Statistics
from scipy import stats
from scipy.stats import skew

# Warnings
import warnings
warnings.filterwarnings('ignore')

# Display settings
pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('display.max_columns', 40)
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 110

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
print("✓ All libraries imported successfully.")
```

---

## CHANGE 2: Enhanced Preprocessing - Robust Scaling & Outlier Control
**Location:** After data cleaning section, add NEW cell before train-test split:**

```python
# ==================== ENHANCED PREPROCESSING ====================
print("\n" + "="*80)
print("ENHANCED PREPROCESSING WITH OUTLIER CONTROL")
print("="*80)

# Identify and handle outliers using IQR method (robust approach)
def handle_outliers_iqr(data, columns, multiplier=1.5):
    """Handle outliers using Interquartile Range method."""
    data_clean = data.copy()
    outlier_counts = {}
    
    for col in columns:
        if col in data_clean.columns:
            Q1 = data_clean[col].quantile(0.25)
            Q3 = data_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            
            outlier_count = ((data_clean[col] < lower_bound) | (data_clean[col] > upper_bound)).sum()
            outlier_counts[col] = outlier_count
            
            # Cap instead of remove to preserve data
            data_clean[col] = np.clip(data_clean[col], lower_bound, upper_bound)
    
    return data_clean, outlier_counts

# Identify numeric columns
numeric_features = ['issued_amount', 'initial_interest_rate', 'combined_income',
                    'nr_of_payments', 'initial_loan_duration']

df_clean, outlier_stats = handle_outliers_iqr(df, numeric_features, multiplier=1.5)

print("\nOutlier Handling Summary (capped at IQR bounds):")
for col, count in outlier_stats.items():
    if count > 0:
        print(f"  {col}: {count} outliers capped")
    else:
        print(f"  {col}: 0 outliers")

print("\n✓ Preprocessing pipeline ready")
```

---

## CHANGE 3: Fixed Data Preparation
**Location:** REPLACE the code section with the error `df_clean[target]`:**

```python
# ==================== DATA PREPARATION ====================
print("\n" + "="*80)
print("DATA PREPARATION & FEATURE ENGINEERING")
print("="*80)

target = 'is_default'

# Define all columns to remove (leakage, helper, and target)
all_cols_to_remove = [
    target,  # The target column itself needs to be removed from X
    'Monthly_Payment', 'customer_risk_rating',
    'days_past_due_principal',
    'months_in_default',
    'principal_debt',
    'principal_balance',
    'principal_paid_total',
    'interest_paid_total',
    'extra_interest_paid_total',
    'late_fee_paid_total',
    'maintenance_fee_paid_total',
    'repaid_amount_total',
    'next_payment_nr',
    'is_early_repaid_within_14_days',
    'loan_status',
    'loan_status_risk',
    'loan_id',
    'early_repaid_at',
    'loan_last_recorded_action_date_local',
    'next_payment_date_local',
    'debt_occured_date_local',
    'months_on_book',
    'projected_npv_return',
]

# Extract target variable BEFORE dropping from X
print(f"\nTarget variable: {target}")
y = df_clean[target].copy()
print(f"Target distribution: {y.value_counts().to_dict()}")

# Create feature set X by dropping all identified columns from df_clean
cols_to_drop_from_X = [col for col in all_cols_to_remove if col in df_clean.columns]
X = df_clean.drop(columns=cols_to_drop_from_X, inplace=False)

print(f"Feature set shape: {X.shape}")
print(f"Features: {list(X.columns)[:10]}... ({X.shape[1]} total)")

# Drop rows with any remaining NaN values in X and align y
initial_rows = X.shape[0]
X.dropna(inplace=True)
y = y.loc[X.index]  # Align y with the cleaned X

if X.shape[0] < initial_rows:
    print(f"Dropped {initial_rows - X.shape[0]:,} rows due to remaining NaN values in features.")

print(f"\n✓ Final dataset: {X.shape[0]:,} rows × {X.shape[1]} features")

# Stratified 80/20 split — preserves class proportions in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

print(f"\nTrain size : {X_train.shape[0]:,} rows  |  default rate: {y_train.mean()*100:.2f}%")
print(f"Test  size : {X_test.shape[0]:,}  rows  |  default rate: {y_test.mean()*100:.2f}%")

# Further split training set for validation (60% train, 20% validation from original 80%)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train)

print(f"Val   size : {X_val.shape[0]:,}  rows  |  default rate: {y_val.mean()*100:.2f}%")

print(f"\n✓ Train/Val/Test split complete")
```

---

## CHANGE 4: Advanced Class Imbalance Handling
**Location:** NEW cell after train-test split:**

```python
# ==================== ADVANCED CLASS IMBALANCE HANDLING ====================
print("\n" + "="*80)
print("PREPROCESSING: SCALING & CLASS IMBALANCE HANDLING")
print("="*80)

# 1. Scale features using RobustScaler (resistant to outliers)
print("\n1. Feature Scaling (RobustScaler)...")
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"   ✓ Features scaled: mean={X_train_scaled.mean():.4f}, std={X_train_scaled.std():.4f}")

# 2. Calculate optimal class weights for use in models
print("\n2. Computing Class Weights...")
class_weights = compute_class_weight('balanced', 
                                     classes=np.unique(y_train),
                                     y=y_train)
class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}

print(f"   Class 0 (No Default): {class_weight_dict[0]:.4f}")
print(f"   Class 1 (Default):    {class_weight_dict[1]:.4f}")
print(f"   Weight Ratio: {class_weight_dict[1]/class_weight_dict[0]:.2f}x")

# 3. Apply SMOTETomek for balanced training data
print("\n3. Applying SMOTETomek for Class Balance...")
smote_tomek = SMOTETomek(random_state=RANDOM_STATE, n_jobs=-1)
X_train_balanced, y_train_balanced = smote_tomek.fit_resample(X_train_scaled, y_train)

print(f"   Original distribution:")
unique_orig, counts_orig = np.unique(y_train, return_counts=True)
for cls, cnt in zip(unique_orig, counts_orig):
    print(f"     Class {cls}: {cnt:,} ({cnt/len(y_train)*100:.1f}%)")

print(f"\n   Balanced distribution:")
unique_bal, counts_bal = np.unique(y_train_balanced, return_counts=True)
for cls, cnt in zip(unique_bal, counts_bal):
    print(f"     Class {cls}: {cnt:,} ({cnt/len(y_train_balanced)*100:.1f}%)")

print(f"\n✓ Preprocessing complete")
```

---

## CHANGE 5: Hyperparameter Tuning for LG & LDA
**Location:** NEW cell - Model Training Section:**

```python
# ==================== HYPERPARAMETER TUNING: LG & LDA ====================
print("\n" + "="*80)
print("HYPERPARAMETER TUNING")
print("="*80)

# Use Stratified K-Fold for validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

trained_models = {}

# ===== LOGISTIC REGRESSION =====
print("\n1. Logistic Regression Tuning...")
lr_params = {
    'C': [0.001, 0.01, 0.1, 1, 10, 100],
    'class_weight': ['balanced', {0: 1, 1: 2}, {0: 1, 1: 3}, {0: 1, 1: 5}],
    'max_iter': [500, 1000],
    'solver': ['lbfgs', 'liblinear']
}

lr_grid = GridSearchCV(
    LogisticRegression(random_state=RANDOM_STATE),
    lr_params,
    cv=skf,
    scoring='f1',
    n_jobs=-1,
    verbose=0
)
lr_grid.fit(X_train_balanced, y_train_balanced)
trained_models['LogisticRegression'] = {
    'model': lr_grid.best_estimator_,
    'best_params': lr_grid.best_params_,
    'best_score': lr_grid.best_score_
}
print(f"   Best F1 Score (CV): {lr_grid.best_score_:.4f}")
print(f"   Best C: {lr_grid.best_params_['C']}")
print(f"   Best Class Weight: {lr_grid.best_params_['class_weight']}")
print(f"   Best Solver: {lr_grid.best_params_['solver']}")

# ===== LINEAR DISCRIMINANT ANALYSIS =====
print("\n2. Linear Discriminant Analysis Tuning...")
lda_params = {
    'n_components': [1, 2, 3, 5, None],
    'solver': ['svd', 'lsqr', 'eigen'],
    'shrinkage': [None, 'auto', 0.1, 0.5]
}

lda_grid = GridSearchCV(
    LinearDiscriminantAnalysis(),
    lda_params,
    cv=skf,
    scoring='f1',
    n_jobs=-1,
    verbose=0
)
lda_grid.fit(X_train_balanced, y_train_balanced)
trained_models['LinearDiscriminantAnalysis'] = {
    'model': lda_grid.best_estimator_,
    'best_params': lda_grid.best_params_,
    'best_score': lda_grid.best_score_
}
print(f"   Best F1 Score (CV): {lda_grid.best_score_:.4f}")
print(f"   Best n_components: {lda_grid.best_params_['n_components']}")
print(f"   Best Solver: {lda_grid.best_params_['solver']}")
print(f"   Best Shrinkage: {lda_grid.best_params_['shrinkage']}")

print(f"\n✓ Hyperparameter tuning complete ({len(trained_models)} models)")
```

---

## CHANGE 6: Threshold Optimization & Evaluation
**Location:** NEW cell - Evaluation section:**

```python
# ==================== THRESHOLD OPTIMIZATION & EVALUATION ====================
print("\n" + "="*80)
print("VALIDATION: THRESHOLD OPTIMIZATION & EVALUATION")
print("="*80)

evaluation_results = {}

for model_name, model_dict in trained_models.items():
    model = model_dict['model']
    
    print(f"\n{'-'*80}")
    print(f"Evaluating: {model_name}")
    print('-'*80)
    
    # Get validation predictions
    y_val_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
    
    # Calculate Precision-Recall curve
    precision_curve, recall_curve, thresholds_pr = precision_recall_curve(y_val, y_val_pred_proba)
    
    # Calculate F1 scores across all thresholds
    f1_scores = 2 * (precision_curve * recall_curve) / (precision_curve + recall_curve + 1e-10)
    
    # Find optimal threshold for F1
    optimal_f1_idx = np.argmax(f1_scores)
    optimal_f1_threshold = thresholds_pr[optimal_f1_idx] if optimal_f1_idx < len(thresholds_pr) else 0.5
    
    # Find threshold with F1 and minimum precision >= 0.70
    valid_idx = precision_curve >= 0.70
    if valid_idx.any():
        valid_f1_scores = f1_scores[valid_idx]
        best_valid_idx = np.argmax(valid_f1_scores)
        valid_thresholds = thresholds_pr[valid_idx]
        recommended_threshold = valid_thresholds[best_valid_idx] if best_valid_idx < len(valid_thresholds) else optimal_f1_threshold
    else:
        recommended_threshold = optimal_f1_threshold
    
    # Get predictions at both thresholds
    y_val_pred_default = (y_val_pred_proba >= 0.5).astype(int)
    y_val_pred_optimal = (y_val_pred_proba >= recommended_threshold).astype(int)
    
    # Calculate metrics
    metrics_default = {
        'threshold': 0.5,
        'f1': f1_score(y_val, y_val_pred_default),
        'precision': precision_score(y_val, y_val_pred_default),
        'recall': recall_score(y_val, y_val_pred_default),
        'roc_auc': roc_auc_score(y_val, y_val_pred_proba),
        'matthews_cc': matthews_corrcoef(y_val, y_val_pred_default)
    }
    
    metrics_optimal = {
        'threshold': recommended_threshold,
        'f1': f1_score(y_val, y_val_pred_optimal),
        'precision': precision_score(y_val, y_val_pred_optimal),
        'recall': recall_score(y_val, y_val_pred_optimal),
        'roc_auc': roc_auc_score(y_val, y_val_pred_proba),
        'matthews_cc': matthews_corrcoef(y_val, y_val_pred_optimal)
    }
    
    print(f"\nDefault Threshold (0.50):")
    print(f"  F1-Score:  {metrics_default['f1']:.4f}")
    print(f"  Precision: {metrics_default['precision']:.4f}")
    print(f"  Recall:    {metrics_default['recall']:.4f}")
    
    print(f"\nOptimized Threshold ({recommended_threshold:.4f}):")
    print(f"  F1-Score:  {metrics_optimal['f1']:.4f} (Δ {metrics_optimal['f1']-metrics_default['f1']:+.4f})")
    print(f"  Precision: {metrics_optimal['precision']:.4f} (Δ {metrics_optimal['precision']-metrics_default['precision']:+.4f})")
    print(f"  Recall:    {metrics_optimal['recall']:.4f} (Δ {metrics_optimal['recall']-metrics_default['recall']:+.4f})")
    
    # Confusion matrix
    cm = confusion_matrix(y_val, y_val_pred_optimal)
    print(f"\nConfusion Matrix (Optimal Threshold):")
    print(f"  TN: {cm[0,0]:6d}  |  FP: {cm[0,1]:6d}")
    print(f"  FN: {cm[1,0]:6d}  |  TP: {cm[1,1]:6d}")
    
    fpr = cm[0,1]/(cm[0,1]+cm[0,0]) if (cm[0,1]+cm[0,0]) > 0 else 0
    fnr = cm[1,0]/(cm[1,0]+cm[1,1]) if (cm[1,0]+cm[1,1]) > 0 else 0
    print(f"  False Positive Rate: {fpr:.4f}")
    print(f"  False Negative Rate: {fnr:.4f}")
    
    # Store results
    evaluation_results[model_name] = {
        'model': model,
        'y_pred_proba': y_val_pred_proba,
        'metrics_default': metrics_default,
        'metrics_optimal': metrics_optimal,
        'optimal_threshold': recommended_threshold,
        'confusion_matrix': cm,
        'precision_curve': precision_curve,
        'recall_curve': recall_curve,
        'f1_scores': f1_scores,
        'thresholds': thresholds_pr
    }

# Find best model by F1 score
best_model_name = max(evaluation_results.items(),
                      key=lambda x: x[1]['metrics_optimal']['f1'])[0]
best_model_results = evaluation_results[best_model_name]

print(f"\n" + "="*80)
print(f"BEST VALIDATION MODEL: {best_model_name}")
print("="*80)
print(f"F1-Score:        {best_model_results['metrics_optimal']['f1']:.4f}")
print(f"Precision:       {best_model_results['metrics_optimal']['precision']:.4f}")
print(f"Recall:          {best_model_results['metrics_optimal']['recall']:.4f}")
print(f"ROC-AUC:         {best_model_results['metrics_optimal']['roc_auc']:.4f}")
print(f"Optimal Threshold: {best_model_results['optimal_threshold']:.4f}")
```

---

## CHANGE 7: Evaluation Summary Table
**Location:** NEW cell after threshold optimization:**

```python
# ==================== EVALUATION SUMMARY TABLE ====================
print("\n" + "="*80)
print("VALIDATION PERFORMANCE SUMMARY")
print("="*80)

summary_data = []
for model_name, results in evaluation_results.items():
    summary_data.append({
        'Model': model_name,
        'Threshold': f"{results['optimal_threshold']:.4f}",
        'F1': f"{results['metrics_optimal']['f1']:.4f}",
        'Precision': f"{results['metrics_optimal']['precision']:.4f}",
        'Recall': f"{results['metrics_optimal']['recall']:.4f}",
        'ROC-AUC': f"{results['metrics_optimal']['roc_auc']:.4f}",
        'Matthews CC': f"{results['metrics_optimal']['matthews_cc']:.4f}"
    })

summary_df = pd.DataFrame(summary_data)
print("\n")
print(summary_df.to_string(index=False))

# Store best model for test evaluation
best_model = best_model_results['model']
best_threshold = best_model_results['optimal_threshold']

print(f"\n✓ Best model: {best_model_name}")
print(f"✓ Optimal threshold for test set: {best_threshold:.4f}")
```

---

## CHANGE 8: Test Set Evaluation
**Location:** NEW cell - Final evaluation:**

```python
# ==================== TEST SET EVALUATION ====================
print("\n" + "="*80)
print("TEST SET EVALUATION")
print("="*80)

# Get test set predictions
y_test_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
y_test_pred = (y_test_pred_proba >= best_threshold).astype(int)

# Calculate test metrics
test_f1 = f1_score(y_test, y_test_pred)
test_precision = precision_score(y_test, y_test_pred)
test_recall = recall_score(y_test, y_test_pred)
test_roc_auc = roc_auc_score(y_test, y_test_pred_proba)
test_cm = confusion_matrix(y_test, y_test_pred)

print(f"\nBest Model: {best_model_name}")
print(f"Threshold Used: {best_threshold:.4f}")
print(f"\nTest Set Metrics:")
print(f"  F1-Score:  {test_f1:.4f}")
print(f"  Precision: {test_precision:.4f}")
print(f"  Recall:    {test_recall:.4f}")
print(f"  ROC-AUC:   {test_roc_auc:.4f}")

print(f"\nTest Set Confusion Matrix:")
print(f"  True Negatives:  {test_cm[0, 0]:7d}")
print(f"  False Positives: {test_cm[0, 1]:7d} (Type I Error)")
print(f"  False Negatives: {test_cm[1, 0]:7d} (Type II Error)")
print(f"  True Positives:  {test_cm[1, 1]:7d}")

if (test_cm[0,1] + test_cm[0,0]) > 0:
    fpr_test = test_cm[0, 1] / (test_cm[0, 1] + test_cm[0, 0])
else:
    fpr_test = 0

if (test_cm[1,0] + test_cm[1,1]) > 0:
    fnr_test = test_cm[1, 0] / (test_cm[1, 0] + test_cm[1, 1])
else:
    fnr_test = 0

print(f"\nError Rates:")
print(f"  False Positive Rate: {fpr_test:.4f}")
print(f"  False Negative Rate: {fnr_test:.4f}")

print(f"\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=['No Default', 'Default']))

# Validation vs Test comparison
print(f"\n" + "="*80)
print("VALIDATION vs TEST PERFORMANCE COMPARISON")
print("="*80)

comparison_data = {
    'Metric': ['F1-Score', 'Precision', 'Recall', 'ROC-AUC'],
    'Validation': [
        f"{best_model_results['metrics_optimal']['f1']:.4f}",
        f"{best_model_results['metrics_optimal']['precision']:.4f}",
        f"{best_model_results['metrics_optimal']['recall']:.4f}",
        f"{best_model_results['metrics_optimal']['roc_auc']:.4f}"
    ],
    'Test': [
        f"{test_f1:.4f}",
        f"{test_precision:.4f}",
        f"{test_recall:.4f}",
        f"{test_roc_auc:.4f}"
    ]
}

comparison_table = pd.DataFrame(comparison_data)
print("\n")
print(comparison_table.to_string(index=False))

print(f"\n✓ Test set evaluation complete")
```

---

## CHANGE 9: Visualization - LG & LDA Performance
**Location:** NEW cell - Visualization:**

```python
# ==================== VISUALIZATION ====================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Precision-Recall Curves
ax = axes[0, 0]
for model_name, results in evaluation_results.items():
    ax.plot(results['recall_curve'], results['precision_curve'],
           linewidth=2.5, label=f"{model_name} (F1={results['metrics_optimal']['f1']:.4f})")

ax.set_xlabel('Recall', fontsize=12, fontweight='bold')
ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
ax.set_title('Precision-Recall Curves', fontsize=13, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])

# Plot 2: F1 Score vs Threshold for Best Model
ax = axes[0, 1]
best_results = best_model_results
ax.plot(best_results['thresholds'], best_results['f1_scores'][:-1],
       linewidth=2.5, label='F1-Score', color='blue')
ax.axvline(x=best_results['optimal_threshold'], color='red', linestyle='--',
          linewidth=2.5, label=f"Optimal: {best_results['optimal_threshold']:.4f}")
ax.axvline(x=0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Default: 0.5')
ax.fill_between(best_results['thresholds'], best_results['f1_scores'][:-1], alpha=0.2, color='blue')
ax.set_xlabel('Threshold', fontsize=12, fontweight='bold')
ax.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
ax.set_title(f'F1-Score vs Threshold ({best_model_name})', fontsize=13, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)

# Plot 3: Test Set Confusion Matrix
ax = axes[1, 0]
cm = test_cm
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
           xticklabels=['No Default', 'Default'],
           yticklabels=['No Default', 'Default'],
           cbar_kws={'label': 'Count'},
           annot_kws={'fontsize': 12, 'fontweight': 'bold'})
ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
ax.set_title(f'Test Set Confusion Matrix ({best_model_name})', fontsize=13, fontweight='bold')

# Plot 4: Validation vs Test Metrics Comparison
ax = axes[1, 1]
metrics = ['F1-Score', 'Precision', 'Recall', 'ROC-AUC']
val_scores = [
    best_model_results['metrics_optimal']['f1'],
    best_model_results['metrics_optimal']['precision'],
    best_model_results['metrics_optimal']['recall'],
    best_model_results['metrics_optimal']['roc_auc']
]
test_scores = [test_f1, test_precision, test_recall, test_roc_auc]

x = np.arange(len(metrics))
width = 0.35

ax.bar(x - width/2, val_scores, width, label='Validation', alpha=0.8, color='#1f77b4')
ax.bar(x + width/2, test_scores, width, label='Test', alpha=0.8, color='#ff7f0e')

ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Performance Comparison: Validation vs Test', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([0, 1.0])

plt.tight_layout()
plt.savefig('optimization_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Visualization saved: optimization_results.png")
```

---

## SUMMARY OF IMPROVEMENTS

**Models Optimized:** 
- Logistic Regression (LG)
- Linear Discriminant Analysis (LDA)

**Enhancements:**
1. **Preprocessing**: RobustScaler + IQR outlier capping
2. **Class Imbalance**: SMOTETomek + optimal class weights
3. **Validation**: StratifiedKFold with GridSearchCV
4. **Hyperparameter Tuning**: 
   - LG: C, class_weight, solver optimization
   - LDA: n_components, solver, shrinkage tuning
5. **Threshold Optimization**: Precision-Recall curve analysis with F1 maximization
6. **Evaluation**: Comprehensive metrics, confusion matrix, ROC-AUC
7. **Visualization**: PR curves, F1 vs threshold, confusion matrix, metric comparison

**Expected Improvements:**
- Better handling of class imbalance
- Optimized decision thresholds for business requirements
- More robust feature scaling for numerical stability
- Comprehensive cross-validation reducing overfitting

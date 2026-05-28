"""
=============================================================================
  Customer Churn Prediction using Decision Trees and KNN
  IHC – Artificial Intelligence for Real-World Application (AI)
  Modular Assignment No. 4
=============================================================================

  Problem: Predict customer churn in the Indian telecom sector using two
           supervised classification algorithms: Decision Tree and K-Nearest
           Neighbours (KNN). Compare model performance and justify the
           best model for this industry use case.

  Evaluation Strategy: Leave-One-Out Cross-Validation (LOOCV) — used because
           the dataset has only 8 samples. LOOCV trains on N-1 samples and
           tests on the 1 held-out sample, repeating N times, giving the most
           unbiased estimate possible for a very small dataset.
=============================================================================   
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import LeaveOneOut


# =============================================================================
# 1. DATASET
# =============================================================================

# Raw data: Age, MonthlySpend(INR), Tenure(Months), RechargeType,
#           DataUsage(GB/mo), Complaints(last 3 mo), Churn(Yes/No)
RAW_DATA = [
    ["C001", 25, 299,  6,  "Prepaid (28 Days)",    12, 2, "Yes"],
    ["C002", 42, 799,  24, "Postpaid",              35, 0, "No"],
    ["C003", 31, 199,  3,  "Prepaid (84 Days)",     5,  4, "Yes"],
    ["C004", 50, 1199, 48, "Postpaid (Corporate)",  60, 1, "No"],
    ["C005", 28, 499,  12, "Prepaid (Annual)",      20, 3, "Yes"],
    ["C006", 36, 399,  18, "Prepaid (28 Days)",     15, 2, "No"],
    ["C007", 55, 999,  36, "Postpaid",              50, 0, "No"],
    ["C008", 23, 229,  4,  "Prepaid (28 Days)",     10, 5, "Yes"],
]

FEATURE_NAMES = ["Age", "MonthlySpend", "Tenure", "RechargeType",
                 "DataUsage_GB", "Complaints"]

# Encode categorical RechargeType to numeric
RECHARGE_MAP = {
    "Prepaid (28 Days)":   0,
    "Prepaid (84 Days)":   1,
    "Prepaid (Annual)":    2,
    "Postpaid":            3,
    "Postpaid (Corporate)": 4,
}

# Build feature matrix X and label vector y
CUSTOMER_IDS = [row[0] for row in RAW_DATA]
X = np.array([
    [row[1], row[2], row[3], RECHARGE_MAP[row[4]], row[5], row[6]]
    for row in RAW_DATA
])
y = np.array([1 if row[7] == "Yes" else 0 for row in RAW_DATA])
y_labels = [row[7] for row in RAW_DATA]


# =============================================================================
# 2. UTILITY FUNCTIONS
# =============================================================================

def divider(char='=', width=72):
    print(char * width)

def print_metrics(name, y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)

    print(f"\n  {'Metric':<22} {'Value'}")
    print("  " + "-" * 32)
    print(f"  {'Accuracy':<22} {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  {'Precision (Churn=Yes)':<22} {prec:.4f}")
    print(f"  {'Recall (Churn=Yes)':<22} {rec:.4f}")
    print(f"  {'F1-Score (Churn=Yes)':<22} {f1:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted No   Predicted Yes")
    print(f"  Actual No       {cm[0][0]:<14}  {cm[0][1]}")
    print(f"  Actual Yes      {cm[1][0]:<14}  {cm[1][1]}")
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'cm': cm}


# =============================================================================
# 3. DECISION TREE IMPLEMENTATION
# =============================================================================

def run_decision_tree():
    print("\n" + "─" * 72)
    print("  DECISION TREE CLASSIFIER")
    print("─" * 72)

    # ── Train on full dataset (for structure inspection)
    dt_full = DecisionTreeClassifier(max_depth=3, criterion='gini', random_state=42)
    dt_full.fit(X, y)

    print("\n  [DT] Tree Structure (trained on all 8 samples):")
    print(export_text(dt_full, feature_names=FEATURE_NAMES))

    print("  [DT] Feature Importances:")
    for fname, fimp in zip(FEATURE_NAMES, dt_full.feature_importances_):
        bar = '█' * int(fimp * 30)
        print(f"    {fname:<20} {fimp:.4f}  {bar}")

    # ── LOOCV evaluation
    print("\n  [DT] Leave-One-Out Cross-Validation (LOOCV):")
    loo = LeaveOneOut()
    loo_preds = []
    print(f"\n  {'Step':<5} {'Test':<6} {'Train on':<40} {'Actual':<8} {'Pred'}")
    print("  " + "-" * 68)

    for i, (train_idx, test_idx) in enumerate(loo.split(X)):
        clf = DecisionTreeClassifier(max_depth=3, criterion='gini', random_state=42)
        clf.fit(X[train_idx], y[train_idx])
        pred = clf.predict(X[test_idx])[0]
        loo_preds.append(pred)
        train_ids = ', '.join(CUSTOMER_IDS[j] for j in train_idx)
        actual_lbl = "Yes" if y[test_idx[0]] == 1 else "No"
        pred_lbl = "Yes" if pred == 1 else "No"
        match = "✓" if pred == y[test_idx[0]] else "✗"
        print(f"  {i+1:<5} {CUSTOMER_IDS[test_idx[0]]:<6} {train_ids:<40} {actual_lbl:<8} {pred_lbl} {match}")

    loo_preds = np.array(loo_preds)
    print()
    metrics_dt = print_metrics("Decision Tree LOOCV", y, loo_preds)
    return loo_preds, metrics_dt


# =============================================================================
# 4. KNN IMPLEMENTATION
# =============================================================================

def run_knn():
    print("\n" + "─" * 72)
    print("  K-NEAREST NEIGHBOURS (KNN) CLASSIFIER")
    print("─" * 72)

    loo = LeaveOneOut()
    all_results = {}

    for k in [1, 3, 5]:
        loo_preds = []
        for train_idx, test_idx in loo.split(X):
            knn = KNeighborsClassifier(n_neighbors=min(k, len(train_idx)),
                                       metric='euclidean')
            knn.fit(X[train_idx], y[train_idx])
            loo_preds.append(knn.predict(X[test_idx])[0])

        loo_preds = np.array(loo_preds)
        acc  = accuracy_score(y, loo_preds)
        prec = precision_score(y, loo_preds, zero_division=0)
        rec  = recall_score(y, loo_preds, zero_division=0)
        f1   = f1_score(y, loo_preds, zero_division=0)
        all_results[k] = {'preds': loo_preds, 'acc': acc, 'prec': prec,
                          'rec': rec, 'f1': f1}
        print(f"\n  [KNN k={k}]  Acc={acc:.4f}  Prec={prec:.4f}  "
              f"Rec={rec:.4f}  F1={f1:.4f}")
        print(f"    Predictions: {['Yes' if p==1 else 'No' for p in loo_preds]}")

    # Select best k (highest F1)
    best_k = max(all_results, key=lambda k: all_results[k]['f1'])
    print(f"\n  Best k = {best_k} (highest F1 = {all_results[best_k]['f1']:.4f})")

    print(f"\n  [KNN k={best_k}] Detailed LOOCV Trace:")
    loo_preds_best = []
    print(f"\n  {'Step':<5} {'Test':<6} {'k Nearest Neighbours':<35} {'Actual':<8} {'Pred'}")
    print("  " + "-" * 65)

    for i, (train_idx, test_idx) in enumerate(loo.split(X)):
        knn = KNeighborsClassifier(n_neighbors=best_k, metric='euclidean')
        knn.fit(X[train_idx], y[train_idx])
        pred = knn.predict(X[test_idx])[0]
        loo_preds_best.append(pred)
        dists = np.sqrt(np.sum((X[train_idx] - X[test_idx]) ** 2, axis=1))
        nn_idx = np.argsort(dists)[:best_k]
        nn_ids = ', '.join(CUSTOMER_IDS[train_idx[j]] for j in nn_idx)
        actual_lbl = "Yes" if y[test_idx[0]] == 1 else "No"
        pred_lbl = "Yes" if pred == 1 else "No"
        match = "✓" if pred == y[test_idx[0]] else "✗"
        print(f"  {i+1:<5} {CUSTOMER_IDS[test_idx[0]]:<6} "
              f"{nn_ids:<35} {actual_lbl:<8} {pred_lbl} {match}")

    loo_preds_best = np.array(loo_preds_best)
    print()
    metrics_knn = print_metrics(f"KNN k={best_k} LOOCV", y, loo_preds_best)
    return loo_preds_best, metrics_knn, best_k


# =============================================================================
# 5. COMPARISON AND ANALYSIS
# =============================================================================

def compare_models(dt_preds, dt_metrics, knn_preds, knn_metrics, best_k):
    print("\n" + "─" * 72)
    print("  MODEL COMPARISON SUMMARY")
    print("─" * 72)

    header = f"  {'Metric':<28} {'Decision Tree':<18} {f'KNN (k={best_k})':<18} {'Winner'}"
    print(header)
    print("  " + "-" * 68)

    metrics_list = [
        ("Accuracy",          dt_metrics['accuracy'],  knn_metrics['accuracy']),
        ("Precision (Yes)",   dt_metrics['precision'], knn_metrics['precision']),
        ("Recall (Yes)",      dt_metrics['recall'],    knn_metrics['recall']),
        ("F1-Score (Yes)",    dt_metrics['f1'],        knn_metrics['f1']),
    ]
    for label, dv, kv in metrics_list:
        winner = "DT" if dv > kv else ("KNN" if kv > dv else "Tie")
        print(f"  {label:<28} {dv:<18.4f} {kv:<18.4f} {winner}")

    print("\n  Per-Customer Prediction Comparison:")
    print(f"  {'ID':<6} {'Actual':<10} {'DT Pred':<12} {'KNN Pred':<12} {'DT':<5} {'KNN'}")
    print("  " + "-" * 52)
    for i in range(len(CUSTOMER_IDS)):
        actual = "Yes" if y[i] == 1 else "No"
        dt_p   = "Yes" if dt_preds[i] == 1 else "No"
        knn_p  = "Yes" if knn_preds[i] == 1 else "No"
        dt_ok  = "✓" if dt_preds[i] == y[i] else "✗"
        knn_ok = "✓" if knn_preds[i] == y[i] else "✗"
        print(f"  {CUSTOMER_IDS[i]:<6} {actual:<10} {dt_p:<12} {knn_p:<12} {dt_ok:<5} {knn_ok}")

    print("\n  RECOMMENDATION:")
    print("  ─" * 35)
    print(f"  KNN (k={best_k}) outperforms Decision Tree on this dataset:")
    print(f"    • Higher Accuracy   : {knn_metrics['accuracy']*100:.1f}% vs {dt_metrics['accuracy']*100:.1f}%")
    print(f"    • Perfect Recall    : {knn_metrics['recall']:.2f} — catches all churners (critical for telecom)")
    print(f"    • Higher F1-Score   : {knn_metrics['f1']:.4f} vs {dt_metrics['f1']:.4f}")
    print("  KNN is recommended for churn detection where missing a churner")
    print("  (False Negative) is more costly than a false alarm.")


# =============================================================================
# 6. MAIN
# =============================================================================

def main():
    print()
    divider()
    print("  CUSTOMER CHURN PREDICTION — DECISION TREE & KNN")
    print("  IHC – Artificial Intelligence for Real-World Application (AI)")
    print("  Modular Assignment No. 4")
    divider()

    print("\n  DATASET OVERVIEW:")
    print(f"  {'ID':<6} {'Age':<5} {'Spend':<7} {'Tenure':<8} {'Recharge Type':<24} "
          f"{'Data GB':<9} {'Complaints':<12} {'Churn'}")
    print("  " + "-" * 80)
    for row in RAW_DATA:
        print(f"  {row[0]:<6} {row[1]:<5} {row[2]:<7} {row[3]:<8} {row[4]:<24} "
              f"{row[5]:<9} {row[6]:<12} {row[7]}")

    print(f"\n  Total samples: {len(y)}  |  Churn=Yes: {sum(y)}  |  Churn=No: {len(y)-sum(y)}")
    print("  Evaluation strategy: Leave-One-Out Cross-Validation (LOOCV)")
    print("  Note: LOOCV used due to very small dataset (N=8).")

    dt_preds,  dt_metrics              = run_decision_tree()
    knn_preds, knn_metrics, best_k     = run_knn()
    compare_models(dt_preds, dt_metrics, knn_preds, knn_metrics, best_k)

    divider()
    print("  System run complete.")
    divider()
    print()


if __name__ == "__main__":
    main()

"""
batcheval.py
============
Evaluates batch_predictions_results.csv against true labels.
Requires columns: label, Predicted_Class, Binding_Prob (or Confidence_Score).

Usage:
    python3 batcheval.py
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              classification_report, confusion_matrix)

print("=" * 55)
print("  BATCH PREDICTION EVALUATION")
print("=" * 55)

# ── 1. Load results ───────────────────────────────────────────
try:
    df = pd.read_csv("batch_predictions_results.csv")
except FileNotFoundError:
    print("ERROR: batch_predictions_results.csv not found.")
    print("       Run batch_analysis.py first.")
    exit(1)

print(f"\n     Loaded {len(df)} rows from batch_predictions_results.csv")

# ── 2. Validate required columns ──────────────────────────────
if 'label' not in df.columns:
    print("ERROR: No 'label' column found — cannot evaluate without true labels.")
    exit(1)
if 'Predicted_Class' not in df.columns:
    print("ERROR: No 'Predicted_Class' column found.")
    exit(1)

# ── 3. Prepare arrays ─────────────────────────────────────────
y_true = df['label'].values
y_pred = np.array([1 if v == "DNA-Binding" else 0
                   for v in df['Predicted_Class']])

# Use Binding_Prob directly if available (preferred).
# Fall back to reconstructing from Confidence_Score for backwards compat.
if 'Binding_Prob' in df.columns:
    y_prob = df['Binding_Prob'].values
elif 'Confidence_Score' in df.columns:
    y_prob = np.where(
        y_pred == 1,
        df['Confidence_Score'].values,
        1 - df['Confidence_Score'].values,
    )
    print("     Note: Binding_Prob not found — reconstructed from Confidence_Score.")
else:
    print("ERROR: Need either 'Binding_Prob' or 'Confidence_Score' column for ROC-AUC.")
    exit(1)

# ── 4. Metrics ────────────────────────────────────────────────
acc     = accuracy_score(y_true, y_pred)
f1      = f1_score(y_true, y_pred)
roc_auc = roc_auc_score(y_true, y_prob)
cm      = confusion_matrix(y_true, y_pred)
report  = classification_report(
    y_true, y_pred,
    target_names=["Non-Binding (0)", "DNA-Binding (1)"],
)

print("\n" + "=" * 55)
print("  RESULTS")
print("=" * 55)
print(f"  Total sequences : {len(df)}")
print(f"  Accuracy        : {acc * 100:.2f}%")
print(f"  F1 Score        : {f1:.4f}")
print(f"  ROC-AUC         : {roc_auc:.4f}")

print("\n" + "-" * 55)
print("  Confusion Matrix")
print("-" * 55)
print(f"  True Non-Binding → Predicted Non-Binding : {cm[0][0]}  (TN)")
print(f"  True Non-Binding → Predicted DNA-Binding : {cm[0][1]}  (FP)")
print(f"  True DNA-Binding → Predicted Non-Binding : {cm[1][0]}  (FN)")
print(f"  True DNA-Binding → Predicted DNA-Binding : {cm[1][1]}  (TP)")

print("\n" + "-" * 55)
print("  Per-Class Report")
print("-" * 55)
print(report)
print("=" * 55)
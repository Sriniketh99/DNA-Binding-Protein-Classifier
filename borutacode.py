"""
boruta_to_data3.py
==================
Applies Boruta feature selection to input_to_boruta.csv
(the 73 original ProtBERT features extracted from data1.csv)
and saves the confirmed features as data3.csv.

Run: python boruta_to_data3.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from boruta import BorutaPy
import warnings
warnings.filterwarnings('ignore')

META_COLS = ['uniprot_id', 'sequence', 'label']

print("=" * 60)
print("  Boruta Feature Selection → data3.csv")
print("=" * 60)

# ── 1. Load input ─────────────────────────────────────────────
print("\n[1] Loading input_to_boruta.csv...")
df = pd.read_csv("input_to_boruta.csv")
feature_cols = [c for c in df.columns if c not in META_COLS]

X = df[feature_cols].values.astype(float)
y = df['label'].astype(int).values

print(f"    Samples  : {X.shape[0]}")
print(f"    Features : {X.shape[1]}")
print(f"    Classes  : {dict(zip(*np.unique(y, return_counts=True)))}")

# ── 2. Run Boruta ─────────────────────────────────────────────
print("\n[2] Running Boruta (this may take a few minutes)...")

rf = RandomForestClassifier(
    n_jobs=-1,
    class_weight='balanced',
    max_depth=5,
    random_state=42
)

boruta = BorutaPy(
    rf,
    n_estimators='auto',
    verbose=2,
    random_state=42
)

boruta.fit(X, y)

# ── 3. Results ────────────────────────────────────────────────
print("\n[3] Boruta results...")

confirmed   = np.array(feature_cols)[boruta.support_]
tentative   = np.array(feature_cols)[boruta.support_weak_]
rejected    = np.array(feature_cols)[~boruta.support_ & ~boruta.support_weak_]

print(f"    Confirmed  : {len(confirmed)}")
print(f"    Tentative  : {len(tentative)}")
print(f"    Rejected   : {len(rejected)}")

print(f"\n    Confirmed features:")
for f in confirmed:
    print(f"      ✓  {f}")

if len(tentative) > 0:
    print(f"\n    Tentative features (included in data3.csv):")
    for f in tentative:
        print(f"      ~  {f}")

# Include confirmed + tentative (standard practice)
selected = list(confirmed) + list(tentative)

if len(selected) == 0:
    print("\n    WARNING: Boruta accepted 0 features.")
    print("    Falling back to top 15 by RF importance...")
    importances = boruta.estimator_.feature_importances_
    top_idx     = np.argsort(importances)[::-1][:15]
    selected    = [feature_cols[i] for i in sorted(top_idx)]
    print(f"    Fallback selected: {selected}")

# ── 4. Save data3.csv ─────────────────────────────────────────
print(f"\n[4] Saving data3.csv with {len(selected)} features...")

data3 = pd.concat([df[META_COLS], df[selected]], axis=1)
data3.to_csv("data3.csv", index=False)

print(f"    Saved: data3.csv — shape {data3.shape}")
print(f"    Features: {selected}")

# ── 5. Save Boruta artefacts ──────────────────────────────────
joblib.dump(selected,           "saved_boruta_selected_features.pkl")
joblib.dump(boruta.ranking_,    "saved_boruta_rankings.pkl")

result_df = pd.DataFrame({
    "Feature":   feature_cols,
    "Confirmed": boruta.support_,
    "Tentative": boruta.support_weak_,
    "Ranking":   boruta.ranking_,
    "Selected":  [f in selected for f in feature_cols],
})
result_df = result_df.sort_values("Ranking")
result_df.to_csv("boruta_results.csv", index=False)
print("    Saved: boruta_results.csv  (full ranking for all 73 features)")
print("    Saved: saved_boruta_selected_features.pkl")

print("\n" + "=" * 60)
print("  Done. data3.csv is ready for model training.")
print("=" * 60)

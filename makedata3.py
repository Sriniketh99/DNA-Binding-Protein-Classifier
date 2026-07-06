"""
make_data3.py
=============
Correct pipeline step:
  data1.csv (original ProtBERT dims after correlation filter)
      ↓  PCA transform → identify top contributing ProtBERT dims for each of the 15 SHAP PCs
      ↓  extract those original ProtBERT feature columns from data1.csv
      → data3.csv  ← ORIGINAL embedding values, NOT PCA-transformed values

Why this is correct:
  - PCA components are linear combinations of original features
  - pca.components_[pc_idx] gives the loading weight of every original feature on that PC
  - The original features with the highest absolute loading are "responsible" for that PC
  - Taking the union across all 15 PCs gives a compact, biologically meaningful feature set
  - This is what should then go to Boruta / your classifiers

Run AFTER: datapure.py  (which saves data1.csv, saved_pca_model.pkl,
                          saved_scaler.pkl, saved_boruta_features.pkl,
                          saved_shap_feature_names.pkl)
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

TOP_K_PER_PC = 5       # top N original ProtBERT dims per PC (tweak if needed)
LOADING_THRESHOLD = None   # alternative: set e.g. 0.05 to use threshold instead of TOP_K

print("=" * 65)
print("  make_data3.py — Extract original ProtBERT features for 15 PCs")
print("=" * 65)

# ── 1. Load saved objects ─────────────────────────────────────────────────────
print("\n[1] Loading saved model objects...")
pca    = joblib.load("saved_pca_model.pkl")
scaler = joblib.load("saved_scaler.pkl")

# saved_boruta_features.pkl holds the 0-based PC indices selected by SHAP
# e.g. [1, 2, 10, 14, ...] meaning PC2, PC3, PC11, PC15, ...
shap_idx   = np.array(joblib.load("saved_boruta_features.pkl"))

# saved_shap_feature_names.pkl holds the PC column names e.g. ['PC2','PC3',...]
try:
    shap_cols = joblib.load("saved_shap_feature_names.pkl")
except FileNotFoundError:
    shap_cols = [f"PC{i+1}" for i in shap_idx]
    print("  [WARN] saved_shap_feature_names.pkl not found — using PC index names")

print(f"  PCA total components        : {pca.n_components_}")
print(f"  SHAP-selected PC indices    : {list(shap_idx)}")
print(f"  SHAP-selected PC names      : {shap_cols}")

# ── 2. Load data1.csv column names ───────────────────────────────────────────
print("\n[2] Reading data1.csv column names...")
df1_head = pd.read_csv("data1.csv", nrows=0)
meta_cols = ['uniprot_id', 'sequence', 'label']
orig_cols = [c for c in df1_head.columns if c not in meta_cols]
print(f"  Original features in data1  : {len(orig_cols)}")

# Sanity check: pca.components_ must have the same number of columns
assert pca.components_.shape[1] == len(orig_cols), (
    f"Mismatch: pca.components_ has {pca.components_.shape[1]} cols "
    f"but data1 has {len(orig_cols)} feature cols. "
    "Did you use a different scaler/PCA on data1?"
)

# ── 3. Identify top original features per PC ─────────────────────────────────
print(f"\n[3] Finding top ProtBERT dims responsible for each of the 15 PCs...")
print(f"    Method: top {TOP_K_PER_PC} features by absolute loading per PC\n")

selected_orig_set = set()
report_rows = []

for i, pc_name in enumerate(shap_cols):
    pc_idx   = shap_idx[i]
    loadings = pca.components_[pc_idx]          # shape: (n_orig_features,)
    ev_pct   = pca.explained_variance_ratio_[pc_idx] * 100

    if LOADING_THRESHOLD is not None:
        chosen_idx = np.where(np.abs(loadings) >= LOADING_THRESHOLD)[0]
        chosen_idx = chosen_idx[np.argsort(np.abs(loadings[chosen_idx]))[::-1]]
    else:
        chosen_idx = np.argsort(np.abs(loadings))[::-1][:TOP_K_PER_PC]

    chosen_feats = [orig_cols[j] for j in chosen_idx]
    chosen_loads = loadings[chosen_idx]

    selected_orig_set.update(chosen_idx)

    print(f"  {pc_name} (var={ev_pct:.2f}%)")
    for feat, ld in zip(chosen_feats, chosen_loads):
        direction = "→ DNA-binding" if ld > 0 else "→ Non-binding"
        print(f"      {feat:>20}  loading={ld:+.4f}  {direction}")
        report_rows.append({
            "PC": pc_name,
            "PC_idx": int(pc_idx),
            "Variance_%": round(ev_pct, 3),
            "ProtBERT_Feature": feat,
            "Loading": round(float(ld), 6),
            "Abs_Loading": round(float(abs(ld)), 6),
        })
    print()

# ── 4. Build the final feature list ──────────────────────────────────────────
selected_orig_idx  = sorted(selected_orig_set)
selected_orig_cols = [orig_cols[i] for i in selected_orig_idx]

print(f"  Total unique ProtBERT dims selected : {len(selected_orig_cols)}")
print(f"  (up to {TOP_K_PER_PC} per PC × {len(shap_cols)} PCs = up to "
      f"{TOP_K_PER_PC * len(shap_cols)} — duplicates merged)")

# ── 5. Extract from data1.csv and save data3.csv ─────────────────────────────
print("\n[4] Loading full data1.csv and extracting selected features...")
df1 = pd.read_csv("data1.csv")
print(f"  data1 shape: {df1.shape}")

data3 = pd.concat(
    [df1[meta_cols], df1[selected_orig_cols]],
    axis=1
)

data3.to_csv("data3.csv", index=False)
print(f"  data3.csv saved — shape: {data3.shape}")
print(f"  Columns: {meta_cols} + {len(selected_orig_cols)} original ProtBERT dims")

# ── 6. Save loading report ────────────────────────────────────────────────────
report_df = pd.DataFrame(report_rows)
report_df.to_csv("data3_feature_origins.csv", index=False)
print(f"  data3_feature_origins.csv saved (loading traceability table)")

# ── 7. Verification ───────────────────────────────────────────────────────────
print("\n[5] Quick sanity check on data3.csv...")
d3 = pd.read_csv("data3.csv")
print(f"  Rows   : {len(d3)}")
print(f"  Columns: {len(d3.columns)}  ({len(d3.columns)-3} features + 3 meta)")
print(f"  Classes: {dict(d3['label'].value_counts().sort_index())}")
print(f"  NaNs   : {d3.isnull().sum().sum()}")

print("\n" + "=" * 65)
print("  DONE — data3.csv now contains ORIGINAL ProtBERT embedding values")
print("=" * 65)
print("""
  What changed:
    OLD data3.csv → PCA-transformed coordinates (wrong input for Boruta)
    NEW data3.csv → Original ProtBERT embedding values that are the top
                    contributing dimensions for the 15 SHAP-selected PCs

  Next step: run Boruta on this new data3.csv to get your final features.

  Traceability:
    data3_feature_origins.csv  → shows exactly which PC each feature came
                                  from and what its loading weight was
""")

"""
pca_transform_analysis.py
==========================
Performs PCA component loading analysis on the 15 SHAP-selected features.

What this does:
  - Shows which original ProtBERT dimensions contribute to each PC
  - Shows the transformation matrix (how data3 features were constructed)
  - Generates tables and plots for your report (Table 3 supplement)

Run AFTER: datapure.py and save_models.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  PCA Component Loading Analysis — data3 Features")
print("=" * 60)

# ── Load saved objects ────────────────────────────────────────
pca         = joblib.load("saved_pca_model.pkl")
scaler      = joblib.load("saved_scaler.pkl")
shap_cols   = joblib.load("saved_shap_feature_names.pkl")   # ['PC2','PC3',...]
shap_idx    = joblib.load("saved_boruta_features.pkl")      # [1, 2, 10, ...]

# Load data1 to get original feature column names
df1        = pd.read_csv("data1.csv", nrows=1)
meta_cols  = ['uniprot_id', 'sequence', 'label']
orig_cols  = [c for c in df1.columns if c not in meta_cols
              and 'uniprot' not in c.lower()]

print(f"\n[INFO] Original features (post-correlation) : {len(orig_cols)}")
print(f"[INFO] PCA components (83% variance)         : {pca.n_components_}")
print(f"[INFO] SHAP-selected components              : {len(shap_cols)}")
print(f"[INFO] Selected: {shap_cols}")

# ── PCA components matrix ─────────────────────────────────────
# pca.components_ shape: (n_components, n_features)
# Each ROW is one PC — the values are the loadings (weights)
# on the original features.
components_full = pca.components_          # (81, 1022)
components_15   = components_full[shap_idx]  # (15, 1022) — only our 15 PCs

print(f"\n[INFO] Full components matrix  : {components_full.shape}")
print(f"[INFO] data3 components matrix : {components_15.shape}")

# ── 1. TOP CONTRIBUTING FEATURES PER PC ──────────────────────
print("\n" + "=" * 60)
print("  TOP 5 CONTRIBUTING ProtBERT DIMENSIONS PER PC")
print("=" * 60)

loading_records = []
for i, pc_name in enumerate(shap_cols):
    loadings   = components_15[i]               # 1022 values
    top5_idx   = np.argsort(np.abs(loadings))[::-1][:5]
    top5_feats = [orig_cols[j] for j in top5_idx]
    top5_vals  = loadings[top5_idx]
    variance_explained = pca.explained_variance_ratio_[shap_idx[i]] * 100

    print(f"\n  {pc_name}  (explains {variance_explained:.2f}% variance)")
    for feat, val in zip(top5_feats, top5_vals):
        direction = "↑ DNA-Binding" if val > 0 else "↓ Non-Binding"
        print(f"    {feat:>15}  loading={val:+.4f}  {direction}")

    for j, (feat, val) in enumerate(zip(top5_feats, top5_vals)):
        loading_records.append({
            "PC":         pc_name,
            "Rank":       j + 1,
            "Feature":    feat,
            "Loading":    round(float(val), 5),
            "Abs_Loading": round(float(abs(val)), 5),
            "Variance_%": round(variance_explained, 3),
        })

# Save loading table
loading_df = pd.DataFrame(loading_records)
loading_df.to_csv("pca_loadings_top5_per_pc.csv", index=False)
print(f"\n  Saved: pca_loadings_top5_per_pc.csv")

# ── 2. EXPLAINED VARIANCE TABLE (for report) ─────────────────
print("\n" + "=" * 60)
print("  EXPLAINED VARIANCE — data3 COMPONENTS")
print("=" * 60)

ev_data = []
cumulative = 0.0
for i, pc_name in enumerate(shap_cols):
    ev  = pca.explained_variance_ratio_[shap_idx[i]] * 100
    cumulative += ev
    ev_data.append({
        "Component": pc_name,
        "Variance_Explained_%": round(ev, 3),
        "Cumulative_%": round(cumulative, 3),
    })
    print(f"  {pc_name:<6}  {ev:>6.3f}%   cumulative: {cumulative:>6.3f}%")

ev_df = pd.DataFrame(ev_data)
ev_df.to_csv("pca_variance_data3.csv", index=False)
print(f"\n  Total variance in 15 PCs: {cumulative:.2f}%")
print(f"  Saved: pca_variance_data3.csv")

# ── 3. HEATMAP — loadings of 15 PCs × top 20 original features
print("\n[Plotting] Component loading heatmap...")

# Find top 20 most influential original features across all 15 PCs
mean_abs_loading = np.abs(components_15).mean(axis=0)   # (1022,)
top20_orig_idx   = np.argsort(mean_abs_loading)[::-1][:20]
top20_orig_names = [orig_cols[j] for j in top20_orig_idx]

heatmap_data = components_15[:, top20_orig_idx]   # (15, 20)
heatmap_df   = pd.DataFrame(
    heatmap_data,
    index=shap_cols,
    columns=top20_orig_names,
)

plt.figure(figsize=(14, 7))
sns.heatmap(
    heatmap_df,
    cmap="RdBu_r", center=0,
    annot=True, fmt=".2f", annot_kws={"size": 7},
    linewidths=0.3,
    cbar_kws={"label": "Loading Weight"},
)
plt.title("PCA Component Loadings\n(15 SHAP-selected PCs × Top 20 ProtBERT Dimensions)",
          fontsize=13)
plt.xlabel("Original ProtBERT Dimensions")
plt.ylabel("Principal Component")
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig("pca_loading_heatmap.png", dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: pca_loading_heatmap.png")

# ── 4. VARIANCE BAR CHART for the 15 components ──────────────
print("[Plotting] Variance explained bar chart for data3 components...")

variances = [pca.explained_variance_ratio_[i] * 100 for i in shap_idx]
cumvar    = np.cumsum(variances)

fig, ax1 = plt.subplots(figsize=(12, 5))
bars = ax1.bar(shap_cols, variances, color='#3b82f6', alpha=0.8, label='Per PC')
ax1.set_xlabel("Principal Component")
ax1.set_ylabel("Variance Explained (%)", color='#3b82f6')
ax1.tick_params(axis='x', rotation=45)

ax2 = ax1.twinx()
ax2.plot(shap_cols, cumvar, color='#ef4444', marker='o',
         linewidth=2, label='Cumulative')
ax2.set_ylabel("Cumulative Variance (%)", color='#ef4444')
ax2.axhline(y=cumvar[-1], color='#ef4444', linestyle='--', alpha=0.4)

plt.title("Variance Explained by Each of the 15 SHAP-Selected Components")
fig.tight_layout()
plt.savefig("pca_variance_data3.png", dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: pca_variance_data3.png")

# ── 5. TRANSFORM VERIFICATION ────────────────────────────────
# Show that applying scaler.transform + pca.transform + column selection
# to data1 gives exactly the same result as data3.csv
print("\n[VERIFY] Checking pca.transform(data1) == data3.csv ...")

df1_full = pd.read_csv("data1.csv").dropna()
df3_full = pd.read_csv("data3.csv").dropna()

X1       = df1_full[orig_cols].values.astype(float)
X1_scaled = scaler.transform(X1)
X1_pca    = pca.transform(X1_scaled)              # (5000, 81)
X1_15     = X1_pca[:, shap_idx]                   # (5000, 15)

X3        = df3_full[shap_cols].values.astype(float)

max_diff  = np.abs(X1_15 - X3).max()
print(f"  Max absolute difference: {max_diff:.2e}")
if max_diff < 1e-6:
    print("  PERFECT MATCH — pca.transform reproduces data3.csv exactly ✓")
else:
    print("  WARNING — small numerical difference (check scaler/pca settings)")

print("\n" + "=" * 60)
print("  SUMMARY — Files Generated")
print("=" * 60)
print("  pca_loadings_top5_per_pc.csv  → which ProtBERT dims drive each PC")
print("  pca_variance_data3.csv        → variance table for report Table 3")
print("  pca_loading_heatmap.png       → heatmap for paper/presentation")
print("  pca_variance_data3.png        → bar+line chart for report")
print("=" * 60)
print("""
What to tell your faculty:
  'pca.transform() applies the rotation matrix learned during training
   to project any new data into the same 15-dimensional PCA space.
   Each principal component is a weighted linear combination of the
   original 1022 ProtBERT dimensions, where the weights (loadings)
   are stored in pca.components_. The loading heatmap shows which
   ProtBERT embedding dimensions contribute most to each PC.'
""")
"""
datapure.py
===========
Pipeline steps 1–2 only:
  data.csv  →  [correlation filter]  →  data1.csv
  data1.csv →  [PCA 83% variance]   →  data2.csv

Saves: saved_pca_model.pkl, saved_scaler.pkl
Plots: pca_explained_variance.png, pca_2d_projection.png

data3.csv is produced separately via:
  extract_input_to_boruta.py  →  boruta_to_data3.py
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

META_COLS = ['uniprot_id', 'sequence', 'label']

print("=" * 60)
print("  datapure.py — Data Curation up to data2.csv")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# LOAD RAW DATA
# ─────────────────────────────────────────────────────────────
print("\n[Load] Reading data.csv...")
df = pd.read_csv("data.csv")
X_original = df.drop(columns=META_COLS)
y = df['label'].values
print(f"       {X_original.shape[0]} samples × {X_original.shape[1]} features")

# ─────────────────────────────────────────────────────────────
# STEP 1: CORRELATION FILTER (threshold = 0.85)
# ─────────────────────────────────────────────────────────────
print("\n[Step 1] Correlation filter (threshold=0.85)...")
corr_matrix = X_original.corr().abs()
upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)
to_drop = [col for col in upper.columns if any(upper[col] > 0.85)]
X_corr = X_original.drop(columns=to_drop)

data1 = pd.concat([df[META_COLS], X_corr], axis=1)
data1.to_csv("data1.csv", index=False)
print(f"       Dropped  : {len(to_drop)} correlated features")
print(f"       Remaining: {X_corr.shape[1]} features")
print(f"       Saved    : data1.csv  {data1.shape}")

# ─────────────────────────────────────────────────────────────
# STEP 2: PCA  (retain 83% cumulative variance)
# ─────────────────────────────────────────────────────────────
print("\n[Step 2] PCA (83% variance threshold)...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_corr)

pca = PCA(n_components=0.83, random_state=42)
pca_results = pca.fit_transform(X_scaled)

pc_cols = [f'PC{i+1}' for i in range(pca_results.shape[1])]
X_pca = pd.DataFrame(pca_results, columns=pc_cols)

data2 = pd.concat([df[META_COLS], X_pca], axis=1)
data2.to_csv("data2.csv", index=False)
print(f"       Components: {len(pc_cols)}")
print(f"       Variance  : {pca.explained_variance_ratio_.sum()*100:.2f}%")
print(f"       Saved     : data2.csv  {data2.shape}")

# Save models for downstream scripts
joblib.dump(pca,    "saved_pca_model.pkl")
joblib.dump(scaler, "saved_scaler.pkl")
print("       Saved     : saved_pca_model.pkl, saved_scaler.pkl")

# ─────────────────────────────────────────────────────────────
# PLOT 1: Cumulative Explained Variance
# ─────────────────────────────────────────────────────────────
print("\n[Plot] pca_explained_variance.png ...")
plt.figure(figsize=(8, 5))
plt.plot(np.cumsum(pca.explained_variance_ratio_),
         marker='.', linestyle='-', color='#3b82f6')
plt.axhline(y=0.83, color='r', linestyle='--', label='83% Threshold')
plt.title('PCA Cumulative Explained Variance')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("pca_explained_variance.png", dpi=300)
plt.close()
print("       Saved: pca_explained_variance.png")

# ─────────────────────────────────────────────────────────────
# PLOT 2: PCA 2D Projection
# ─────────────────────────────────────────────────────────────
print("[Plot] pca_2d_projection.png ...")
plt.figure(figsize=(10, 7))
labels_str = ['DNA-Binding' if l == 1 else 'Non-Binding' for l in y]
sns.scatterplot(
    x=pca_results[:, 0], y=pca_results[:, 1],
    hue=labels_str,
    palette={'DNA-Binding': '#22c55e', 'Non-Binding': '#ef4444'},
    alpha=0.6, s=20
)
plt.title('PCA 2D Projection (PC1 vs PC2)')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% Variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% Variance)')
plt.legend(title='Protein Class')
plt.tight_layout()
plt.savefig("pca_2d_projection.png", dpi=300)
plt.close()
print("       Saved: pca_2d_projection.png")

print("\n" + "=" * 60)
print("  datapure.py complete.")
print("  Generated: data1.csv, data2.csv")
print("  Saved    : saved_pca_model.pkl, saved_scaler.pkl")
print("  Plots    : pca_explained_variance.png, pca_2d_projection.png")
print("=" * 60)
print("""
  Next steps (run separately):
    python extract_input_to_boruta.py  →  input_to_boruta.csv
    python boruta_to_data3.py          →  data3.csv
    python generate_plots.py           →  all analysis plots
""")

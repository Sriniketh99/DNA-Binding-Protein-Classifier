"""
generate_plots.py
=================
Generates all 8 analysis plots for the DNA-Binding Protein project.

  PCA plots (3):
    pca_explained_variance.png      — cumulative variance curve
    pca_2d_projection.png           — PC1 vs PC2 scatter by class
    pca_loading_heatmap.png         — data3 features × selected PCs heatmap

  SHAP plots (2):
    shap_waterfall_dna_binding.png  — waterfall for one DNA-binding example
    shap_waterfall_non_binding.png  — waterfall for one Non-binding example

  LIME plots (2):
    lime_plot_dna_binding.png       — LIME explanation for DNA-binding example
    lime_plot_non_binding.png       — LIME explanation for Non-binding example

  Variance / feature importance (1):
    shap_variance_importance.png    — mean |SHAP| bar chart across all features

Run AFTER: datapure.py + boruta_to_data3.py
Requires : data2.csv, data3.csv, saved_pca_model.pkl, saved_scaler.pkl
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
import shap
import warnings
warnings.filterwarnings('ignore')

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler as SkScaler

try:
    import lime
    import lime.lime_tabular
    HAS_LIME = True
except ImportError:
    HAS_LIME = False
    print("[WARN] lime not installed — LIME plots will be skipped.")
    print("       Run: pip install lime")

META_COLS = ['uniprot_id', 'sequence', 'label']

print("=" * 65)
print("  generate_plots.py — All Analysis Plots")
print("=" * 65)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA & MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Load] Reading files...")

df2 = pd.read_csv("data2.csv")
df3 = pd.read_csv("data3.csv")
pca    = joblib.load("saved_pca_model.pkl")
scaler = joblib.load("saved_scaler.pkl")

# data1 column names (post-correlation-filter originals)
df1_head  = pd.read_csv("data1.csv", nrows=0)
orig_cols = [c for c in df1_head.columns if c not in META_COLS]

# data3 feature columns (Boruta-selected ProtBERT dims)
feat3 = [c for c in df3.columns if c not in META_COLS]
y3    = df3['label'].astype(int).values
X3    = df3[feat3].values.astype(float)

# data2 PC columns
pc_cols = [c for c in df2.columns if c not in META_COLS]
y2      = df2['label'].astype(int).values
X2      = df2[pc_cols].values.astype(float)

print(f"  data2 : {df2.shape}  ({len(pc_cols)} PCA components)")
print(f"  data3 : {df3.shape}  ({len(feat3)} ProtBERT features)")

# ─────────────────────────────────────────────────────────────────────────────
# TRAIN SVM ON data3 (ProtBERT features)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Train] Fitting SVM on data3.csv features...")
svm = SVC(kernel='rbf', probability=True, random_state=42,
          C=1.0, gamma='scale')
svm.fit(X3, y3)
print(f"  Done. Training accuracy: {svm.score(X3, y3):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# ── PCA PLOT 1: Cumulative Explained Variance ─────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Plot 1] pca_explained_variance.png ...")
fig, ax = plt.subplots(figsize=(9, 5))
cumvar = np.cumsum(pca.explained_variance_ratio_)
ax.plot(range(1, len(cumvar) + 1), cumvar,
        marker='.', linestyle='-', color='#3b82f6', linewidth=1.5)
ax.axhline(y=0.83, color='#ef4444', linestyle='--',
           linewidth=1.2, label='83% Threshold')
ax.fill_between(range(1, len(cumvar) + 1), cumvar, alpha=0.08, color='#3b82f6')
ax.set_title('PCA Cumulative Explained Variance', fontsize=13, fontweight='bold')
ax.set_xlabel('Number of Principal Components', fontsize=11)
ax.set_ylabel('Cumulative Explained Variance', fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.25)
ax.set_xlim(1, len(cumvar))
ax.set_ylim(0, 1.02)
plt.tight_layout()
plt.savefig("pca_explained_variance.png", dpi=300)
plt.close()
print("  Saved: pca_explained_variance.png")

# ─────────────────────────────────────────────────────────────────────────────
# ── PCA PLOT 2: 2D Projection ─────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
print("[Plot 2] pca_2d_projection.png ...")
fig, ax = plt.subplots(figsize=(10, 7))
colors = {1: '#22c55e', 0: '#ef4444'}
labels_map = {1: 'DNA-Binding', 0: 'Non-Binding'}
for cls in [0, 1]:
    mask = y2 == cls
    ax.scatter(X2[mask, 0], X2[mask, 1],
               c=colors[cls], label=labels_map[cls],
               alpha=0.45, s=15, linewidths=0)
ax.set_title('PCA 2D Projection (PC1 vs PC2)', fontsize=13, fontweight='bold')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% Variance)', fontsize=11)
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% Variance)', fontsize=11)
ax.legend(title='Protein Class', fontsize=10)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig("pca_2d_projection.png", dpi=300)
plt.close()
print("  Saved: pca_2d_projection.png")

# ─────────────────────────────────────────────────────────────────────────────
# ── PCA PLOT 3: Loading Heatmap ────────────────────────────────────────────────
# data3 features (ProtBERT dims) × top PCs that explain most variance
# ─────────────────────────────────────────────────────────────────────────────
print("[Plot 3] pca_loading_heatmap.png ...")

# Map data3 feature names back to indices in orig_cols
feat3_indices = []
feat3_valid   = []
for f in feat3:
    if f in orig_cols:
        feat3_indices.append(orig_cols.index(f))
        feat3_valid.append(f)

# Select top 20 PCs by explained variance for the heatmap rows
n_show_pcs    = min(20, len(pc_cols))
top_pc_idx    = np.argsort(pca.explained_variance_ratio_)[::-1][:n_show_pcs]
top_pc_idx    = np.sort(top_pc_idx)
top_pc_names  = [f'PC{i+1}' for i in top_pc_idx]

if feat3_indices:
    heatmap_data = pca.components_[top_pc_idx, :][:, feat3_indices]
    heatmap_df   = pd.DataFrame(heatmap_data,
                                index=top_pc_names,
                                columns=feat3_valid)
    fig, ax = plt.subplots(figsize=(max(14, len(feat3_valid) * 0.55), 8))
    sns.heatmap(heatmap_df, cmap='RdBu_r', center=0,
                annot=False, linewidths=0.2,
                cbar_kws={'label': 'Loading Weight'},
                ax=ax)
    ax.set_title(
        f'PCA Component Loadings\n(Top {n_show_pcs} PCs × {len(feat3_valid)} Boruta-Selected ProtBERT Dimensions)',
        fontsize=12, fontweight='bold')
    ax.set_xlabel('ProtBERT Feature (Boruta-Selected)', fontsize=10)
    ax.set_ylabel('Principal Component', fontsize=10)
    ax.tick_params(axis='x', rotation=60, labelsize=7)
    ax.tick_params(axis='y', rotation=0, labelsize=8)
    plt.tight_layout()
    plt.savefig("pca_loading_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  Saved: pca_loading_heatmap.png")
else:
    print("  [WARN] data3 feature names not found in data1 columns — heatmap skipped.")

# ─────────────────────────────────────────────────────────────────────────────
# SHAP — compute once, reuse for both plots
# ─────────────────────────────────────────────────────────────────────────────
print("\n[SHAP] Computing SHAP values (KernelExplainer on data3 features)...")
np.random.seed(42)

bg_idx  = np.random.choice(len(X3), size=min(150, len(X3)), replace=False)
background = X3[bg_idx]

explainer = shap.KernelExplainer(svm.predict_proba, background)

sample_idx = np.random.choice(len(X3), size=min(400, len(X3)), replace=False)
X_sample   = X3[sample_idx]
y_sample   = y3[sample_idx]

print("  Computing SHAP values (nsamples=80) — may take a few minutes...")
shap_values = explainer.shap_values(X_sample, nsamples=80)

# Normalise to (samples, features, classes)
if isinstance(shap_values, list):
    shap_cls0 = shap_values[0]   # Non-binding
    shap_cls1 = shap_values[1]   # DNA-binding
else:
    shap_cls0 = shap_values[:, :, 0]
    shap_cls1 = shap_values[:, :, 1]

print(f"  SHAP matrix shape: {shap_cls1.shape}")

# Pick one good DNA-binding and one Non-binding example to explain
dna_candidates  = np.where(y_sample == 1)[0]
nonb_candidates = np.where(y_sample == 0)[0]

# Pick the example where SVM is most confident for each class
dna_probs  = svm.predict_proba(X_sample[dna_candidates])[:, 1]
nonb_probs = svm.predict_proba(X_sample[nonb_candidates])[:, 1]
dna_ex_local  = dna_candidates[np.argmax(dna_probs)]
nonb_ex_local = nonb_candidates[np.argmin(nonb_probs)]

# ─────────────────────────────────────────────────────────────────────────────
# ── SHAP PLOT 1: Waterfall — DNA-Binding Example ──────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
print("\n[Plot 4] shap_waterfall_dna_binding.png ...")

def shap_waterfall_manual(shap_vals, feature_names, base_val,
                           pred_val, title, outfile,
                           max_display=15,
                           pos_color='#22c55e', neg_color='#ef4444'):
    """Clean horizontal waterfall bar chart."""
    n = len(shap_vals)
    order = np.argsort(np.abs(shap_vals))[::-1][:max_display]
    # Reverse so largest is at top
    order = order[::-1]

    vals  = shap_vals[order]
    names = [feature_names[i] for i in order]
    colors = [pos_color if v > 0 else neg_color for v in vals]

    fig, ax = plt.subplots(figsize=(10, max(6, max_display * 0.45)))
    bars = ax.barh(range(len(vals)), vals, color=colors,
                   edgecolor='white', linewidth=0.5, height=0.65)

    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.set_xlabel('SHAP Value (positive → DNA-Binding)', fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')

    # Annotate bars
    for bar, v in zip(bars, vals):
        x = bar.get_width()
        ax.text(x + (0.003 if x >= 0 else -0.003),
                bar.get_y() + bar.get_height() / 2,
                f'{v:+.3f}',
                va='center', ha='left' if x >= 0 else 'right', fontsize=7.5)

    ax.set_xlim(min(vals) * 1.25, max(vals) * 1.30)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {outfile}")

base_val = explainer.expected_value
if isinstance(base_val, (list, np.ndarray)):
    base_val_cls1 = base_val[1]
    base_val_cls0 = base_val[0]
else:
    base_val_cls1 = base_val
    base_val_cls0 = base_val

dna_shap  = shap_cls1[dna_ex_local]
nonb_shap = shap_cls1[nonb_ex_local]   # still relative to DNA-binding class

dna_pred  = svm.predict_proba(X_sample[[dna_ex_local]])[0, 1]
nonb_pred = svm.predict_proba(X_sample[[nonb_ex_local]])[0, 1]

shap_waterfall_manual(
    dna_shap, feat3,
    base_val_cls1, dna_pred,
    title=f'SHAP Waterfall — DNA-Binding Example (P(DNA-Binding)={dna_pred:.3f})',
    outfile='shap_waterfall_dna_binding.png'
)

# ─────────────────────────────────────────────────────────────────────────────
# ── SHAP PLOT 2: Waterfall — Non-Binding Example ──────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
print("[Plot 5] shap_waterfall_non_binding.png ...")
shap_waterfall_manual(
    nonb_shap, feat3,
    base_val_cls1, nonb_pred,
    title=f'SHAP Waterfall — Non-Binding Example (P(DNA-Binding)={nonb_pred:.3f})',
    outfile='shap_waterfall_non_binding.png',
    pos_color='#3b82f6', neg_color='#f97316'
)

# ─────────────────────────────────────────────────────────────────────────────
# ── SHAP PLOT 3 (bonus): Mean |SHAP| Variance / Importance Bar Chart ──────────
# ─────────────────────────────────────────────────────────────────────────────
print("[Plot 6] shap_variance_importance.png ...")
mean_abs_shap = np.abs(shap_cls1).mean(axis=0)
sorted_idx    = np.argsort(mean_abs_shap)[::-1]
top_n         = min(20, len(feat3))
top_idx       = sorted_idx[:top_n]

fig, ax = plt.subplots(figsize=(11, 6))
bars = ax.bar(range(top_n),
              mean_abs_shap[top_idx],
              color='#3b82f6', edgecolor='none', alpha=0.85)
ax.set_xticks(range(top_n))
ax.set_xticklabels([feat3[i] for i in top_idx], rotation=45, ha='right', fontsize=9)
ax.set_title(f'Top {top_n} Features by Mean |SHAP| Value\n(SVM on ProtBERT Features)',
             fontsize=12, fontweight='bold')
ax.set_xlabel('ProtBERT Feature', fontsize=10)
ax.set_ylabel('Mean |SHAP| Value', fontsize=10)
ax.grid(axis='y', alpha=0.25)
for bar, idx in zip(bars, top_idx):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + mean_abs_shap[top_idx].max() * 0.01,
            f'{mean_abs_shap[idx]:.4f}',
            ha='center', va='bottom', fontsize=7)
plt.tight_layout()
plt.savefig("shap_variance_importance.png", dpi=300)
plt.close()
print("  Saved: shap_variance_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# LIME PLOTS
# ─────────────────────────────────────────────────────────────────────────────
if HAS_LIME:

    print("\n[LIME] Setting up LimeTabularExplainer on data3 features...")

    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X3,
        feature_names=feat3,
        class_names=['Non-Binding', 'DNA-Binding'],
        mode='classification',
        random_state=42
    )

    def lime_plot_custom(exp, label_idx, title, outfile,
                         pos_color='#22c55e',
                         neg_color='#ef4444'):

        """
        Draw custom LIME horizontal bar chart.
        """

        # IMPORTANT FIX
        weights = exp.as_list(label=label_idx)

        labels = [x[0] for x in weights]
        values = [x[1] for x in weights]

        # Sort by absolute contribution
        order = np.argsort(np.abs(values))

        labels = [labels[i] for i in order]
        values = [values[i] for i in order]

        colors = [
            pos_color if v > 0 else neg_color
            for v in values
        ]

        fig, ax = plt.subplots(
            figsize=(11, max(6, len(labels) * 0.45))
        )

        bars = ax.barh(
            range(len(values)),
            values,
            color=colors,
            edgecolor='white',
            linewidth=0.5,
            height=0.65
        )

        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8.5)

        ax.axvline(0, color='black', linewidth=0.8)

        ax.set_xlabel(
            'LIME Weight (positive → DNA-Binding)',
            fontsize=10
        )

        ax.set_title(
            title,
            fontsize=12,
            fontweight='bold'
        )

        # Add value labels
        for bar, v in zip(bars, values):

            x = bar.get_width()

            ax.text(
                x + (0.002 if x >= 0 else -0.002),
                bar.get_y() + bar.get_height()/2,
                f'{v:+.3f}',
                va='center',
                ha='left' if x >= 0 else 'right',
                fontsize=7
            )

        green_patch = mpatches.Patch(
            color=pos_color,
            label='Pushes → DNA-Binding'
        )

        red_patch = mpatches.Patch(
            color=neg_color,
            label='Pushes → Non-Binding'
        )

        ax.legend(
            handles=[green_patch, red_patch],
            loc='lower right',
            fontsize=9
        )

        ax.spines[['top', 'right']].set_visible(False)

        plt.tight_layout()

        plt.savefig(
            outfile,
            dpi=300,
            bbox_inches='tight'
        )

        plt.close()

        print(f"  Saved: {outfile}")

    # ─────────────────────────────────────────────────────
    # LIME PLOT 1 — DNA-Binding Example
    # ─────────────────────────────────────────────────────

    print("[Plot 7] lime_plot_dna_binding.png ...")

    dna_instance = X_sample[dna_ex_local]

    dna_exp = lime_explainer.explain_instance(
        dna_instance,
        svm.predict_proba,
        num_features=15,
        labels=(1,)      # EXPLAIN CLASS 1
    )

    lime_plot_custom(
        dna_exp,
        label_idx=1,
        title=f'LIME Local Explanation — DNA-Binding (P={dna_pred:.3f})',
        outfile='lime_plot_dna_binding.png'
    )

    # ─────────────────────────────────────────────────────
    # LIME PLOT 2 — Non-Binding Example
    # ─────────────────────────────────────────────────────

    print("[Plot 8] lime_plot_non_binding.png ...")

    nonb_instance = X_sample[nonb_ex_local]

    nonb_exp = lime_explainer.explain_instance(
        nonb_instance,
        svm.predict_proba,
        num_features=15,
        labels=(0,)      # EXPLAIN CLASS 0
    )

    lime_plot_custom(
        nonb_exp,
        label_idx=0,
        title=f'LIME Local Explanation — Non-Binding (P(DNA-Binding)={nonb_pred:.3f})',
        outfile='lime_plot_non_binding.png',
        pos_color='#3b82f6',
        neg_color='#f97316'
    )

else:
    print("\n[SKIP] LIME plots skipped — install lime with:")
    print("       pip install lime")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  generate_plots.py complete. Files generated:")
print("=" * 65)
print("  PCA plots:")
print("    pca_explained_variance.png")
print("    pca_2d_projection.png")
print("    pca_loading_heatmap.png")
print("  SHAP plots:")
print("    shap_waterfall_dna_binding.png")
print("    shap_waterfall_non_binding.png")
print("    shap_variance_importance.png")
if HAS_LIME:
    print("  LIME plots:")
    print("    lime_plot_dna_binding.png")
    print("    lime_plot_non_binding.png")
print("=" * 65)

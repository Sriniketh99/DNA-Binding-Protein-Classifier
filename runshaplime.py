"""
runshaplime.py
==============
Runs SHAP and LIME on the trained SVM, showing results both as:
  - PC names (PC2, PC3...)
  - The top ProtBERT dimensions behind each PC (BERT_717, BERT_586...)

Compatible with BOTH old and new SHAP versions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib
import shap
import warnings
import shutil

warnings.filterwarnings('ignore')

from lime.lime_tabular import LimeTabularExplainer

print("=" * 60)
print("  SHAP + LIME with PC → Feature Mapping")
print("=" * 60)

# ════════════════════════════════════════════════
# 1. LOAD EVERYTHING
# ════════════════════════════════════════════════
pca       = joblib.load("saved_pca_model.pkl")
scaler    = joblib.load("saved_scaler.pkl")
svm       = joblib.load("saved_svm_champion.pkl")

shap_cols = joblib.load("saved_shap_feature_names.pkl")
shap_idx  = joblib.load("saved_boruta_features.pkl")

df3 = pd.read_csv("data3.csv").dropna()

meta_cols = ['uniprot_id', 'sequence', 'label']

feat_cols = [
    c for c in df3.columns
    if c not in meta_cols
]

X = df3[feat_cols].values.astype(float)

y = df3['label'].values

# Original columns from data1
df1_cols = pd.read_csv("data1.csv", nrows=1)

orig_cols = [
    c for c in df1_cols.columns
    if c not in meta_cols
]

print(f"  Samples  : {X.shape[0]}")
print(f"  Features : {X.shape[1]}  {feat_cols}")

# ════════════════════════════════════════════════
# 2. PC → TOP FEATURE MAPPING
# ════════════════════════════════════════════════
components_15 = pca.components_[shap_idx]

pc_feature_map = {}

for i, pc_name in enumerate(shap_cols):

    loadings = components_15[i]

    top3_idx = np.argsort(np.abs(loadings))[::-1][:3]

    top3_names = [orig_cols[j] for j in top3_idx]

    top3_vals = loadings[top3_idx]

    pc_feature_map[pc_name] = {
        "names": top3_names,
        "loadings": top3_vals,
        "summary": ", ".join(top3_names)
    }

print("\n  PC → Top ProtBERT Dimension Mapping:")

for pc, info in pc_feature_map.items():
    print(f"    {pc:>5} → {info['summary']}")

# ════════════════════════════════════════════════
# 3. SHAP ANALYSIS
# ════════════════════════════════════════════════
print("\n[SHAP] Computing values...")

np.random.seed(42)

bg_size = min(200, len(X))

bg_idx = np.random.choice(
    len(X),
    size=bg_size,
    replace=False
)

background = X[bg_idx]

explainer = shap.KernelExplainer(
    svm.predict_proba,
    background
)

sample_size = min(300, len(X))

sample_idx = np.random.choice(
    len(X),
    size=sample_size,
    replace=False
)

X_sample = X[sample_idx]

shap_values = explainer.shap_values(
    X_sample,
    nsamples=100
)

# ════════════════════════════════════════════════
# FIX FOR OLD + NEW SHAP VERSIONS
# ════════════════════════════════════════════════
if isinstance(shap_values, list):

    # OLD SHAP FORMAT
    # [class0, class1]

    shap_class1 = shap_values[1]

else:

    # NEW SHAP FORMAT
    # (samples, features, classes)

    shap_class1 = shap_values[:, :, 1]

print("  SHAP shape:", shap_class1.shape)
print("  X_sample shape:", X_sample.shape)

print("  Done.")

# ════════════════════════════════════════════════
# 3a. STANDARD SHAP SUMMARY
# ════════════════════════════════════════════════
print("[SHAP] Saving standard summary plot...")

plt.figure()

shap.summary_plot(
    shap_class1,
    X_sample,
    feature_names=feat_cols,
    show=False,
    max_display=15
)

plt.title(
    "SHAP Summary — PCA Components (SVM, DNA-Binding Class)"
)

plt.tight_layout()

plt.savefig(
    "shap_summary_plot.png",
    dpi=300,
    bbox_inches='tight'
)

plt.close()

# ════════════════════════════════════════════════
# 3b. ANNOTATED SHAP BAR PLOT
# ════════════════════════════════════════════════
print("[SHAP] Saving annotated summary plot...")

mean_abs = np.abs(shap_class1).mean(axis=0)

sorted_idx = np.argsort(mean_abs)

sorted_pcs = [feat_cols[i] for i in sorted_idx]

sorted_vals = mean_abs[sorted_idx]

rich_labels = []

for pc in sorted_pcs:

    info = pc_feature_map.get(pc, {"summary": ""})

    top2 = info["names"][:2]

    signs = [
        "+" if v > 0 else "−"
        for v in info["loadings"][:2]
    ]

    desc = " | ".join([
        f"{n}{s}"
        for n, s in zip(top2, signs)
    ])

    rich_labels.append(f"{pc}  [{desc}]")

fig, ax = plt.subplots(figsize=(12, 8))

colors = plt.cm.RdYlGn(
    np.linspace(0.2, 0.9, len(sorted_vals))
)

bars = ax.barh(
    range(len(sorted_vals)),
    sorted_vals,
    color=colors,
    edgecolor='none',
    height=0.7
)

ax.set_yticks(range(len(sorted_vals)))

ax.set_yticklabels(rich_labels, fontsize=9)

ax.set_xlabel(
    "Mean |SHAP Value| — Impact on DNA-Binding Prediction",
    fontsize=11
)

ax.set_title(
    "SHAP Feature Importance\n"
    "PC Components + Contributing ProtBERT Dimensions",
    fontsize=13,
    fontweight='bold'
)

for bar, val in zip(bars, sorted_vals):

    ax.text(
        val + 0.0002,
        bar.get_y() + bar.get_height()/2,
        f"{val:.4f}",
        va='center',
        fontsize=8
    )

ax.axvline(x=0, color='gray', linewidth=0.8)

ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()

plt.savefig(
    "shap_annotated_plot.png",
    dpi=300,
    bbox_inches='tight'
)

plt.close()

print("  Saved: shap_annotated_plot.png")

# ════════════════════════════════════════════════
# 3c. WATERFALL PLOTS
# ════════════════════════════════════════════════
print("[SHAP] Saving waterfall plots...")

dna_sample_idx = np.where(y[sample_idx] == 1)[0][0]

non_sample_idx = np.where(y[sample_idx] == 0)[0][0]

for sample_label, sidx in [
    ("DNA-Binding", dna_sample_idx),
    ("Non-Binding", non_sample_idx)
]:

    shap_row = shap_class1[sidx]

    sorted_i = np.argsort(np.abs(shap_row))[::-1]

    rich = []

    for i in sorted_i:

        pc = feat_cols[i]

        info = pc_feature_map.get(
            pc,
            {"summary": "?"}
        )

        rich.append(
            f"{pc}\n[{info['names'][0]}]"
        )

    colors_w = [
        '#22c55e' if v > 0 else '#ef4444'
        for v in shap_row[sorted_i]
    ]

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.barh(
        range(len(sorted_i)),
        shap_row[sorted_i],
        color=colors_w,
        edgecolor='none',
        height=0.6
    )

    ax.set_yticks(range(len(sorted_i)))

    ax.set_yticklabels(rich, fontsize=8)

    ax.axvline(0, color='black', linewidth=0.8)

    ax.set_xlabel(
        "SHAP Value (positive → DNA-Binding)"
    )

    ax.set_title(
        f"SHAP Waterfall — {sample_label} Example",
        fontsize=12,
        fontweight='bold'
    )

    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()

    fname = (
        f"shap_waterfall_"
        f"{sample_label.lower().replace('-','_')}.png"
    )

    plt.savefig(
        fname,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f"  Saved: {fname}")

# ════════════════════════════════════════════════
# 4. LIME ANALYSIS
# ════════════════════════════════════════════════
print("\n[LIME] Setting up explainer...")

lime_feature_names = []

for pc in feat_cols:

    info = pc_feature_map.get(
        pc,
        {"names": [pc], "loadings": [0]}
    )

    top1 = info["names"][0]

    sign = (
        "+"
        if info["loadings"][0] > 0
        else "−"
    )

    ev = (
        pca.explained_variance_ratio_[
            shap_idx[feat_cols.index(pc)]
        ] * 100
    )

    lime_feature_names.append(
        f"{pc} [{top1}{sign}] ({ev:.1f}%var)"
    )

lime_explainer = LimeTabularExplainer(
    X,
    feature_names=lime_feature_names,
    class_names=["Non-Binding", "DNA-Binding"],
    mode="classification",
    random_state=42,
)

# ════════════════════════════════════════════════
# EXPLAIN DNA + NON-BINDING
# ════════════════════════════════════════════════
for class_label, class_val in [
    ("DNA-Binding", 1),
    ("Non-Binding", 0)
]:

    candidate_idx = np.where(y == class_val)[0]

    probs_all = svm.predict_proba(X)

    col = 1 if class_val == 1 else 0

    scores = probs_all[candidate_idx, col]

    best_local = np.argmax(scores)

    best_global = candidate_idx[best_local]

    confidence = scores[best_local]

    print(
        f"[LIME] Explaining {class_label} "
        f"(row {best_global}, confidence={confidence:.2%})..."
    )

    exp = lime_explainer.explain_instance(
        X[best_global],
        svm.predict_proba,
        num_features=15,
        num_samples=1000,
        labels=(1,)
    )

    html_path = (
        f"lime_explanation_"
        f"{class_label.lower().replace('-','_')}.html"
    )

    exp.save_to_file(html_path)

    print(f"  Saved: {html_path}")

    lime_vals = exp.as_list(label=1)

    lime_vals.sort(
        key=lambda x: abs(x[1]),
        reverse=True
    )

    labels_l = [lv[0] for lv in lime_vals]

    values_l = [lv[1] for lv in lime_vals]

    colors_l = [
        '#22c55e' if v > 0 else '#ef4444'
        for v in values_l
    ]

    fig, ax = plt.subplots(figsize=(13, 7))

    ax.barh(
        range(len(values_l)),
        values_l[::-1],
        color=colors_l[::-1],
        edgecolor='none',
        height=0.65
    )

    ax.set_yticks(range(len(values_l)))

    ax.set_yticklabels(labels_l[::-1], fontsize=8.5)

    ax.axvline(0, color='black', linewidth=0.8)

    ax.set_xlabel(
        "LIME Weight (positive → DNA-Binding)"
    )

    ax.set_title(
        f"LIME Local Explanation — {class_label}",
        fontsize=12,
        fontweight='bold'
    )

    green_patch = mpatches.Patch(
        color='#22c55e',
        label='Pushes → DNA-Binding'
    )

    red_patch = mpatches.Patch(
        color='#ef4444',
        label='Pushes → Non-Binding'
    )

    ax.legend(
        handles=[green_patch, red_patch],
        loc='lower right',
        fontsize=9
    )

    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()

    fig_path = (
        f"lime_plot_"
        f"{class_label.lower().replace('-','_')}.png"
    )

    plt.savefig(
        fig_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()

    print(f"  Saved: {fig_path}")

# ════════════════════════════════════════════════
# DEFAULT HTML COPY
# ════════════════════════════════════════════════
shutil.copy(
    "lime_explanation_dna_binding.html",
    "lime_explanation.html"
)

print("\n  lime_explanation.html updated.")

# ════════════════════════════════════════════════
# FINAL SUMMARY
# ════════════════════════════════════════════════
print("\n" + "=" * 60)

print("  PC BIOLOGICAL INTERPRETATION GUIDE")

print("=" * 60)

print(f"  {'PC':<6} {'Variance':>9}  {'Top ProtBERT Dims'}")

print("  " + "-" * 56)

for i, pc in enumerate(shap_cols):

    ev = (
        pca.explained_variance_ratio_[
            shap_idx[i]
        ] * 100
    )

    info = pc_feature_map[pc]

    dims = " | ".join([
        f"{n}({v:+.3f})"
        for n, v in zip(
            info["names"],
            info["loadings"]
        )
    ])

    print(
        f"  {pc:<6} "
        f"{ev:>8.2f}%  "
        f"{dims}"
    )

print("=" * 60)

print("\nFiles saved:")

print("  shap_summary_plot.png")

print("  shap_annotated_plot.png")

print("  shap_waterfall_dna_binding.png")

print("  shap_waterfall_non_binding.png")

print("  lime_explanation.html")

print("  lime_plot_dna_binding.png")

print("  lime_plot_non_binding.png")
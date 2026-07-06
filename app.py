import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
from transformers import BertTokenizer, BertModel
import streamlit.components.v1 as components
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="DNA-Binding Protein Classifier",
    layout="wide",
    page_icon="🧬",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# GLOBAL STYLE
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;800&display=swap');
html, body, [class*="st-"] { font-family: 'Syne', sans-serif; }
h1 { color: #0ea5e9 !important; font-weight: 800; letter-spacing: -1px; }
h2 { color: #38bdf8 !important; font-weight: 600; }
h3 { color: #7dd3fc !important; font-weight: 600; }
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #0ea5e9);
    color: white !important; border: none; border-radius: 8px;
    font-weight: 600; padding: 0.6rem 2rem; transition: all 0.2s;
}
[data-testid="stDataFrame"] { font-family: 'JetBrains Mono', monospace !important; }
.explain-box {
    background: #0f172a; border-left: 3px solid #0ea5e9;
    border-radius: 6px; padding: 12px 16px; margin: 10px 0;
    font-size: 0.92rem; color: #cbd5e1; line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# HELPER — show image + explanation
# ─────────────────────────────────────────
def show_img(path, caption, explanation):
    try:
        st.image(Image.open(path), caption=caption, use_container_width=True)
        st.markdown(
            f"<div class='explain-box'>💡 <b>What this shows:</b> {explanation}</div>",
            unsafe_allow_html=True,
        )
    except FileNotFoundError:
        st.warning(f"⚠️ '{path}' not found — run the relevant script to generate it.")

# ─────────────────────────────────────────
# MODEL LOADING  (matches predict.py exactly)
# Pipeline: ProtBERT → corr-filter → scaler → PCA → SHAP-15 → SVM
# ─────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ProtBERT — first run takes ~15 s...")
def load_models():
    MODEL_NAME      = "Rostlab/prot_bert"
    tokenizer       = BertTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
    embedding_model = BertModel.from_pretrained(MODEL_NAME)
    embedding_model.eval()
    pca_model               = joblib.load("saved_pca_model.pkl")
    boruta_features         = joblib.load("saved_boruta_features.pkl")
    svm_model               = joblib.load("saved_svm_champion.pkl")
    kept_indices = np.array(joblib.load("saved_correlation_indices.pkl"))
    try:
        scaler = joblib.load("saved_scaler.pkl")
    except FileNotFoundError:
        scaler = None
    return tokenizer, embedding_model, pca_model, boruta_features, svm_model, kept_indices, scaler

tokenizer, embedding_model, pca_model, boruta_features, svm_model, kept_indices, scaler = load_models()

# ─────────────────────────────────────────
# EMBEDDING + PREDICTION  (mirrors predict.py)
# ─────────────────────────────────────────
def get_embedding(sequence):
    clean  = sequence.upper().replace(" ", "").replace("\n", "")
    spaced = " ".join(clean)
    inputs = tokenizer(spaced, return_tensors='pt',
                       truncation=True, padding=True, max_length=1024)
    with torch.no_grad():
        outputs = embedding_model(**inputs)
    hidden = outputs.last_hidden_state
    mask   = inputs['attention_mask'].unsqueeze(-1)
    summed = torch.sum(hidden * mask, dim=1)
    count  = torch.clamp(mask.sum(dim=1), min=1e-9)
    return (summed / count).numpy()   # (1, 1024)

def predict(sequence):
    raw      = get_embedding(sequence)            # (1, 1024)
    filtered = raw[:, kept_indices]               # (1, 1022)
    if scaler is not None:
        filtered = scaler.transform(filtered)     # scale before PCA
    pca_out  = pca_model.transform(filtered)      # (1, 81)
    final    = pca_out[:, boruta_features]         # (1, 15)
    label    = svm_model.predict(final)[0]
    proba    = svm_model.predict_proba(final)[0]
    seq_len  = len(sequence.upper().replace(" ", "").replace("\n", ""))
    return label, proba, seq_len, raw, filtered, pca_out, final

def clean_seq(s):
    return s.upper().replace(" ", "").replace("\n", "")

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
st.sidebar.markdown("## 🧬 Navigation")
page = st.sidebar.radio("", [
    "1. Project Overview",
    "2. BLAST & Dataset Analysis",
    "3. Embedding Comparison",
    "4. Dimensionality Reduction",
    "5. Statistical Proof",
    "6. Model Performance",
    "7. Explainable AI",
    "8. Live Prediction",
    "9. Batch Analysis",
], label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.markdown("**Pipeline**")
for s in ["Input Sequence", "ProtBERT (1024-dim)", "Correlation Filter",
          "StandardScaler", "PCA (81→15 features)", "SVM RBF → Label"]:
    st.sidebar.markdown(
        f"<div style='background:#0f172a;border:1px solid #1e3a5f;border-radius:5px;"
        f"padding:6px 10px;margin:3px 0;font-family:monospace;font-size:0.78rem;"
        f"color:#38bdf8'>{s}</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════
# PAGE 1 — PROJECT OVERVIEW
# ══════════════════════════════════════════
if page == "1. Project Overview":
    st.title("DNA-Binding Protein Classifier")
    st.markdown("*Classifying proteins as DNA-binding or non-DNA-binding using ProtBERT embeddings + SVM.*")
    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Training Samples", "5,000", "2,500 per class")
    col2.metric("Embedding Dim",    "1,024",  "ProtBERT")
    col3.metric("Final Features",   "75",     "SHAP-selected PCs")
    col4.metric("Test ROC-AUC",     "0.9483", "Holdout set")

    st.divider()
    st.subheader("Pipeline Architecture")
    st.markdown("""
| Step | Method | Input → Output |
|------|--------|----------------|
| **1. Embedding**   | ProtBERT mean pooling           | Sequence → 1024-dim |
| **2. Filter**      | Pearson correlation (≥0.85 drop) | 1024 → 1022 dims    |
| **3. Scale**       | StandardScaler (mean=0, std=1)   | 1022 → 1022 (norm)  |
| **4. Reduction**   | PCA (83% variance)               | 1022 → 81 components|
| **5. Selection**   | SHAP top-15                      | 81 → 15 components  |
| **6. Classify**    | SVM (RBF kernel)                 | 15-dim → Label + Conf|
    """)

    st.divider()
    st.subheader("Dataset Preview")
    try:
        df = pd.read_csv("dataset_1_bert_master.csv")
        st.caption(f"dataset_1_bert_master.csv — {df.shape[0]:,} rows × {df.shape[1]:,} cols")
        st.dataframe(df.head(8), use_container_width=True)
    except FileNotFoundError:
        st.warning("dataset_1_bert_master.csv not found.")

# ══════════════════════════════════════════
# PAGE 2 — BLAST & DATASET ANALYSIS
# ══════════════════════════════════════════
elif page == "2. BLAST & Dataset Analysis":
    st.title("Dataset & Baseline Analysis")
    st.markdown("Understanding the limitations of traditional sequence alignment.")
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Sequences",      "5,000")
    col2.metric("DNA-Binding (Pos)",    "2,500")
    col3.metric("Non-Binding (Neg)",    "2,500")

    st.divider()
    st.subheader("BLAST Sequence Similarity Distribution")
    blast_data = pd.DataFrame({
        "Similarity Range": ["0-30%", "30-50%", "50-70%", "70-90%", "90-100%"],
        "Alignments":       [165592,  348255,    30072,    733,      40]
    }).set_index("Similarity Range")
    st.bar_chart(blast_data, color="#7ee8fa", height=350)
    st.markdown(
        "<div class='explain-box'>💡 <b>What this shows:</b> "
        "The vast majority of protein pairs share less than 50% sequence identity — "
        "the classic 'twilight zone' where BLAST alignment fails. This proves that "
        "traditional homology search cannot reliably classify these proteins, "
        "justifying the use of deep learning embeddings.</div>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Why Machine Learning over BLAST?")
    st.markdown("""
* **The "Twilight Zone" (<30% Identity):** Proteins can fold into similar 3D DNA-binding structures despite completely different sequences. BLAST misses these.
* **Functional Motifs vs Direct Matches:** BLAST matches letters rigidly; ProtBERT understands biochemical grammar and binding motif patterns.
* **The Solution:** ProtBERT embeddings capture hidden structural signatures of DNA-binding domains even when BLAST finds 0% similarity.
    """)

# ══════════════════════════════════════════
# PAGE 3 — EMBEDDING COMPARISON
# ══════════════════════════════════════════
elif page == "3. Embedding Comparison":
    st.title("Language Model Benchmarks")
    st.markdown("Comparing traditional NLP architectures against domain-specific biological models.")
    st.divider()

    st.subheader("10-Fold Cross-Validation F1 Scores")
    cv_data = pd.DataFrame({
        "Model":   ["Normal BERT", "RoBERTa", "ProtBERT"],
        "Mean F1": [0.7574,         0.7610,    0.8771],
    })
    st.bar_chart(cv_data.set_index("Model")["Mean F1"], color="#2563eb", height=300)
    st.markdown(
        "<div class='explain-box'>💡 <b>What this shows:</b> "
        "ProtBERT — pre-trained on 250 million protein sequences — achieves 0.8771 F1, "
        "a massive leap over English NLP models (BERT: 0.7574, RoBERTa: 0.7610). "
        "The Wilcoxon test confirms this gap is statistically significant (p=0.0019), not due to chance.</div>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("ROC-AUC Performance Curve")
    col_space1, col_roc, col_space2 = st.columns([1, 2, 1])
    with col_roc:
        show_img(
            "roc_auc_comparison.png",
            "ROC Curve: ProtBERT vs RoBERTa vs Normal BERT",
            "The ROC curve plots true positive rate vs false positive rate at every decision "
            "threshold. The larger the area under the curve (AUC), the better the model. "
            "ProtBERT's curve hugs the top-left corner, confirming it separates DNA-binding "
            "from non-binding proteins far more reliably than English NLP models.",
        )

# ══════════════════════════════════════════
# PAGE 4 — DIMENSIONALITY REDUCTION
# ══════════════════════════════════════════
elif page == "4. Dimensionality Reduction":
    st.title("Dimensionality Reduction & Feature Analysis")
    st.markdown("Compressing 1,024 ProtBERT dimensions to 15 SHAP-selected PCA components while preserving biological signal.")
    st.divider()

    # Row 1: Scree + 2D projection
    st.subheader("1. PCA on Full Embedding Space (81 components, 83% variance)")
    col1, col2 = st.columns(2)
    with col1:
        show_img(
            "pca_explained_variance.png",
            "PCA Cumulative Explained Variance (Scree Plot)",
            "Each point is one PCA component. The red dashed line marks the 83% variance "
            "threshold. Only 81 of 1,022 dimensions are needed to capture 83% of all biological "
            "information — confirming that ProtBERT embeddings are highly structured and the "
            "signal is concentrated, not scattered randomly.",
        )
    with col2:
        show_img(
            "pca_2d_projection.png",
            "PCA 2D Projection — PC1 vs PC2 coloured by class",
            "Each dot is one protein projected onto just 2 dimensions. The visible separation "
            "between DNA-Binding (green) and Non-Binding (red) clusters — even in 2 dimensions — "
            "confirms that ProtBERT embeddings naturally encode the structural differences "
            "between binding and non-binding proteins.",
        )

    st.divider()
    # Row 4: Loading table
    st.subheader("4. Top 5 Contributing ProtBERT Dimensions per PC (Table)")
    st.markdown(
        "<div class='explain-box'>💡 <b>What this shows:</b> "
        "For each of the 15 selected principal components, this table lists the 5 ProtBERT "
        "hidden dimensions with the highest absolute loading weights. A positive loading means "
        "that dimension is associated with DNA-Binding; negative means Non-Binding. "
        "This is the mathematical bridge between raw ProtBERT neurons and the final classification.</div>",
        unsafe_allow_html=True,
    )
    try:
        df_load = pd.read_csv("pca_loadings_top5_per_pc.csv")
        st.dataframe(df_load, use_container_width=True, hide_index=True)
    except FileNotFoundError:
        st.warning("⚠️ pca_loadings_top5_per_pc.csv not found — run pca_transform_analysis.py.")

    st.divider()

    # Row 5: Variance table
    st.subheader("5. Variance Table — data3 Components (Table 3 values for report)")
    st.markdown(
        "<div class='explain-box'>💡 <b>What this shows:</b> "
        "The exact variance figures for each of the 15 SHAP-selected components. "
        "Use these numbers directly in your report's Feature Selection Outcomes table.</div>",
        unsafe_allow_html=True,
    )
    try:
        df_var = pd.read_csv("pca_variance_data3.csv")
        st.dataframe(df_var, use_container_width=True, hide_index=True)
    except FileNotFoundError:
        st.warning("⚠️ pca_variance_data3.csv not found — run pca_transform_analysis.py.")

# ══════════════════════════════════════════
# PAGE 5 — STATISTICAL PROOF
# ══════════════════════════════════════════
elif page == "5. Statistical Proof":
    st.title("Statistical Proof & Analysis")
    st.markdown("Mathematical validation of the pipeline's performance, feature reduction, and data distribution.")
    st.divider()

    st.subheader("1. BERT Performance Analysis (Wilcoxon Signed-Rank Test)")
    st.table(pd.DataFrame({
        "BERT Models Applied":  ["ProtBERT (Baseline)", "Normal BERT", "RoBERTa"],
        "Dimensions":           [1024, 768, 768],
        "Mean CV Score (F1)":   ["0.8771", "0.7574", "0.7610"],
        "Std. Deviation":       ["± 0.0180", "± 0.0157", "± 0.0262"],
        "P-value":              ["— (Reference)", "0.001953 (vs ProtBERT)",
                                  "0.001953 (vs ProtBERT)"],
    }))

    st.divider()
    st.subheader("2. Feature Selection Outcomes")
    st.table(pd.DataFrame({
        "Model Applied":           ["Pearson Correlation", "PCA (83% variance)", "Boruta + SHAP Top-15"],
        "Total Columns Input":     [1024, 1022, 81],
        "Selected Columns Output": [1022, 81, 15],
        "Interpretation": [
            "Removed 2 highly collinear features",
            "Captured 83% of total biological variance in 81 components",
            "15 most impactful components selected by SHAP on SVM",
        ],
    }))

    st.divider()
    st.subheader("3. Data Split Analysis (Chi-Square Test)")
    st.markdown("Validates that stratified splitting preserves class balance across all split ratios.")
    st.table(pd.DataFrame({
        "Data Split Ratio":      ["60:40", "70:30", "75:25", "80:20 (Optimal) 🏆", "90:10"],
        "Chi-Square Estimate":   ["0.0000"] * 5,
        "P-value":               ["1.0000"] * 5,
        "Std. Deviation":        ["± 0.00"] * 5,
        "Interpretation":        ["Fair split (independent)"] * 5,
    }))
    st.info(
        "**Interpretation:** p=1.0 and χ²=0 across all splits confirms scikit-learn's stratified "
        "splitting perfectly preserves the 50/50 class balance. The 80:20 split was selected "
        "following standard ML practice."
    )

# ══════════════════════════════════════════
# PAGE 6 — MODEL PERFORMANCE
# ══════════════════════════════════════════
elif page == "6. Model Performance":
    st.title("Champion Model Selection")
    st.markdown("9 classifiers evaluated on ProtBERT embeddings using 10-Fold Stratified Cross-Validation.")
    st.divider()
    try:
        results_df = pd.read_csv("model_comparison_final_all_metrics.csv")
        st.dataframe(results_df, use_container_width=True, hide_index=True)
    except FileNotFoundError:
        st.warning("model_comparison_final_all_metrics.csv not found.")
    st.divider()
    st.success("**SVM (RBF)** selected as Champion — ROC-AUC 0.9537 on held-out test data. "
               "Generalises better than tree-based models which overfit the training set.")

# ══════════════════════════════════════════
# PAGE 7 — EXPLAINABLE AI
# ══════════════════════════════════════════
elif page == "7. Explainable AI":
    st.title("Explainable AI — SHAP & LIME")
    st.markdown(
        "Understanding *why* the SVM classifies each protein the way it does, "
        "traced all the way back to specific ProtBERT dimensions."
    )
    st.divider()

    # ── SHAP ──────────────────────────────────────────────────
    st.header("Part 1 — SHAP (SHapley Additive exPlanations)")
    st.markdown(
        "SHAP assigns each PCA feature a Shapley value — a fair, game-theory-based measure of "
        "how much that feature pushed the model's output up (toward DNA-Binding) or down "
        "(toward Non-Binding) for every sample in the dataset."
    )

    # 1. Beeswarm
    st.subheader("1. Global Feature Importance — SHAP Beeswarm")
    show_img(
        "shap_summary_plot.png",
        "SHAP Summary Beeswarm — all 15 SHAP-selected PCA features",
        "Each dot is one protein sample. The x-axis shows the SHAP value: positive = pushes "
        "toward DNA-Binding, negative = pushes toward Non-Binding. The colour shows the "
        "feature value (red = high, blue = low). Features at the top have the largest average "
        "impact. PC2 and PC3 have the widest spread, confirming they are the most decisive "
        "components for classification.",
    )

    st.divider()

    # 2. SHAP variance/importance bar
    st.subheader("2. Mean |SHAP| Importance — Annotated with ProtBERT Dimensions")
    show_img(
        "shap_variance_importance.png",
        "SHAP Mean |SHAP| Bar Chart — PCs labelled with top ProtBERT dimensions",
        "Each bar shows the mean absolute SHAP value for one component — how much it moves "
        "the prediction on average. The label shows the PC name AND the dominant ProtBERT "
        "hidden dimensions behind it (e.g. 'PC2 [BERT_717+]'). This traces the decision "
        "chain: raw protein sequence → ProtBERT neuron → principal component → classification.",
    )

    st.divider()

    # 3 & 4. Waterfalls side by side
    st.subheader("3. Per-Sample Waterfall Plots — How a Single Prediction is Built")
    st.markdown(
        "A waterfall starts from the model's **baseline** (average prediction) and stacks "
        "each feature's SHAP contribution until it reaches the final prediction. "
        "Green bars push toward DNA-Binding; red bars push away."
    )
    col_wf1, col_wf2 = st.columns(2)
    with col_wf1:
        show_img(
            "shap_waterfall_dna_binding.png",
            "SHAP Waterfall — DNA-Binding protein example",
            "A cascade of positive (green) contributions from the top PCs collectively drives "
            "the prediction confidently above the decision boundary toward the DNA-Binding class. "
            "Each label also shows the dominant ProtBERT neuron behind that PC.",
        )
    with col_wf2:
        show_img(
            "shap_waterfall_non_binding.png",
            "SHAP Waterfall — Non-Binding protein example",
            "Here the dominant contributions are negative (red), pulling the score below the "
            "decision boundary. The contrast between the two waterfalls proves the model has "
            "learned genuinely different structural signals for each class.",
        )

    st.divider()

    # ── LIME ──────────────────────────────────────────────────
    st.header("Part 2 — LIME (Local Interpretable Model-agnostic Explanations)")
    st.markdown(
        "While SHAP explains the global model, LIME zooms in on **one protein at a time**. "
        "It perturbs the input slightly, observes how the prediction changes, and fits a "
        "simple linear model locally — producing a human-readable list of which features "
        "supported or contradicted the classification."
    )

    # 4. Interactive HTML
    st.subheader("4. LIME Interactive Explanation (DNA-Binding sample)")
    try:
        with open("lime_explanation.html", "r", encoding="utf-8") as f:
            lime_content = f.read()
        wrapped = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
            "html,body{margin:0;padding:14px 18px;background:#ffffff!important;"
            "color:#1e293b!important;font-family:'Segoe UI',Arial,sans-serif;font-size:13px;}"
            "div,section{background:#ffffff!important;color:#1e293b!important;}"
            "p,span,td,th,h1,h2,h3,h4{color:#1e293b!important;}"
            "table{border-collapse:collapse;}"
            "td,th{padding:5px 10px;border:1px solid #cbd5e1!important;color:#1e293b!important;}"
            "svg{width:100%!important;height:auto!important;display:block;}"
            "svg text{fill:#334155!important;}"
            "svg rect.positive{fill:#f97316!important;}"
            "svg rect.negative{fill:#3b82f6!important;}"
            "</style></head><body>"
            + lime_content
            + "<script>document.addEventListener('DOMContentLoaded',function(){"
            "document.querySelectorAll('svg').forEach(function(s){"
            "var w=s.getAttribute('width'),h=s.getAttribute('height');"
            "if(w&&h&&!s.getAttribute('viewBox'))s.setAttribute('viewBox','0 0 '+w+' '+h);"
            "s.removeAttribute('width');s.removeAttribute('height');"
            "s.style.width='100%';s.style.height='auto';});});"
            "</script></body></html>"
        )
        components.html(wrapped, height=540, scrolling=True)
        st.markdown(
            "<div class='explain-box'>💡 <b>What this shows:</b> "
            "The interactive LIME output for the most confidently predicted DNA-Binding protein. "
            "Orange bars = features pushing toward DNA-Binding; blue bars = pushing toward Non-Binding. "
            "Each label shows the PC name, its top ProtBERT dimension, and the percentage of total "
            "variance that PC explains. The probability panel on the left confirms the model's "
            "confidence.</div>",
            unsafe_allow_html=True,
        )
    except FileNotFoundError:
        st.warning("⚠️ lime_explanation.html not found — run runshaplime.py.")

    st.divider()

    # 5 & 6. LIME plots side by side
    st.subheader("5. LIME Feature Bar Charts — DNA-Binding vs Non-Binding")
    st.markdown(
        "Comparing these two plots side-by-side reveals which PC components **flip direction** "
        "between classes — these are the most biologically meaningful features."
    )
    col_lm1, col_lm2 = st.columns(2)
    with col_lm1:
        show_img(
            "lime_plot_dna_binding.png",
            "LIME — DNA-Binding protein",
            "Green bars show features that support the DNA-Binding classification. "
            "Each label shows: PC name, the top ProtBERT dimension driving it (with +/− sign), "
            "and the percentage variance that PC explains. Longer bar = stronger local influence.",
        )
    with col_lm2:
        show_img(
            "lime_plot_non_binding.png",
            "LIME — Non-Binding protein",
            "Red bars show features that support the Non-Binding label. "
            "The combination of PCs used here is completely different from the DNA-Binding example "
            "— confirming the model has learned genuinely distinct structural signatures for each class.",
        )

# ══════════════════════════════════════════
# PAGE 8 — LIVE PREDICTION
# ══════════════════════════════════════════
elif page == "8. Live Prediction":
    st.title("Live Sequence Analysis")
    st.markdown("Paste any amino acid sequence to run it through the full ProtBERT → PCA → SVM pipeline.")
    st.divider()

    col_input, col_info = st.columns([3, 1])
    with col_input:
        user_sequence = st.text_area(
            "Protein Sequence (single-letter amino acid code)",
            height=180,
            placeholder="e.g.  MPNRKYADGEVVMGRWPGSVLYY...",
        )
    with col_info:
        st.markdown("**Tips**")
        st.markdown("""
- Single-letter AA codes only
- Spaces & newlines removed automatically
- Max 1024 tokens (longer truncated)
- No FASTA header needed
        """)

    if st.button("Run Prediction", type="primary"):
        seq = clean_seq(user_sequence)
        if len(seq) < 5:
            st.error("Please enter a valid protein sequence (at least 5 amino acids).")
        else:
            with st.spinner(f"Embedding {len(seq)} amino acids through ProtBERT..."):
                try:
                    label, proba, seq_len, raw, filtered, pca_out, final = predict(user_sequence)
                    st.divider()
                    if label == 1:
                        st.success(f"""
### 🧬 DNA-BINDING PROTEIN
* **Binding confidence:** `{proba[1]*100:.2f}%`
* **Non-binding probability:** `{proba[0]*100:.2f}%`
* **Sequence length:** `{seq_len} aa`
                        """)
                        st.progress(float(proba[1]))
                    else:
                        st.error(f"""
### 🛑 NON-DNA-BINDING PROTEIN
* **Non-binding confidence:** `{proba[0]*100:.2f}%`
* **Binding probability:** `{proba[1]*100:.2f}%`
* **Sequence length:** `{seq_len} aa`
                        """)
                        st.progress(float(proba[0]))

                    with st.expander("Pipeline trace", expanded=False):
                        st.markdown(f"""
| Stage | Shape | Notes |
|-------|-------|-------|
| ProtBERT embedding  | `{raw.shape}`      | Mean pooled |
| Correlation filter  | `{filtered.shape}` | {len(kept_indices)} dims kept |
| StandardScaler      | `{filtered.shape}` | mean=0, std=1 |
| PCA                 | `{pca_out.shape}`  | 83% variance |
| SHAP-15 selection   | `{final.shape}`    | SVM input |
                        """)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    st.divider()
    st.subheader("Example Sequences")
    ex_col1, ex_col2 = st.columns(2)
    with ex_col1:
        st.markdown("**Known DNA-binding protein**")
        st.code(
            "MPNRKYADGEVVMGRWPGSVLYYEVQVTSYDDASHLYTVKYKDGTE"
            "LALKESDIRLQSSFKQRKSQSSSSSPSRRSRSRSRSRSPGRPAKG"
            "RRRSSSHSREHKEDKKKIIQETSLAPPKPSENNTRRYN",
            language=None,
        )
    with ex_col2:
        st.markdown("**Known non-binding (albumin)**")
        st.code(
            "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKAL"
            "VLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKSLHT"
            "LFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPR",
            language=None,
        )

# ══════════════════════════════════════════
# PAGE 9 — BATCH ANALYSIS
# ══════════════════════════════════════════
elif page == "9. Batch Analysis":
    st.title("Batch Sequence Analysis")
    st.markdown("Upload a CSV of protein sequences for bulk prediction, then evaluate against known labels.")
    st.divider()

    def run_batch_predict(df_input, batch_size=8):
        sequences = df_input['sequence'].tolist()
        all_embeddings = []
        progress = st.progress(0.0, text="Embedding sequences...")
        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch   = sequences[i:i + batch_size]
                cleaned = [" ".join(s.upper().replace(" ","").replace("\n","")) for s in batch]
                inputs  = tokenizer(cleaned, return_tensors='pt',
                                    truncation=True, padding=True, max_length=1024)
                outputs = embedding_model(**inputs)
                hidden  = outputs.last_hidden_state
                mask    = inputs['attention_mask'].unsqueeze(-1)
                summed  = torch.sum(hidden * mask, dim=1)
                count   = torch.clamp(mask.sum(dim=1), min=1e-9)
                all_embeddings.append((summed / count).numpy())
                pct = min((i + batch_size) / len(sequences), 1.0)
                progress.progress(pct, text=f"Embedding: {min(i+batch_size,len(sequences))}/{len(sequences)}")
        progress.empty()
        raw_mat  = np.vstack(all_embeddings)
        filt_mat = raw_mat[:, kept_indices]
        if scaler is not None:
            filt_mat = scaler.transform(filt_mat)
        pca_mat  = pca_model.transform(filt_mat)
        fin_mat  = pca_mat[:, boruta_features]
        preds    = svm_model.predict(fin_mat)
        probs    = svm_model.predict_proba(fin_mat)
        df_out   = df_input.copy()
        df_out['Predicted_Class']  = ["DNA-Binding" if p == 1 else "Non-Binding" for p in preds]
        df_out['Binding_Prob']     = probs[:, 1].round(4)
        df_out['NonBinding_Prob']  = probs[:, 0].round(4)
        df_out['Confidence_Score'] = np.max(probs, axis=1).round(4)
        return df_out

    def evaluate(df_result):
        from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                                     classification_report, confusion_matrix)
        y_true = df_result['label'].values
        y_pred = np.array([1 if v == "DNA-Binding" else 0 for v in df_result['Predicted_Class']])
        y_prob = df_result['Binding_Prob'].values
        return (accuracy_score(y_true, y_pred), f1_score(y_true, y_pred),
                roc_auc_score(y_true, y_prob), confusion_matrix(y_true, y_pred),
                classification_report(y_true, y_pred,
                    target_names=["Non-Binding","DNA-Binding"], output_dict=True))

    tab_predict, tab_eval = st.tabs(["▶  Run Batch Prediction", "📊  Evaluate Results"])

    with tab_predict:
        st.subheader("Upload & Predict")
        st.markdown("Upload a CSV with at least a **`sequence`** column. Include **`label`** (0/1) to enable evaluation.")
        col_up, col_cfg = st.columns([2, 1])
        with col_up:
            uploaded = st.file_uploader("Choose CSV file", type=["csv"])
        with col_cfg:
            batch_size = st.selectbox("Batch size", [4, 8, 16, 32], index=1,
                                      help="Lower = less RAM, higher = faster")
        if uploaded:
            df_up = pd.read_csv(uploaded)
            st.caption(f"Loaded: {df_up.shape[0]} rows × {df_up.shape[1]} columns")
            st.dataframe(df_up.head(5), use_container_width=True)
            if 'sequence' not in df_up.columns:
                st.error("CSV must contain a column named **sequence**.")
            elif st.button("Run Batch Prediction", type="primary"):
                df_result = run_batch_predict(df_up, batch_size=int(batch_size))
                st.session_state['batch_result'] = df_result
                st.success(f"Done! {len(df_result)} sequences classified.")
                n_b = (df_result['Predicted_Class'] == "DNA-Binding").sum()
                m1, m2, m3 = st.columns(3)
                m1.metric("DNA-Binding",    n_b)
                m2.metric("Non-Binding",    len(df_result) - n_b)
                m3.metric("Avg Confidence", f"{df_result['Confidence_Score'].mean()*100:.1f}%")
                st.dataframe(df_result[['sequence','Predicted_Class',
                                         'Confidence_Score','Binding_Prob','NonBinding_Prob']],
                             use_container_width=True)
                st.download_button("Download Results CSV",
                                   df_result.to_csv(index=False).encode(),
                                   "batch_predictions_results.csv", "text/csv")

    with tab_eval:
        st.subheader("Evaluate Against True Labels")
        eval_src = st.radio("Source", ["Use results from prediction tab", "Upload CSV"], horizontal=True)
        df_eval  = None
        if eval_src == "Use results from prediction tab":
            if 'batch_result' in st.session_state:
                df_eval = st.session_state['batch_result']
                st.caption(f"In-session: {len(df_eval)} rows")
            else:
                st.info("Run a prediction first, or upload a CSV.")
        else:
            eu = st.file_uploader("Upload results CSV", type=["csv"], key="eval_up")
            if eu:
                df_eval = pd.read_csv(eu)
        if df_eval is not None:
            if 'Binding_Prob' not in df_eval.columns and 'Confidence_Score' in df_eval.columns:
                df_eval['Binding_Prob'] = [
                    c if p == "DNA-Binding" else 1 - c
                    for p, c in zip(df_eval['Predicted_Class'], df_eval['Confidence_Score'])
                ]
            if {'label','Predicted_Class','Binding_Prob'} - set(df_eval.columns):
                st.error("Missing required columns: label, Predicted_Class, Binding_Prob")
            else:
                acc, f1, roc, cm, report = evaluate(df_eval)
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{acc*100:.2f}%")
                c2.metric("F1 Score", f"{f1:.4f}")
                c3.metric("ROC-AUC",  f"{roc:.4f}")
                st.divider()
                cm_df = pd.DataFrame(cm,
                    index=["True Non-Binding","True DNA-Binding"],
                    columns=["Pred Non-Binding","Pred DNA-Binding"])
                st.dataframe(cm_df, use_container_width=True)
                col_tn, col_fp, col_fn, col_tp = st.columns(4)
                col_tn.metric("True Negatives",  cm[0][0])
                col_fp.metric("False Positives", cm[0][1], delta=f"-{cm[0][1]}", delta_color="inverse")
                col_fn.metric("False Negatives", cm[1][0], delta=f"-{cm[1][0]}", delta_color="inverse")
                col_tp.metric("True Positives",  cm[1][1])
                st.divider()
                st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)
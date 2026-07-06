"""
batch_analysis.py
=================
Batch DNA-binding prediction using ProtBERT → Correlation filter → PCA → SVM.
Output CSV contains per-sequence predictions + confidence scores.

Usage:
    python3 batch_analysis.py
    (edit INPUT_FILE and BATCH_SIZE below as needed)
"""

import pandas as pd
import numpy as np
import joblib
import torch
import warnings
from transformers import BertTokenizer, BertModel
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────
INPUT_FILE  = "data_2500.csv"               # must have a 'sequence' column
OUTPUT_FILE = "batch_predictions_results.csv"
BATCH_SIZE  = 8                             # lower to 4 if RAM is limited

print("=" * 55)
print("  DNA Binding Batch Processor (ProtBERT)")
print("=" * 55)

# ── 1. Load models ────────────────────────────────────────────
print("\n[1/4] Loading ProtBERT and pipeline artifacts...")
MODEL_NAME      = "Rostlab/prot_bert"
tokenizer       = BertTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
embedding_model = BertModel.from_pretrained(MODEL_NAME)
embedding_model.eval()

pca_model                = joblib.load("saved_pca_model.pkl")
selected_boruta_features = joblib.load("saved_boruta_features.pkl")
svm_model                = joblib.load("saved_svm_champion.pkl")

try:
    kept_indices = np.array(joblib.load("saved_correlation_indices.pkl"))
except FileNotFoundError:
    print("     saved_correlation_indices.pkl not found — using all 1024 dims")
    kept_indices = np.arange(1024)

print(f"     Pipeline: 1024 → {len(kept_indices)} → "
      f"{pca_model.n_components_} → SVM")

# ── 2. Load input data ────────────────────────────────────────
print(f"\n[2/4] Loading {INPUT_FILE} ...")
try:
    df = pd.read_csv(INPUT_FILE)
    if 'sequence' not in df.columns:
        raise ValueError("CSV must have a column named 'sequence'.")
except Exception as e:
    print(f"ERROR: {e}")
    exit(1)

print(f"     {len(df)} sequences loaded.")

# ── 3. Batch embedding ────────────────────────────────────────
print(f"\n[3/4] Embedding in batches of {BATCH_SIZE}...")
all_embeddings = []

with torch.no_grad():
    for i in range(0, len(df), BATCH_SIZE):
        batch_seqs = df['sequence'].iloc[i:i + BATCH_SIZE].tolist()
        clean = [" ".join(s.upper().replace(" ", "").replace("\n", ""))
                 for s in batch_seqs]
        inputs = tokenizer(clean, return_tensors='pt',
                           truncation=True, padding=True, max_length=1024)
        outputs = embedding_model(**inputs)

        hidden = outputs.last_hidden_state                      # (B, seq, 1024)
        mask   = inputs['attention_mask'].unsqueeze(-1)         # (B, seq, 1)
        summed = torch.sum(hidden * mask, dim=1)                # (B, 1024)
        count  = torch.clamp(mask.sum(dim=1), min=1e-9)
        all_embeddings.append((summed / count).numpy())         # (B, 1024)

        done = min(i + BATCH_SIZE, len(df))
        if done % 100 == 0 or done == len(df):
            print(f"     {done} / {len(df)} sequences embedded")

# ── 4. Vectorised prediction pipeline ────────────────────────
print(f"\n[4/4] Running PCA and SVM on {len(df)} sequences...")
raw_matrix      = np.vstack(all_embeddings)           # (N, 1024)
filtered_matrix = raw_matrix[:, kept_indices]         # (N, n_kept)
pca_matrix      = pca_model.transform(filtered_matrix)  # (N, n_pca)
final_matrix    = pca_matrix[:, selected_boruta_features]  # (N, n_boruta)

predictions   = svm_model.predict(final_matrix)
probabilities = svm_model.predict_proba(final_matrix)

# ── 5. Save results ───────────────────────────────────────────
df['Predicted_Class']  = ["DNA-Binding" if p == 1 else "Non-Binding"
                           for p in predictions]
df['Binding_Prob']     = probabilities[:, 1].round(4)
df['NonBinding_Prob']  = probabilities[:, 0].round(4)
df['Confidence_Score'] = np.max(probabilities, axis=1).round(4)

df.to_csv(OUTPUT_FILE, index=False)

# Summary
n_bind    = (df['Predicted_Class'] == "DNA-Binding").sum()
n_nonbind = (df['Predicted_Class'] == "Non-Binding").sum()
avg_conf  = df['Confidence_Score'].mean()

print("\n" + "=" * 55)
print(f"  Results saved to: {OUTPUT_FILE}")
print("=" * 55)
print(f"  Total sequences  : {len(df)}")
print(f"  DNA-Binding      : {n_bind}  ({n_bind/len(df)*100:.1f}%)")
print(f"  Non-Binding      : {n_nonbind}  ({n_nonbind/len(df)*100:.1f}%)")
print(f"  Avg Confidence   : {avg_conf*100:.2f}%")
print("=" * 55)
print(f"\nNext: run  python3 batcheval.py  to evaluate against true labels.")
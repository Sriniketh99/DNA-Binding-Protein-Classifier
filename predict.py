"""
predict.py — DNA Binding Protein Classifier
============================================
Uses Rostlab/prot_bert (1024-dim, mean pooling).

Updated pipeline (data3.csv = original ProtBERT features, NOT PCA vectors):

  new sequence
    → ProtBERT mean-pool          (1024-dim)
    → correlation filter          (saved_correlation_indices.pkl)
    → extract data3 features      (saved_data3_feature_indices.pkl)
    → StandardScaler              (saved_data3_scaler.pkl)
    → SVM                         (saved_svm_champion.pkl)

NOTE: PCA is NOT applied at inference — it was used only for feature
      discovery during training. The final model predicts directly from
      the Boruta-selected ProtBERT embedding dimensions.
"""

import numpy as np
import joblib
import torch
import warnings
warnings.filterwarnings('ignore')

from transformers import BertTokenizer, BertModel

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD ALL SAVED ARTIFACTS
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  DNA Binding Protein Classifier (ProtBERT + SVM)")
print("=" * 60)

print("\n[1/5] Loading ProtBERT (Rostlab/prot_bert)...")
MODEL_NAME      = "Rostlab/prot_bert"
tokenizer       = BertTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
embedding_model = BertModel.from_pretrained(MODEL_NAME)
embedding_model.eval()

print("[2/5] Loading pipeline artefacts...")
corr_indices    = np.array(joblib.load("saved_correlation_indices.pkl"))
data3_feat_idx  = np.array(joblib.load("saved_data3_feature_indices.pkl"))
data3_feat_names = joblib.load("saved_data3_feature_names.pkl")
scaler          = joblib.load("saved_data3_scaler.pkl")
svm             = joblib.load("saved_svm_champion.pkl")

print(f"      Correlation filter : keeps {len(corr_indices)} of 1024 dims")
print(f"      Data3 features     : {len(data3_feat_idx)} ProtBERT dims  → {data3_feat_names}")
print(f"\n[OK] Pipeline ready.")
print(f"     1024 → {len(corr_indices)} → {len(data3_feat_idx)} → SVM")
print("-" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 2. PROTBERT MEAN POOLING
#    Mirrors exactly how data.csv embeddings were generated:
#    - uppercase sequence
#    - space-separated amino acids
#    - mean-pool with attention mask
#    - max_length=1024
# ─────────────────────────────────────────────────────────────────────────────
def get_protbert_embedding(sequence: str) -> np.ndarray:
    """Returns shape (1, 1024) mean-pooled embedding."""
    clean  = sequence.upper().replace(" ", "").replace("\n", "")
    spaced = " ".join(clean)
    inputs = tokenizer(spaced, return_tensors='pt',
                       truncation=True, padding=True, max_length=1024)
    with torch.no_grad():
        outputs = embedding_model(**inputs)

    hidden  = outputs.last_hidden_state          # (1, seq_len, 1024)
    mask    = inputs['attention_mask'].unsqueeze(-1).float()  # (1, seq_len, 1)
    summed  = torch.sum(hidden * mask, dim=1)    # (1, 1024)
    count   = torch.clamp(mask.sum(dim=1), min=1e-9)
    return (summed / count).numpy()              # (1, 1024)


# ─────────────────────────────────────────────────────────────────────────────
# 3. FULL PREDICTION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def predict_new_protein(sequence: str):
    """
    Returns
    -------
    pred  : int   (1 = DNA-Binding, 0 = Non-Binding)
    proba : array (shape 2, [P(non-binding), P(dna-binding)])
    """
    sequence = sequence.strip().upper()
    print(f"\n  Analyzing ({len(sequence)} aa): {sequence[:35]}...")

    # Step 1 — ProtBERT embedding          (1, 1024)
    raw = get_protbert_embedding(sequence)

    # Step 2 — Correlation filter          (1, N_corr)
    filtered = raw[:, corr_indices]

    # Step 3 — Extract data3 feature dims  (1, N_data3)
    features = filtered[:, data3_feat_idx]

    # Step 4 — StandardScaler              (1, N_data3)
    features_scaled = scaler.transform(features)

    # Step 5 — SVM predict
    pred  = svm.predict(features_scaled)[0]
    proba = svm.predict_proba(features_scaled)[0]

    return int(pred), proba


# ─────────────────────────────────────────────────────────────────────────────
# 4. RESULT DISPLAY
# ─────────────────────────────────────────────────────────────────────────────
def print_result(sequence: str, label: int, probs: np.ndarray):
    print("\n" + "=" * 60)
    print("                   FINAL VERDICT")
    print("=" * 60)
    print(f"  Sequence : {sequence[:50]}...")
    print(f"  Length   : {len(sequence)} amino acids")
    print("-" * 60)
    if label == 1:
        print("  Result      :  ✅  DNA-BINDING PROTEIN")
        print(f"  Confidence  :  {probs[1] * 100:.2f}%  (DNA-Binding)")
        print(f"  Other class :  {probs[0] * 100:.2f}%  (Non-Binding)")
    else:
        print("  Result      :  ❌  NON-DNA-BINDING PROTEIN")
        print(f"  Confidence  :  {probs[0] * 100:.2f}%  (Non-Binding)")
        print(f"  Other class :  {probs[1] * 100:.2f}%  (DNA-Binding)")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN — test sequences
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    tests = {
        "Known DNA-binding (p53 fragment)": (
            "MPNRKYADGEVVMGRWPGSVLYYEVQVTSYDDASHLYTVKYKDGTELALKESDIRLQSSFKQRK"
            "SQSSSSSPSRRSRSRSRSRSPGRPAKGRRRSSSHSREHKEDKKKIIQETSLAPPKPSENNTRRYN"
            "GEPDSTERNDTSSKLLEQQKLKPDVEMERVLDQYSLRSRREEKKKEEIYAEKKIFEAIKTPEKPS"
        ),
        "Known Non-Binding (albumin)": (
            "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFED"
            "HVKLVNEVTEFAKTCVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNEC"
            "FLQHKDDNPNLPRLVRPEVDVMCTAFHDNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKA"
        ),
    }

    print("\n[3/5] Loading complete. Running test predictions...\n")

    for name, seq in tests.items():
        print(f"{'─'*60}")
        print(f"  Test: {name}")
        lbl, probs = predict_new_protein(seq)
        print_result(seq, lbl, probs)

    print("\n\nTo predict your own protein:")
    print("  from predict import predict_new_protein, print_result")
    print("  label, probs = predict_new_protein('MSEQ...')")
    print("  print_result('MSEQ...', label, probs)")

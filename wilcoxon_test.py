import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from scipy.stats import wilcoxon
import warnings

warnings.filterwarnings('ignore')

print("Loading all three embedding datasets...")

# 1. Load the datasets (Using your exact filenames)
df_protbert = pd.read_csv("dataset_1_bert_master.csv")
df_roberta = pd.read_csv("dataset_TRUE_roberta.csv")
df_normal_bert = pd.read_csv("dataset_3_normal_bert_master.csv")

# Ensure labels align 
y = df_protbert['label'].values

# 2. Extract Features
X_protbert = df_protbert.drop(columns=['uniprot_id', 'label'], errors='ignore').values
X_roberta = df_roberta.drop(columns=['uniprot_id', 'label'], errors='ignore').values
X_normal_bert = df_normal_bert.drop(columns=['uniprot_id', 'label'], errors='ignore').values

# 3. Setup the Evaluator
clf = XGBClassifier(eval_metric='logloss', random_state=42)
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# 4. Gather 10-Fold F1 Scores for all three models
print("\n🚀 Running 10-Fold Cross-Validation for Normal BERT...")
normal_bert_f1 = cross_val_score(clf, X_normal_bert, y, cv=cv, scoring='f1')
print(f"Normal BERT Mean F1: {np.mean(normal_bert_f1):.4f}")

print("\n🚀 Running 10-Fold Cross-Validation for ProtBERT...")
protbert_f1 = cross_val_score(clf, X_protbert, y, cv=cv, scoring='f1')
print(f"ProtBERT Mean F1: {np.mean(protbert_f1):.4f}")

print("\n🚀 Running 10-Fold Cross-Validation for RoBERTa...")
roberta_f1 = cross_val_score(clf, X_roberta, y, cv=cv, scoring='f1')
print(f"RoBERTa Mean F1: {np.mean(roberta_f1):.4f}")

# 5. Perform the 3 Pairwise Wilcoxon Tests
print("\n" + "="*60)
print("     TRUE WILCOXON SIGNED-RANK TEST (PAIRWISE PERFORMANCE)")
print("="*60)

def evaluate_wilcoxon(name1, scores1, name2, scores2):
    stat, p_value = wilcoxon(scores1, scores2)
    print(f"\n🔬 {name1} vs {name2}:")
    print(f"   Statistic: {stat}")
    print(f"   P-Value  : {p_value:.6f}")
    
    if p_value < 0.05:
        # We need to see WHICH one is better to print the correct conclusion
        winner = name1 if np.mean(scores1) > np.mean(scores2) else name2
        print(f"   ✅ RESULT: STATISTICALLY SIGNIFICANT (p < 0.05)")
        print(f"   Conclusion: {winner} is mathematically proven to be superior.")
    else:
        print(f"   ❌ RESULT: NOT SIGNIFICANT (p >= 0.05)")
        print("   Conclusion: No mathematically significant difference between the two.")

# Test 1: Normal BERT vs ProtBERT
evaluate_wilcoxon("Normal BERT", normal_bert_f1, "ProtBERT", protbert_f1)

# Test 2: ProtBERT vs RoBERTa
evaluate_wilcoxon("ProtBERT", protbert_f1, "RoBERTa", roberta_f1)

# Test 3: Normal BERT vs RoBERTa
evaluate_wilcoxon("Normal BERT", normal_bert_f1, "RoBERTa", roberta_f1)

print("\n" + "="*60)
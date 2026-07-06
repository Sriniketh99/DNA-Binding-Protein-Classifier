import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve
import warnings

warnings.filterwarnings('ignore')

embedding_files = {
    "ProtBERT": "dataset_1_bert_master.csv",
    "RoBERTa": "dataset_TRUE_roberta.csv",
    "Normal BERT": "dataset_3_normal_bert_master.csv"
}

# 1. Swapped judge to Random Forest to avoid the XGBoost 2.0.3 version clash
judge_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
encoder = LabelEncoder()

best_score = 0
best_name = ""
best_df = None

# --- NEW: Initialize the Matplotlib Plot ---
plt.figure(figsize=(10, 8))
colors = {"ProtBERT": "#2563eb", "RoBERTa": "#16a34a", "Normal BERT": "#dc2626"}

print("🎯 Starting Embedding Selection based on ROC-AUC...\n")

for name, file_path in embedding_files.items():
    try:
        print(f"Loading {file_path} ({name})...")
        
        # 2. FIXED: Added 'python' engine and 'skip' to bypass corrupted rows in dataset_3
        df = pd.read_csv(file_path, engine='python', on_bad_lines='skip').dropna()
        
        X = df.drop(columns=['uniprot_id', 'sequence', 'label'], errors='ignore').values
        y = encoder.fit_transform(df['label'].values)
        
        # Get standard Cross-Validation ROC-AUC score
        roc_auc_scores = cross_val_score(judge_model, X, y, cv=cv_strategy, scoring='roc_auc', error_score='raise')
        mean_roc_auc = np.mean(roc_auc_scores)
        
        print(f"✅ {name} ROC-AUC: {mean_roc_auc:.4f}\n")
        
        # --- NEW: Get out-of-fold probabilities to plot the ROC Curve ---
        y_probas = cross_val_predict(judge_model, X, y, cv=cv_strategy, method='predict_proba')
        
        # Calculate False Positive Rate (FPR) and True Positive Rate (TPR)
        fpr, tpr, _ = roc_curve(y, y_probas[:, 1])
        
        # Plot this specific model's curve
        plt.plot(fpr, tpr, lw=2.5, color=colors[name], label=f'{name} (AUC = {mean_roc_auc:.4f})')
        
        if mean_roc_auc > best_score:
            best_score = mean_roc_auc
            best_name = name
            best_df = df
            
    except FileNotFoundError:
        print(f"❌ Error: Could not find {file_path}. Make sure it is in the same folder!\n")
    except Exception as e:
        print(f"❌ Error while grading {name}: {e}\n")

# --- NEW: Finalize and Save the ROC-AUC Plot ---
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random Guessing (AUC = 0.5000)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)', fontsize=12)
plt.ylabel('True Positive Rate (TPR)', fontsize=12)
plt.title('ROC-AUC Comparison: Embedding Architectures', fontsize=16, fontweight='bold')
plt.legend(loc="lower right", fontsize=12)
plt.grid(alpha=0.3)

plt.savefig("roc_auc_comparison.png", dpi=300, bbox_inches='tight')
plt.close()

if best_df is not None:
    print("="*60)
    print(f"🏆 WINNER: {best_name} (ROC-AUC: {best_score:.4f})")
    print("="*60)
    
    best_df.to_csv("best_embedding.csv", index=False)
    print("\n💾 Saved the winning dataset as 'best_embedding.csv'")
    print("📈 Saved the ROC curve plot as 'roc_auc_comparison.png'")
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
import warnings

# Hide the harmless XGBoost warnings for a clean terminal output
warnings.filterwarnings('ignore')

# 1. Dictionary of all your datasets
datasets = {
    "ProtBERT": "dataset_1_bert_master.csv",
    "RoBERTa": "dataset_TRUE_roberta.csv",
    "Normal BERT": "dataset_3_normal_bert_master.csv"
}

# 2. Dictionary of all your classifiers
classifiers = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='rbf', random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

# 10-Fold Cross Validation Setup
cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

print("🚀 Starting Master Evaluation Pipeline...\n")
print("="*50)

# 3. The Master Loop
# This will go through ProtBERT, then RoBERTa, then Normal BERT
for dataset_name, file_name in datasets.items():
    print(f"Loading {dataset_name} features from '{file_name}'...")
    
    try:
        df = pd.read_csv(file_name)
    except FileNotFoundError:
        print(f"⚠️ Could not find {file_name}. Make sure it is in the same folder!\n")
        continue
        
    X = df.drop(columns=['uniprot_id', 'label']).values
    y = df['label'].values
    
    print(f"Evaluating {dataset_name} ({X.shape[1]} dimensions):")
    
    # Test all three classifiers on the current dataset
    for clf_name, clf in classifiers.items():
        # Run 10-Fold CV
        f1_scores = cross_val_score(clf, X, y, cv=cv_strategy, scoring='f1')
        
        # Calculate Mean and Std Dev
        mean_f1 = np.mean(f1_scores)
        std_f1 = np.std(f1_scores)
        
        print(f"  ➜ {clf_name:15}: F1 Score = {mean_f1:.4f} ± {std_f1:.4f}")
        
    print("="*50)

print("\n✅ All Evaluations Complete!")
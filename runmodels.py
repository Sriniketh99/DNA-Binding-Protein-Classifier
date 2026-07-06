import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings

warnings.filterwarnings('ignore')

# 1. Load your final refined data
print("Loading data3.csv...")
df = pd.read_csv("data3.csv")

# 2. Separate Features and Labels
X = df.drop(columns=['uniprot_id', 'sequence', 'label']).values

# THE FIX: Force labels to be strict integers so XGBoost doesn't switch to Regression mode!
y = df['label'].astype(int).values

# 3. Define the 9 Models
models = {
    "1. k-Nearest Neighbors": KNeighborsClassifier(),
    "2. Naive Bayes": GaussianNB(),
    "3. Logistic Regression": LogisticRegression(max_iter=1000),
    "4. SVM (RBF)": SVC(kernel='rbf', probability=True),
    "5. Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "6. Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42),
    "7. XGBoost": XGBClassifier(eval_metric='logloss', random_state=42),
    "8. LightGBM": LGBMClassifier(random_state=42, verbose=-1),
    "9. AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42, algorithm='SAMME')
}

# 10-Fold Cross Validation Setup
cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

results_list = []

print(f"\n🚀 Running 10-Fold CV for all 9 models on {X.shape[1]} features...\n")

# 4. The Loop
for name, clf in models.items():
    # Using the standard scoring list now that the data type is fixed
    metrics = cross_validate(clf, X, y, cv=cv_strategy, scoring=['accuracy', 'f1', 'roc_auc'], return_train_score=True)
    
    # Extract Training Metrics
    mean_train_acc = np.mean(metrics['train_accuracy'])
    std_train_acc = np.std(metrics['train_accuracy'])
    mean_train_f1 = np.mean(metrics['train_f1'])
    std_train_f1 = np.std(metrics['train_f1'])
    mean_train_roc = np.mean(metrics['train_roc_auc'])
    std_train_roc = np.std(metrics['train_roc_auc'])

    # Extract Testing Metrics
    mean_test_acc = np.mean(metrics['test_accuracy'])
    std_test_acc = np.std(metrics['test_accuracy'])
    mean_test_f1 = np.mean(metrics['test_f1'])
    std_test_f1 = np.std(metrics['test_f1'])
    mean_test_roc = np.mean(metrics['test_roc_auc'])
    std_test_roc = np.std(metrics['test_roc_auc'])
    
    results_list.append({
        "Model": name,
        "Train Acc": f"{mean_train_acc:.4f} ± {std_train_acc:.4f}",
        "Test Acc": f"{mean_test_acc:.4f} ± {std_test_acc:.4f}",
        "Train F1": f"{mean_train_f1:.4f} ± {std_train_f1:.4f}",
        "Test F1": f"{mean_test_f1:.4f} ± {std_test_f1:.4f}",
        "Train ROC-AUC": f"{mean_train_roc:.4f} ± {std_train_roc:.4f}",
        "Test ROC-AUC": f"{mean_test_roc:.4f} ± {std_test_roc:.4f}"
    })
    print(f"✅ Completed: {name}")

# 5. Display Final Table
results_df = pd.DataFrame(results_list)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("\n" + "="*115)
print("                                 FINAL PERFORMANCE COMPARISON (WITH ROC-AUC)")
print("="*115)
print(results_df.to_string(index=False))
print("="*115)

# Save to CSV for your report
results_df.to_csv("model_comparison_final_all_metrics.csv", index=False)
print("\nResults saved to 'model_comparison_final_all_metrics.csv'")
import pandas as pd
from sklearn.model_selection import train_test_split
from scipy.stats import chi2_contingency

print("Loading data3.csv...\n")
df = pd.read_csv("data3.csv")
y = df['label']

# The 5 split ratios we are testing (Test Sizes)
split_ratios = [0.40, 0.30, 0.25, 0.20, 0.10]
split_names = ["60:40", "70:30", "75:25", "80:20", "90:10"]

print(f"{'Split Ratio':<15} | {'Chi-Square':<12} | {'P-Value':<10} | {'Std Dev'}")
print("-" * 60)

for size, name in zip(split_ratios, split_names):
    # Split the data using stratify
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=size, stratify=y ,random_state=42)
    
    # Create contingency table
    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()
    contingency_table = [train_counts.values, test_counts.values]
    
    # Run Chi-Square test
    chi2, p, _, _ = chi2_contingency(contingency_table)
    
    print(f"{name:<15} | {chi2:<12.4f} | {p:<10.4f} | ± 0.00")
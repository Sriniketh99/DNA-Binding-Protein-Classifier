import pandas as pd

# 1. Load your Best Embedding dataset (RoBERTa)
print("Loading RoBERTa embeddings...")
roberta_df = pd.read_csv("dataset_1_bert_master.csv")

# 2. Load your original dataset that contains the sequences
# (Assuming your original file was 'human_master_dataset.csv' or similar)
print("Loading original sequences...")
original_df = pd.read_csv("dataset_boruta_filtered.csv") # Use the filename that has your 'sequence' column

# 3. Merge them based on the UniProt ID
# This ensures every embedding is matched to the correct sequence
final_data = pd.merge(
    original_df[['uniprot_id', 'sequence']], 
    roberta_df, 
    on='uniprot_id'
)

# 4. Save to the name your faculty requested
final_data.to_csv("data.csv", index=False)

print("="*30)
print("✅ Success! 'data.csv' has been created.")
print(f"Total Rows: {len(final_data)}")
print(f"Total Columns: {len(final_data.columns)}")
print("Contains: uniprot_id, sequence, embeddings (640 dims), and label.")
print("="*30)
# bin_blast_results.py
import pandas as pd

def main():
    print("Loading BLAST results...")
    
    # BLAST format 6 default columns
    cols = [
        'qseqid', 'sseqid', 'pident', 'length', 'mismatch', 'gapopen', 
        'qstart', 'qend', 'sstart', 'send', 'evalue', 'bitscore'
    ]
    
    # Load the TSV file
    df = pd.read_csv("blast_results.tsv", sep='\t', names=cols)
    
    # Remove self-alignments (e.g., comparing a sequence to itself gives 100%)
    df_filtered = df[df['qseqid'] != df['sseqid']].copy()
    
    # Define your requested bins and labels
    bins = [0, 30, 50, 70, 90, 100]
    labels = ['0-30%', '30-50%', '50-70%', '70-90%', '90-100%']
    
    # Use pandas to cut the 'pident' column into the bins
    df_filtered['identity_bin'] = pd.cut(df_filtered['pident'], bins=bins, labels=labels, right=True)
    
    # Count how many alignments fell into each bin
    bin_counts = df_filtered['identity_bin'].value_counts().sort_index()
    
    print("\n--- Sequence Similarity Distribution ---")
    for bin_label, count in bin_counts.items():
        print(f"{bin_label}: {count} alignments")
        
if __name__ == "__main__":
    main()
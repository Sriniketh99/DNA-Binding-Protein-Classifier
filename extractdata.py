import requests
import pandas as pd
from io import StringIO

def fetch_uniprot_data(query, limit):
    """
    Fetches protein data from UniProt using the /stream endpoint, 
    but safely closes the connection line-by-line once the limit is reached.
    """
    print(f"Fetching {limit} sequences for query: {query}...")
    
    url = "https://rest.uniprot.org/uniprotkb/stream"
    params = {
        "query": query,
        "format": "tsv",
        "fields": "accession,protein_name,sequence,length"
    }
    
    try:
        # stream=True prevents requests from downloading the whole file into RAM at once
        response = requests.get(url, params=params, stream=True)
        response.raise_for_status() # Check for HTTP errors
        
        lines = []
        # iter_lines yields lines as they arrive over the network
        for line in response.iter_lines(decode_unicode=True):
            if line:
                lines.append(line)
                # +1 to account for the TSV header row
                if len(lines) > limit:
                    break
        
        # VERY IMPORTANT: Explicitly close the connection so UniProt stops sending data
        response.close()
        
        # Convert the captured text lines back into a Pandas DataFrame
        raw_data = "\n".join(lines)
        df = pd.read_csv(StringIO(raw_data), sep='\t')
        
        # Ensure we drop any rows that might have a missing sequence
        if 'Sequence' in df.columns:
            df = df.dropna(subset=['Sequence'])
            
        return df

    except requests.exceptions.RequestException as e:
        print(f"Failed to fetch data. Error: {e}")
        return None

def save_as_fasta(df, filename):
    """
    Converts a dataframe to FASTA format, which CD-HIT requires.
    """
    with open(filename, 'w') as f:
        for _, row in df.iterrows():
            # UniProt TSV headers for our fields are 'Entry', 'Protein names', and 'Sequence'
            accession = row.get('Entry', 'Unknown')
            name = str(row.get('Protein names', 'Unknown')).replace(" ", "_") 
            sequence = row.get('Sequence', '')
            
            if sequence:
                f.write(f">{accession}|{name}\n")
                f.write(f"{sequence}\n")
            
    print(f"Success! Saved {len(df)} sequences to '{filename}'.")

def main():
    extraction_limit = 10000 
    
    # ---------------------------------------------------------
    # 1. Fetch & Save DNA-Binding Proteins
    # ---------------------------------------------------------
    dna_query = "(keyword:KW-0238) AND (reviewed:true)"
    df_dna = fetch_uniprot_data(dna_query, extraction_limit)
    
    if df_dna is not None:
        save_as_fasta(df_dna, "dna_binding_raw.fasta")

    # ---------------------------------------------------------
    # 2. Fetch & Save Non-DNA-Binding Proteins
    # ---------------------------------------------------------
    non_dna_query = "NOT (keyword:KW-0238) AND (reviewed:true)"
    df_non_dna = fetch_uniprot_data(non_dna_query, extraction_limit)
    
    if df_non_dna is not None:
        save_as_fasta(df_non_dna, "non_dna_binding_raw.fasta")

if __name__ == "__main__":
    main()
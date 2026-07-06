# DNA-Binding Protein Classifier

A bioinformatics machine learning pipeline to classify human proteins as **DNA-binding** or **non-binding**, using protein language model embeddings (ProtBERT, RoBERTa, Normal BERT), dimensionality reduction, and interpretable ML. Includes a Streamlit web app for single-sequence and batch prediction.

## Overview

Proteins sourced from UniProt are encoded as 1024-dimensional embeddings using `Rostlab/prot_bert`. A rigorous feature engineering pipeline (correlation filtering → PCA → Boruta feature selection) reduces these to a compact, biologically meaningful feature set, which is then used to train and compare multiple classifiers. The final model is an SVM, chosen for best performance, and is deployed with SHAP and LIME explanations.

## Pipeline

The project follows a linear pipeline with clearly staged intermediate files:

```
UniProt API
    ↓  extractdata.py
raw protein sequences
    ↓  (embed with prot_bert externally)
data.csv  (1024-dim ProtBERT embeddings, uniprot_id, sequence, label)
    ↓  corellation_pca.py
data1.csv  (correlation filter at 0.85 threshold)
    ↓  corellation_pca.py
data2.csv  (PCA, retaining 83% variance)
    ↓  makedata3.py
data3.csv  (Boruta-selected original ProtBERT dimensions — NOT PCA vectors)
    ↓  runmodels.py
model_comparison_final_all_metrics.csv (10-fold CV results for 9 classifiers)
    ↓  runshaplime.py
SHAP & LIME explanation plots
    ↓  predict.py / app.py
Prediction on new sequences
```

## Project Structure

```
.
├── extractdata.py                        # Fetches protein sequences from UniProt API
├── corellation_pca.py                    # Correlation filter → data1.csv; PCA → data2.csv; saves scaler & PCA models
├── makedata3.py                          # Extracts original ProtBERT dims behind SHAP-selected PCs → data3.csv
├── borutacode.py                         # Boruta feature selection on PCA-filtered features
├── bestembeddings.py                     # Compares ProtBERT vs RoBERTa vs Normal BERT with 5-fold CV
├── wilcoxon_test.py                      # Wilcoxon signed-rank test to validate embedding choice statistically
├── runmodels.py                          # 10-fold stratified CV on 9 classifiers; saves comparison CSV
├── runshaplime.py                        # SHAP + LIME explanations on the trained SVM
├── generate_plots.py                     # Generates all 8 publication plots (PCA, SHAP, LIME, variance)
├── transform.py                          # PCA component loading analysis (which ProtBERT dims drive each PC)
├── chisquare.py                          # Chi-square test for class balance across train/test splits
├── mean_and_std.py                       # Cross-validates RF, SVM, XGBoost across all three embedding sets
├── blastresults.py                       # Bins BLAST results by sequence identity to check dataset redundancy
├── predict.py                            # Single-sequence inference script
├── batch_analysis.py                     # Batch prediction with confidence scores → CSV output
├── batcheval.py                          # Evaluates batch prediction results against true labels
├── app.py                                # Streamlit web app (single + batch prediction, SHAP/LIME visuals)
│
├── data.csv                              # Raw dataset: uniprot_id, sequence, 1024-dim ProtBERT embeddings, label
├── data1.csv                             # After correlation filter
├── data2.csv                             # After PCA
├── data3.csv                             # Final feature set (Boruta-selected ProtBERT dims)
├── dataset_1_bert_master.csv             # ProtBERT embeddings (full)
├── dataset_3_normal_bert_master.csv      # Normal BERT embeddings
├── dataset_TRUE_roberta.csv              # RoBERTa embeddings
├── final_ml_dataset_focused_with_seq.csv # Final dataset with sequences for inference
├── best_embedding.csv                    # Embedding comparison results
├── model_comparison_final_all_metrics.csv # 10-fold CV metrics for all classifiers
├── batch_test_100.csv                    # Sample batch input for testing
├── blast_results.tsv                     # BLAST pairwise alignment output for redundancy check
│
└── *.png                                 # Saved plots (SHAP, LIME, PCA, ROC-AUC comparison)
```

## Feature Engineering

The pipeline is carefully designed so that the final model uses **original ProtBERT dimensions**, not PCA vectors — PCA is used only as an intermediate step for feature discovery:

1. **Correlation filter** (`corellation_pca.py`) — removes features with pairwise Pearson correlation > 0.85, reducing 1024 dims to a smaller set saved as `data1.csv`.
2. **PCA** (`corellation_pca.py`) — retains components explaining 83% cumulative variance; the component loading matrix is saved for step 3.
3. **SHAP-driven feature extraction** (`makedata3.py`) — SHAP identifies the most important PCs; for each of those PCs, the original ProtBERT dimensions with the highest absolute loadings are extracted. The union of these original dimensions forms `data3.csv`.
4. **Boruta feature selection** (`borutacode.py`) — further confirms and refines the feature set from `data3.csv`.

At inference time, the pipeline is: `new sequence → ProtBERT → correlation filter → extract data3 features → StandardScaler → SVM`. No PCA is applied.

## Models Evaluated

`runmodels.py` benchmarks 9 classifiers using stratified 10-fold cross-validation on `data3.csv`:

k-Nearest Neighbors, Naive Bayes, Logistic Regression, SVM (RBF kernel), Random Forest, Extra Trees, AdaBoost, XGBoost, LightGBM

Results (accuracy, F1, ROC-AUC with standard deviations) are saved to `model_comparison_final_all_metrics.csv`. SVM was selected as the final model.

## Embedding Comparison

`bestembeddings.py` and `wilcoxon_test.py` compare three protein language model embeddings — ProtBERT, RoBERTa, and Normal BERT — using 10-fold cross-validation. A Wilcoxon signed-rank test confirms whether the difference between the best-performing embedding and the others is statistically significant.

## Explainability

`runshaplime.py` generates both SHAP and LIME explanations for the trained SVM, reporting feature importances both in terms of PC names (PC2, PC3...) and the underlying ProtBERT dimensions (BERT_717, BERT_586...). Output plots include waterfall charts for individual DNA-binding and non-binding examples, plus a summary importance bar chart.

## Streamlit App

`app.py` provides a web interface for:
- **Single-sequence prediction** — paste an amino acid sequence, get a binding/non-binding prediction with confidence score and SHAP/LIME explanations.
- **Batch prediction** — upload a CSV of sequences for bulk inference with downloadable results.

### Running the App

```bash
pip install streamlit pandas numpy joblib torch transformers pillow
streamlit run app.py
```

> The app requires the saved model artifacts (`.pkl` files from the training pipeline) to be present in the same directory. Run the full pipeline first to generate them.

## Requirements

```bash
pip install pandas numpy scikit-learn xgboost lightgbm boruta shap lime
pip install torch transformers
pip install streamlit plotly pillow joblib
pip install requests biopython
```

## Running the Pipeline

Run scripts in order:

```bash
# 1. Fetch data from UniProt
python extractdata.py

# 2. (Embed sequences with prot_bert externally — output saved to data.csv)

# 3. Feature engineering
python corellation_pca.py    # → data1.csv, data2.csv, saved_pca_model.pkl, saved_scaler.pkl
python makedata3.py          # → data3.csv
python borutacode.py         # Boruta selection on data3.csv

# 4. Embedding comparison (optional)
python bestembeddings.py
python wilcoxon_test.py

# 5. Train and evaluate classifiers
python runmodels.py          # → model_comparison_final_all_metrics.csv

# 6. Statistical validation
python chisquare.py
python mean_and_std.py

# 7. Explainability
python runshaplime.py        # → SHAP/LIME plots
python generate_plots.py     # → all publication figures

# 8. Inference
python predict.py            # single sequence
python batch_analysis.py     # batch CSV
python batcheval.py          # evaluate batch results

# 9. Web app
streamlit run app.py
```

## Notes

- Labels: `1` = DNA-binding, `0` = non-binding.
- The `blast_results.tsv` and `blastresults.py` are used to check for sequence identity redundancy (sequences that are too similar across train/test sets can inflate performance).
- Saved model artifacts (`.pkl` files) are required for inference scripts and the app, but are not included in this repo — run the pipeline to generate them.

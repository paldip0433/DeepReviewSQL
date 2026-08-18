# DeepReviewSQL — SQL-Driven Customer Review Intelligence with Deep Learning

> **An end-to-end SQL + Deep Learning project for customer review analytics, sentiment classification, model comparison, and SQL-driven error analysis.**

DeepReviewSQL combines **relational data analytics with modern neural NLP** in a single reproducible Jupyter/Colab workflow.

The project starts with customer reviews, stores and analyzes them using **SQLite + SQL**, then processes the review text with **PyTorch** and compares progressively more sophisticated deep-learning architectures. Model predictions are subsequently written back into SQLite so that SQL can be used for model-performance, confidence, and error analysis.

---

## Project Highlights

- Large-scale customer review processing
- SQLite relational database
- SQL aggregation and analytical queries
- SQL subqueries
- SQL window functions and ranking
- SQL views
- NLP preprocessing and vocabulary construction
- PyTorch tensors and DataLoaders
- GPU-based model training
- Neural sentiment classification
- Baseline embedding model
- LSTM
- Bidirectional LSTM + Attention
- Transformer Encoder
- Precision, Recall and F1 evaluation
- Confusion matrices
- Model confidence analysis
- Error analysis through SQL
- End-to-end SQL ↔ Deep Learning integration
- Saved best-model checkpoint
- New-review prediction function

---

## Architecture

```text
                 Yelp Review Dataset
                         |
                         v
                Working Dataset
              100,000 train reviews
               20,000 test reviews
                         |
              +----------+----------+
              |                     |
              v                     v
        SQL / SQLite Layer      NLP Pipeline
              |                     |
        Review analytics       Text cleaning
        GROUP BY               Vocabulary
        Subqueries             Integer sequences
        Window functions       Padding / truncation
        SQL Views                    |
              |                     v
              |                PyTorch tensors
              |                     |
              |          +----------+----------+
              |          |          |          |
              |          v          v          v
              |       Baseline    LSTM     BiLSTM +
              |                              Attention
              |                                   |
              |                                   v
              |                              Best Model
              |                                   |
              +----------------+------------------+
                               |
                               v
                       Model Predictions
                               |
                               v
                         SQLite Analysis
                    +----------+----------+
                    |          |          |
                    v          v          v
                Accuracy   Confidence   Errors
```

---

## Dataset

This project uses the **Yelp Review Full** dataset:

`Yelp/yelp_review_full`

The notebook downloads the dataset directly using the Hugging Face `datasets` library.

For the completed experiment:

- Training working subset: **100,000 reviews**
- Test subset: **20,000 reviews**
- Input fields: `label`, `text`
- Rating is reconstructed as `label + 1`

Sentiment classes used in the project:

| Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 3 stars | Neutral |
| 4–5 stars | Positive |

### Dataset note

The raw Yelp dataset is **not included in this repository**. The notebook downloads it when executed. This keeps the repository lightweight and avoids redistributing a large external dataset.

---

## Deep Learning Models

Four architectures were evaluated.

### 1. Embedding + Mean Pooling

```text
Token IDs
   ↓
Embedding
   ↓
Mean Pooling
   ↓
Linear Classifier
```

This serves as the neural baseline.

### 2. LSTM

```text
Token IDs
   ↓
Embedding
   ↓
LSTM
   ↓
Linear Classifier
```

The LSTM introduces sequence-aware processing.

### 3. BiLSTM + Attention

```text
Token IDs
   ↓
Embedding
   ↓
Bidirectional LSTM
   ↓
Attention
   ↓
Context Representation
   ↓
Linear Classifier
```

This was the strongest model under the experimental setup.

### 4. Transformer Encoder

A small Transformer encoder was implemented with:

- Embedding dimension: 128
- Attention heads: 4
- Encoder layers: 2
- Feed-forward dimension: 256
- Maximum sequence length: 200

The Transformer experiment was deliberately kept small and trained for only two epochs because of the available compute budget.

---

## Results

| Model | Test Accuracy | Macro F1 | Neutral F1 |
|---|---:|---:|---:|
| Embedding + Mean Pooling | **74.74%** | 68.36% | 42.10% |
| LSTM | **73.47%** | 68.31% | 43.87% |
| **BiLSTM + Attention** | **76.22%** | **71.32%** | **48.65%** |
| Transformer Encoder | **71.73%** | 64.00% | 34.72% |

### Best Model

**BiLSTM + Attention**

- Test Accuracy: **76.22%**
- Macro F1: **71.32%**
- Neutral F1: **48.65%**
- Negative F1: **83.41%**
- Positive F1: **81.91%**

### Key finding

The model performs substantially better on strongly negative and positive reviews than on neutral reviews.

The **Neutral** class is the primary classification challenge.

This is also visible in the SQL error analysis, where neutral reviews are frequently confused with negative or positive reviews.

---

## SQL + Deep Learning Integration

A central goal of DeepReviewSQL is that SQL is not treated as a separate preprocessing step.

Predictions generated by the best deep-learning model are loaded into the SQLite database.

The resulting `model_predictions` table contains information such as:

- review ID
- rating
- review text
- word count
- character count
- actual sentiment
- predicted sentiment
- prediction confidence
- correctness

SQL is then used to answer questions such as:

- How accurate is the model for each sentiment class?
- Which predicted class has the highest confidence?
- Which sentiment transitions create the most errors?
- Which reviews are difficult for the model?
- How does predicted sentiment vary across star ratings?

A SQL view is also created for class-level model performance.

---

## Project Workflow

```text
1. Load Yelp Review Full dataset
2. Select working train/test subsets
3. Construct review-level analytical features
4. Create SQLite database
5. Perform SQL analytics
6. Create sentiment labels
7. Clean review text
8. Build vocabulary
9. Convert text to integer sequences
10. Pad/truncate sequences
11. Convert data to PyTorch tensors
12. Train baseline model
13. Train LSTM
14. Train BiLSTM + Attention
15. Train Transformer Encoder
16. Compare models
17. Generate best-model predictions
18. Store predictions in SQLite
19. Perform SQL error/confidence analysis
20. Save model and vocabulary
21. Demonstrate new-review prediction
```

---

## Repository Contents

A minimal version of the repository can contain:

```text
DeepReviewSQL/
│
├── DeepReviewSQL.ipynb
├── README.md
├── requirements.txt
│
├── DeepReviewSQL_BiLSTM_Attention.pt
├── DeepReviewSQL_vocab.json
└── DeepReviewSQL_database.db
```

The model checkpoint, vocabulary and SQLite database are optional for the first GitHub upload but recommended if they are available and within GitHub's file-size limits.

The **raw Yelp dataset should not be uploaded**. The notebook downloads it automatically.

---

## Running the Project

### Google Colab

The notebook was developed as a single Google Colab notebook.

1. Open `DeepReviewSQL.ipynb` in Google Colab.
2. Enable GPU when available.
3. Run the cells sequentially.
4. The dataset will be downloaded automatically.
5. The notebook creates the SQLite database and performs the SQL + Deep Learning workflow.

### Local environment

Install dependencies:

```bash
pip install -r requirements.txt
```

Then open:

```text
DeepReviewSQL.ipynb
```

---

## Reproducibility

The project uses:

```text
Random seed: 42
Maximum sequence length: 200
Vocabulary size: 30,000
Batch size: 128
Embedding dimension: 128
```

The baseline was trained for 5 epochs.

The LSTM and BiLSTM + Attention models were trained for 3 epochs.

The Transformer Encoder was trained for 2 epochs.

Results should therefore be interpreted as the outcome of the documented experimental setup rather than as an exhaustive hyperparameter search.

---

## Limitations

1. The experiments use a working subset rather than the entire Yelp Review Full dataset.
2. Reviews are limited to 200 tokens.
3. The vocabulary is constructed from the training data rather than using a pretrained tokenizer.
4. The Transformer experiment used a small architecture and limited training budget.
5. Neutral reviews remain substantially harder to classify.
6. The baseline mean-pooling architecture does not explicitly model word order.
7. No extensive hyperparameter optimization was performed.

---

## Future Work

Possible extensions include:

- Fine-tuning BERT or DistilBERT
- Pretrained tokenizers and embeddings
- Larger training subsets
- Class balancing
- Hyperparameter optimization
- Better handling of long reviews
- Attention visualization and explainability
- Model calibration
- PostgreSQL deployment
- REST API deployment
- Interactive review-analysis dashboard
- Streaming/production inference pipeline

---

## Tech Stack

- Python
- Google Colab
- Jupyter Notebook
- Pandas
- NumPy
- SQLite
- SQL
- Hugging Face Datasets
- PyTorch
- Scikit-learn
- Matplotlib

---

## Project Status

**Version 1.0 — Core project completed**

The current version demonstrates an end-to-end SQL + Deep Learning workflow. The repository can be extended later with a more polished interface, pretrained Transformer models, additional SQL entities, deployment, and explainability.

---

## Author

**Dipendu Pal**

DeepReviewSQL — SQL + Deep Learning Customer Review Intelligence

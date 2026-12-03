# DeepReviewSQL

**Sentiment Analysis using Deep Learning, Statistics and SQL**

This project is about classifying customer reviews into negative, neutral and positive sentiments. I used the Yelp Review Full dataset and trained four different deep learning models using PyTorch.

Apart from comparing the accuracy of the models, I wanted to understand where they make mistakes, how reliable their predictions are and which words they pay attention to. I also used SQLite to store the data and analyse the predictions of all four models.

## Table of Contents

- [Dataset](#1-dataset)
- [Text preprocessing](#2-text-preprocessing)
- [Deep learning models](#3-deep-learning-models)
- [Model training](#4-model-training)
- [Model evaluation](#5-model-evaluation)
- [Statistical analysis](#6-statistical-analysis)
- [SQL analysis](#7-sql-analysis)
- [Attention analysis](#8-attention-analysis)
- [Reproducibility](#9-reproducibility)
- [Repository structure](#10-repository-structure)
- [Getting started](#11-getting-started)
- [Limitations and future work](#12-limitations-and-future-work)

## 1. Dataset

Dataset: [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full)

The original dataset contains reviews with ratings from 1 to 5 stars. I grouped these ratings into three sentiment classes.

| Rating | Sentiment | Class ID |
|---|---|---:|
| 1 and 2 stars | Negative | 0 |
| 3 stars | Neutral | 1 |
| 4 and 5 stars | Positive | 2 |

I used separate training, validation and test sets. The final test set contains 20,000 reviews.

### Exploratory data analysis

I first looked at the rating distribution, sentiment distribution and review lengths before training the models.

![EDA dashboard](figures/eda/eda_dashboard.png)

| Rating distribution | Sentiment distribution |
|---|---|
| ![Ratings](figures/eda/rating_distribution.png) | ![Sentiments](figures/eda/sentiment_distribution.png) |
| **Review length distribution** | **Average length by rating** |
| ![Review lengths](figures/eda/review_length_distribution.png) | ![Length by rating](figures/eda/average_length_by_rating.png) |

The neutral class has fewer samples than the other two classes. This is one reason why I looked at classwise performance instead of relying only on overall accuracy.

## 2. Text preprocessing

Before passing the reviews to the models, I cleaned the text, split it into tokens and converted the tokens into integer IDs using a vocabulary built from the training data.

| Setting | Value |
|---|---:|
| Vocabulary size | 30,000 |
| Maximum sequence length | 200 |
| Padding ID | 0 |
| Unknown token ID | 1 |
| Embedding dimension | 128 |
| Number of classes | 3 |

Short reviews were padded and long reviews were truncated. I also checked vocabulary coverage and how often truncation occurred.

![Preprocessing dashboard](figures/preprocessing/preprocessing_dashboard.png)

| Vocabulary coverage | Out-of-vocabulary rate |
|---|---|
| ![Coverage](figures/preprocessing/vocabulary_coverage.png) | ![OOV](figures/preprocessing/oov_rate.png) |
| **Token length distribution** | **Truncation by sentiment** |
| ![Token lengths](figures/preprocessing/token_length_distribution.png) | ![Truncation](figures/preprocessing/truncation_by_sentiment.png) |

## 3. Deep learning models

I implemented the following four models from scratch using PyTorch. No pretrained language model was used.

| Model | Main idea |
|---|---|
| Embedding baseline | Takes the mean of the word embeddings and predicts the sentiment. |
| LSTM | Reads the tokens in sequence and learns information from earlier tokens. |
| BiLSTM + Attention | Reads the sequence in both directions and assigns attention weights to the token representations. |
| Transformer | Uses self-attention to learn relationships between tokens. |

The LSTM models use a hidden dimension of 128. The Transformer uses 4 attention heads, 2 layers and a feed-forward dimension of 256. All four models use a dropout rate of 0.3.

The BiLSTM with Attention uses packed sequences and masks padding tokens when calculating attention weights.

Model implementations: [`src/models.py`](src/models.py)

Model settings: [`configs/model_configs.json`](configs/model_configs.json)

## 4. Model training

I tracked training and validation metrics during training and saved both the best and latest checkpoints for each model. I used validation macro F1 for checkpoint selection.

![Training comparison](figures/training/comparative_training_dashboard.png)

<details>
<summary>Individual model training plots</summary>

### Embedding baseline
![Baseline training](figures/training/baseline_training_dashboard.png)

### LSTM
![LSTM training](figures/training/lstm_training_dashboard.png)

### BiLSTM with Attention
![BiLSTM training](figures/training/bilstm_attention_training_dashboard.png)

### Transformer
![Transformer training](figures/training/transformer_training_dashboard.png)

</details>

| Validation accuracy | Validation macro F1 |
|---|---|
| ![Accuracy](figures/training/comparison_val_accuracy.png) | ![Macro F1](figures/training/comparison_val_macro_f1.png) |
| **Validation loss** | **Validation neutral F1** |
| ![Loss](figures/training/comparison_val_loss.png) | ![Neutral F1](figures/training/comparison_val_neutral_f1.png) |

Training histories: [`results/training_history/`](results/training_history/)

## 5. Model evaluation

All four models were evaluated on the same 20,000 test reviews.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Neutral F1 |
|---|---:|---:|---:|---:|---:|---:|
| **BiLSTM + Attention** | **77.135%** | **0.73285** | **0.72946** | **0.73058** | **0.76982** | **0.52293** |
| LSTM | 75.095% | 0.70460 | 0.70142 | 0.70201 | 0.74620 | 0.46761 |
| Transformer | 74.090% | 0.69423 | 0.68909 | 0.69001 | 0.73449 | 0.45456 |
| Embedding baseline | 74.920% | 0.70213 | 0.68800 | 0.68870 | 0.73654 | 0.43477 |

![Final model comparison](figures/evaluation/final_test_performance_dashboard.png)

The BiLSTM with Attention performed best in this experiment. Its best checkpoint was saved at epoch 4, with a validation macro F1 of 0.74171.

### Classwise performance of BiLSTM + Attention

| Sentiment | Precision | Recall | F1 | Test samples |
|---|---:|---:|---:|---:|
| Negative | 0.81521 | 0.87118 | 0.84227 | 8,244 |
| Neutral | 0.53420 | 0.51213 | 0.52293 | 4,163 |
| Positive | 0.84915 | 0.80508 | 0.82653 | 7,593 |

Neutral reviews were the hardest to classify. The BiLSTM correctly classified 2,132 neutral reviews, compared with 1,523 for the baseline. That is 609 additional correct neutral predictions.

### Confusion matrices

![Normalized confusion matrices](figures/evaluation/confusion_dashboard_normalised.png)

<details>
<summary>Confusion matrices with actual counts</summary>

![Confusion counts](figures/evaluation/confusion_dashboard_counts.png)

</details>

### Performance and training cost

I also compared model performance with the time and computational cost of training.

![Performance and cost](figures/evaluation/performance_cost_dashboard.png)

![Performance versus training cost](figures/evaluation/performance_vs_training_cost.png)

Full results: [`results/tables/test_model_comparison.csv`](results/tables/test_model_comparison.csv) and [`results/tables/classwise_test_metrics.csv`](results/tables/classwise_test_metrics.csv).

## 6. Statistical analysis

Accuracy alone does not tell us how certain we should be about a model's performance. I used a few statistical methods to compare the models and study their prediction probabilities.

| Method | Why I used it |
|---|---|
| Bootstrap confidence intervals | To estimate uncertainty in evaluation metrics. |
| Paired bootstrap | To compare models on the same reviews. |
| McNemar test | To compare correct and incorrect predictions between models. |
| ROC and precision-recall curves | To study how well the models separate the classes. |
| Calibration analysis | To check whether predicted confidence matches observed accuracy. |

### Confidence intervals and model comparisons

![Bootstrap confidence intervals](results/statistical_analysis/figures/bootstrap_confidence_intervals.png)

| Paired bootstrap comparisons | McNemar tests |
|---|---|
| ![Paired bootstrap](results/statistical_analysis/figures/paired_bootstrap_improvements.png) | ![McNemar](results/statistical_analysis/figures/mcnemar_significance_matrix.png) |

### ROC and precision-recall curves

![ROC and PR curves](results/statistical_analysis/figures/roc_precision_recall_dashboard.png)

![Neutral class discrimination](results/statistical_analysis/figures/neutral_class_discrimination.png)

### Calibration

A model can give a wrong prediction even when its confidence is high. I used calibration plots to study this problem.

![Calibration comparison](results/statistical_analysis/figures/calibration_comparison.png)

<details>
<summary>Reliability diagrams and classwise calibration</summary>

![Reliability diagrams](results/statistical_analysis/figures/reliability_diagrams.png)

![Classwise calibration](results/statistical_analysis/figures/classwise_calibration.png)

</details>

All statistical tables and plots are available in [`results/statistical_analysis/`](results/statistical_analysis/).

## 7. SQL analysis

I used SQLite for both the initial data analysis and the analysis of model predictions. This helped me work with the predictions of all four models in one place.

### Evaluation database

| Table or view | Number of records |
|---|---:|
| `model_registry` | 4 |
| `evaluation_reviews` | 20,000 |
| `evaluation_predictions` | 80,000 |
| `v_prediction_audit` | 80,000 |
| `v_review_difficulty` | 20,000 |

The SQL part includes joins, common table expressions (CTEs), conditional aggregation, views and window functions such as `ROW_NUMBER()`, `DENSE_RANK()` and `NTILE()`.

For example, the following query compares accuracy and average confidence across the models:

```sql
SELECT model_key,
       COUNT(*) AS reviews,
       AVG(correct_prediction) AS accuracy,
       AVG(confidence) AS mean_confidence
FROM v_prediction_audit
GROUP BY model_key
ORDER BY accuracy DESC;
```

### Review difficulty and model disagreement

| Number of models that got a review wrong | Reviews |
|---:|---:|
| 0 | 12,289 |
| 1 | 2,080 |
| 2 | 1,615 |
| 3 | 1,622 |
| 4 | 2,394 |

![Review difficulty](results/sql_analytics/figures/review_difficulty_analysis.png)

### Review length and truncation

4,231 test reviews (21.155%) had more than 200 tokens before truncation. All four models had lower accuracy on this group. This does not necessarily mean truncation alone caused the difference.

![Sequence length diagnostics](results/sql_analytics/figures/sequence_length_diagnostics.png)

### High-confidence errors

I used SQL to find incorrect predictions with high confidence and to compare error patterns across the models.

![Confidence error diagnostics](results/sql_analytics/figures/confidence_error_diagnostics.png)

### Risk and coverage

Instead of making a prediction for every review, a model can reject predictions when its confidence is low. I studied how accuracy changes when the confidence threshold is increased.

| Model | Area under risk-coverage curve (AURC) |
|---|---:|
| **BiLSTM + Attention** | **0.086738** |
| LSTM | 0.101067 |
| Transformer | 0.105130 |
| Embedding baseline | 0.107864 |

Lower AURC is better. The BiLSTM had about 19.59% lower AURC than the baseline.

![Risk and coverage](results/sql_analytics/figures/risk_coverage_dashboard.png)

Some results for the BiLSTM:

| Confidence threshold | Coverage | Accuracy on accepted reviews | Neutral coverage |
|---:|---:|---:|---:|
| 0.00 | 100.00% | 77.14% | 100.00% |
| 0.60 | 83.31% | 82.59% | 70.91% |
| 0.80 | 60.27% | 90.30% | 31.71% |
| 0.90 | 46.09% | 94.12% | 14.70% |
| 0.95 | 34.87% | 96.24% | 7.57% |

Increasing the threshold improves accuracy on accepted reviews, but many neutral reviews are rejected. These are test-set results, not thresholds selected for deployment.

SQL files: [`sql/`](sql/)

SQL results: [`results/sql_analytics/`](results/sql_analytics/)

## 8. Attention analysis

I wanted to see which tokens the BiLSTM pays attention to and whether removing those tokens affects its predictions.

Attention weights were extracted for all 20,000 test reviews. I checked that the weights sum to one for each review and that padding tokens receive zero attention.

### Token-level attention

I selected six high-confidence examples, one correct and one incorrect prediction from each sentiment class.

![Token attention examples](results/explainability/figures/token_attention_examples.png)

In some cases, words such as `worst`, `never`, `amazing` and `recommend` received high attention. In one neutral review, the model paid most of its attention to the word `stars` in the phrase `3 stars`.

There were also cases where the review text and its assigned rating appeared to disagree.

### Attention concentration

| Sentiment | Mean entropy (correct) | Mean entropy (incorrect) | Top-5 mass (correct) | Top-5 mass (incorrect) |
|---|---:|---:|---:|---:|
| Negative | 0.83250 | 0.83923 | 36.92% | 36.84% |
| Neutral | 0.80124 | 0.84635 | 41.03% | 35.94% |
| Positive | 0.85070 | 0.85266 | 38.74% | 35.23% |

### Token removal experiment

I sampled 2,000 test reviews containing at least 20 tokens and removed about 10% of the tokens from each review using three methods:

- Remove tokens with the highest attention weights.
- Remove tokens with the lowest attention weights.
- Remove randomly selected tokens.

The original accuracy on these reviews was 75.80%.

| Removal method | Mean probability drop | Prediction flip rate | Accuracy after removal |
|---|---:|---:|---:|
| Highest attention | 0.18862 | 27.15% | 64.40% |
| Lowest attention | 0.00433 | 4.00% | 74.75% |
| Random | 0.02188 | 7.55% | 73.10% |

![Token removal experiment](results/explainability/figures/attention_perturbation_analysis.png)

Removing the highest-attention tokens reduced the probability of the original predicted class about 8.62 times as much as random removal, on average.

I also used paired Wilcoxon signed-rank tests with Bonferroni correction.

| Comparison | Mean paired difference | Adjusted p-value |
|---|---:|---:|
| Highest vs random | 0.166745 | 1.2176e-171 |
| Highest vs lowest | 0.184299 | 4.6212e-201 |

Both comparisons were statistically significant. This suggests that the highly attended tokens are useful for the model's predictions. However, attention weights alone do not prove that a particular word caused a prediction.

Full results: [`results/explainability/`](results/explainability/)

## 9. Reproducibility

During the project, my Colab runtime disconnected after the model training and evaluation were complete. I restored the saved BiLSTM checkpoint, vocabulary and encoded test data in a new CPU runtime without training the model again.

| Recovery check | Result |
|---|---:|
| Prediction agreement with original GPU evaluation | 100% |
| Recovered test accuracy | 77.135% |
| Maximum confidence difference | 8.98e-7 |
| Maximum attention normalization error | 2.98e-7 |
| Required artifact checks | 37/37 passed |
| SQLite integrity checks | 2/2 passed |
| Original files copied to repository staging folder | 165/165 |
| SHA-256 checksum agreement during copying | 100% |

The full archive contains the trained models, encoded data, SQL databases, configurations, predictions and experimental results. The checks above refer to the verified local replica, not a separate verification of the remote GitHub repository.

Reproducibility files: [`results/reproducibility/`](results/reproducibility/)

## 10. Repository structure

```text
DeepReviewSQL/
├── artifacts/
│   ├── vocabulary/
│   └── weights/
├── configs/
├── data/
│   ├── database/
│   └── processed/
├── figures/
│   ├── eda/
│   ├── preprocessing/
│   ├── training/
│   └── evaluation/
├── results/
│   ├── predictions/
│   ├── scalars/
│   ├── tables/
│   ├── training_history/
│   ├── statistical_analysis/
│   ├── sql_analytics/
│   ├── explainability/
│   └── reproducibility/
├── sql/
├── src/
├── .gitattributes
└── README.md
```

## 11. Getting started

The project was developed in Google Colab using Python, PyTorch, SQLite, NumPy, Pandas, SciPy, Scikit-learn, Matplotlib, Seaborn and Hugging Face Datasets.

Install Git LFS before cloning, since the repository is intended to contain large model checkpoints and databases.

```bash
git lfs install
git clone https://github.com/paldip0433/DeepReviewSQL.git
cd DeepReviewSQL
git lfs pull
```

The original training environment is recorded in [`configs/environment.json`](configs/environment.json). The CPU recovery package versions are recorded in [`results/reproducibility/requirements-recovery.txt`](results/reproducibility/requirements-recovery.txt). A fresh installation outside Colab has not been fully tested.

The complete Colab notebook and project report will be added later.

## 12. Limitations and future work

- Neutral sentiment is still difficult to classify.
- Star ratings do not always match the sentiment of the review text.
- Long reviews may lose useful information because of truncation.
- The Transformer was trained from scratch. A pretrained model could be an interesting comparison in future work.
- Removing tokens can change the meaning and structure of a sentence. The attention experiment also uses only one random removal per review.
- I would like to test the models on reviews from another dataset and check how well they generalize.

## Dataset and references

- [Yelp Review Full dataset](https://huggingface.co/datasets/Yelp/yelp_review_full)
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [SQLite documentation](https://www.sqlite.org/docs.html)

The original review data is subject to its applicable dataset terms. Redistribution permission for the full archive should be checked before making it public.

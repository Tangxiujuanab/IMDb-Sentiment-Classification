# IMDb Movie Review Sentiment Classification

This project asks how word pairs and TF-IDF weighting affect binary sentiment classification. The main model is a linear support vector machine. Logistic regression is evaluated with both feature sets so the effect of adding word pairs can be separated from the effect of changing the classifier.

## Reproduce the experiment

Use 64-bit Python 3.14 and the pinned packages in a fresh virtual environment. From the repository root, run the following commands. No GPU, API key or external dataset download is needed for these steps.

```sh
python -m pip install -r requirements.txt
python experiment.py
python check_results.py
```

The first script trains models using the eight sparse count matrices in `data/`, fits TF-IDF only on the appropriate training matrix, and writes results to `results/`. The second checks split sizes, confusion matrices, accuracy, Macro-F1 and validation-based parameter selection. Small numerical differences may occur across library versions.

## Source data

The [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) provides English IMDb reviews. We use only the labeled train and test folders. Positive reviews have at least seven stars and negative reviews have at most four. The 50,000 unlabeled examples are excluded. See [Maas et al., ACL 2011](https://aclanthology.org/P11-1015/) for the dataset paper.

The repository includes the actual model inputs as sparse counts and labels. The original text stays outside the repository. To rebuild the inputs directly from Stanford, run `python prepare.py` first. It downloads the archive to `raw/`, checks its SHA-256 digest against `data/source.sha256` and reads the reviews without extracting them to disk. If the archive is already on disk, use `python prepare.py path/to/aclImdb_v1.tar.gz`. Rebuilding the bigram vocabulary requires more memory than training from the included matrices.

| Partition | Negative | Positive | Total |
|---|---:|---:|---:|
| Development fit | 9,999 | 10,000 | 19,999 |
| Validation | 2,501 | 2,500 | 5,001 |
| Full training after selection | 12,500 | 12,500 | 25,000 |
| Official test | 12,500 | 12,500 | 25,000 |

Development fit and validation together form the official training set. The stratified split uses seed 42 after sorting each partition by label and numeric review ID. The original train and test membership is preserved.

## Data files

- `labels.csv` contains a zero-based row index, official split, numeric review ID within each label group, sentiment (0 negative, 1 positive), and development role. The review ID is unique within an official split and label group.
- For `dev`, filter the CSV by role `fit` or `val` in row order. For `final`, filter by the original train or test split. The suffixes `fit` and `eval` correspond to these two parts of each stage.
- In filenames, `1` means unigrams and `2` means unigrams plus bigrams. Each pair of matrices shares its own feature columns. Column identities are local to that stage and representation. The released matrices contain counts without vocabulary strings.
- Each vocabulary is learned on its fit rows. The tokenizer keeps word tokens of at least two characters, including “not” and “no”. HTML entities are decoded, tags removed, case lowered and spacing normalized. Terms must occur in at least two fitting documents. The vocabulary cap is 50,000. The actual unigram dimensions are 40,827 for development and 44,794 for final training. Both combined vocabularies reach 50,000.

## Method

The feature ablation holds LinearSVC at C = 1 and varies counts versus TF-IDF and unigram versus combined features. Count inputs use raw term frequencies. TF-IDF uses smoothed IDF and L2 normalization, so this comparison includes normalization. Because the feature cap is fixed, adding word pairs can displace unigrams.

For the prespecified combined TF-IDF SVM, validation Macro-F1 selects C from 0.1, 1 and 10. A tie favors the smaller value. Vocabulary, IDF and classifier are refitted on all 25,000 training reviews. The test table reports the frozen comparisons. A constant classifier predicts the negative class. Logistic regression uses C = 1 throughout. The SVM uses L2 regularization and squared hinge loss.

## Recorded results

### Validation (5,001 reviews)

| Classifier | Features | N-grams | C | Accuracy | Macro-F1 |
|---|---|---|---:|---:|---:|
| LinearSVC | counts | 1 | 1 | 86.12% | 86.12% |
| LinearSVC | tfidf | 1 | 1 | 89.30% | 89.30% |
| LinearSVC | counts | 1+2 | 1 | 88.34% | 88.34% |
| LinearSVC | tfidf | 1+2 | 0.1 | 89.66% | 89.66% |
| LinearSVC | tfidf | 1+2 | 1 | 90.42% | 90.42% |
| LinearSVC | tfidf | 1+2 | 10 | 89.82% | 89.82% |
| LogisticRegression | tfidf | 1+2 | 1 | 89.52% | 89.52% |

### Official test (25,000 reviews)

| Classifier | Features | N-grams | C | Accuracy | Macro-F1 |
|---|---|---|---:|---:|---:|
| ConstantNegative | tfidf | 1 | — | 50.00% | 33.33% |
| MultinomialNB | tfidf | 1 | — | 83.12% | 83.07% |
| LogisticRegression | tfidf | 1 | 1 | 88.30% | 88.30% |
| LinearSVC | tfidf | 1 | 1 | 87.69% | 87.69% |
| LogisticRegression | tfidf | 1+2 | 1 | 89.44% | 89.44% |
| LinearSVC | tfidf | 1+2 | 1 | 89.61% | 89.61% |

The validation-selected combined SVM uses C = 1. The confusion matrix below uses rows for true labels and columns for predictions.

| Observed / predicted | Negative | Positive |
|---|---:|---:|
| Negative | 11,252 | 1,248 |
| Positive | 1,350 | 11,150 |

The raw-count SVM uses the primal solver and the L2-normalized TF-IDF SVM uses the dual solver for the same squared-hinge objective. The results describe a single fixed development split. Differences between classifiers should be interpreted for these feature sets and parameter settings. All scores are computed from model predictions. No results from slides are used as training inputs.

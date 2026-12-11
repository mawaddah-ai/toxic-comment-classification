# Multi-label toxic comment classification

One comment can contain an insult, a threat and obscene language at the same time. We trained models to make six independent label decisions for each Wikipedia comment. The best baseline, **TF-IDF with logistic regression and stopwords retained**, matched all six labels on **87.30%** of validation comments.

[Classical models](toxic_comments.ipynb) · [Optional ALLaM experiment](allam_experiment.ipynb) · [Jigsaw dataset](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data)

## Does removing stopwords help?

Keeping stopwords in the TF-IDF model raised exact-match accuracy by 0.83 percentage points and reduced Hamming loss from 0.0321 to 0.0299. We used the same 31,915 validation comments for each baseline.

| Features | Classifier | Stopwords | Exact match ↑ | Hamming loss ↓ | Micro F1 ↑ | Macro F1 ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| TF-IDF | Logistic regression | Retained | **87.30%** | **0.0299** | **0.68** | **0.56** |
| TF-IDF | Logistic regression | Removed | 86.47% | 0.0321 | 0.66 | 0.53 |
| TF-IDF | Linear SVM | Removed | 86.00% | 0.0333 | 0.65 | 0.52 |
| Unigrams and bigrams | Linear SVM | Removed | 85.89% | 0.0358 | 0.64 | 0.50 |
| Unigrams and bigrams | Logistic regression | Removed | 85.68% | 0.0352 | 0.64 | 0.50 |

Exact match requires all six labels to be correct. Hamming loss is the fraction of individual label decisions that were wrong. The table reports the original notebook results on a held-out 20% split of the labeled training data.

## Why the labels matter

Of 159,571 comments, 143,346 carried no positive labels. Only 478 had the threat label. The strongest pairwise correlation was between **obscene** and **insult** (0.74). We used class-balanced one-vs-rest classifiers and examined per-label errors to see where the models missed rare categories.

![Correlation matrix for the six toxicity labels](label-correlation.png)

## Separate ALLaM experiment

We prompted [ALLaM-7B-Instruct-preview](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) to return six binary labels in JSON. The 4-bit model achieved a micro F1 of **0.8028** and a macro F1 of **0.6520** on 100 selected comments. The sample included 20 rows with rare labels, 30 additional toxic rows and 50 rows without a positive label.

The sample contained only one threat. Its class balance and size differ from those of the classical validation set, so the scores cannot establish a winner across the two experiments.

## Run the project

1. Download [Jigsaw’s Toxic Comment Classification Challenge data](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data) under the competition terms. Extract `train.csv` into the project folder. The text can contain offensive language.
2. For a local run, use Python 3.11 or 3.12 in a fresh environment and run the commands below. In Colab, open the notebook, upload `train.csv` and install the English spaCy pipeline if needed.
3. Run `toxic_comments.ipynb` in order. It prepares and caches both text variants on first use. The initial spaCy pass can take time. A CPU is sufficient for the classical models.

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m jupyter lab toxic_comments.ipynb
```

The optional `allam_experiment.ipynb` uses the same raw CSV independently. Use a CUDA GPU runtime with PyTorch installed. The notebook installs the additional model packages. For authenticated downloads, use your own private Hugging Face login or an `HF_TOKEN` environment secret. Keep raw comments, cached CSV files and credentials out of commits.

## Credits

Team project for AI352, Natural Language Processing, at Taibah University. The two notebooks separate the classical and generative experiments from the original group project.

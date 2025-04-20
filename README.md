# Meme Sentiment Classification Project

This repository contains a sentiment classification project for meme text using two approaches:

- Classical machine learning models with TF-IDF features
- A transformer-based model using DistilBERT

The goal is to classify text into one of three categories:

- `funny`
- `neutral`
- `offensive`

## What Is Included

- `meme_sentiment.ipynb`: baseline pipeline using TF-IDF + multiple classifiers
- `distilBERT.ipynb`: fine-tuning and evaluation with DistilBERT
- `datasets/`: labeled text datasets (`funny.csv`, `neutral.csv`, `offensive.csv`)

## Dataset Summary

Current dataset line counts:

- `datasets/funny.csv`: 9,998 lines
- `datasets/neutral.csv`: 9,999 lines
- `datasets/offensive.csv`: 15,346 lines

Total lines across files: 35,343

## Models Used

From `meme_sentiment.ipynb`:

- Multinomial Naive Bayes
- SVM (linear kernel)
- Logistic Regression
- Random Forest

From `distilBERT.ipynb`:

- `distilbert-base-uncased` fine-tuned for 3-class sequence classification

## Metrics and Outputs

Both notebooks generate:

- Classification reports (precision, recall, F1-score)
- Accuracy
- Confusion matrix visualizations

## Project Structure

```text
.
├── datasets/
│   ├── funny.csv
│   ├── neutral.csv
│   └── offensive.csv
├── distilBERT.ipynb
├── meme_sentiment.ipynb
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run notebooks in either:

- VS Code (recommended)
- Jupyter Notebook (optional)

If you want Jupyter, launch it with:

```bash
jupyter notebook
```

## Run Order

- Open `meme_sentiment.ipynb` and run all cells for baseline model comparisons.
- Open `distilBERT.ipynb` and run all cells for transformer training/evaluation.

Both notebooks are configured to read datasets from the `datasets/` directory.

## Results Output

![Model Results Output](assets/output.png)

## Notes

- First DistilBERT run downloads model/tokenizer weights from Hugging Face.
- DistilBERT training may take longer depending on your hardware.
- Although DistilBERT is a lighter version of BERT, training still struggled on my laptop, so I used Google Colab for the DistilBERT workflow.
- If you use GPU, make sure your PyTorch installation matches your CUDA version.

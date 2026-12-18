# 📰 News Categorization

Classifies a news article into one of four topics — **World, Sports, Business, Sci/Tech** — using a fine-tuned **DistilBERT**, with a TF-IDF + Linear SVM baseline. Includes a Streamlit app where you can paste text or give a URL.

**Demo:** _add your Streamlit Cloud link here (bonus)_

## Dataset
[AG News](https://huggingface.co/datasets/ag_news) (Hugging Face `ag_news`): 120k train / 7.6k test articles, 4 balanced classes.

## Project structure
```
├── app.py                      # Streamlit app
├── News_Categorization.ipynb   # EDA, preprocessing, training, evaluation, export
├── model/
│   ├── predict.py              # loads the model, inference(text)
│   ├── preprocess.py           # text cleaning + URL extraction
│   └── artifacts/              # exported models (from the notebook)
├── requirements.txt
├── CONTRIBUTIONS.md
└── README.md
```

## Results
Fill in after running the notebook (test set, 7,600 articles):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + SVM (baseline) | 0.9154 | 0.9153 |
| DistilBERT (fine-tuned) | 0.9325 | 0.9325 |

## Run locally
```bash
git clone https://github.com/<maryam-shazly-ali>/news-categorization.git
cd news-categorization
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Run News_Categorization.ipynb in Google Colab (GPU), download artifacts.zip
# 2) Unzip it into model/artifacts/  (so you have model/artifacts/distilbert_agnews/ and tfidf_svm.joblib)
streamlit run app.py
```
If `distilbert_agnews/` is missing, the app falls back to the baseline (`tfidf_svm.joblib`). To load DistilBERT from the Hugging Face Hub instead, set `HF_MODEL_ID=<username>/distilbert-agnews`.

## Deploy on Streamlit Cloud (bonus)
1. Commit `model/artifacts/tfidf_svm.joblib` and push the DistilBERT model to the Hugging Face Hub.
2. On [share.streamlit.io](https://share.streamlit.io) pick the repo, set `app.py` as the entry point.
3. In *Advanced settings → Secrets* add `HF_MODEL_ID = "<username>/distilbert-agnews"`.

## Team
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

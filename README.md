# Check Duplicate Questions – NLP

🚀 **Live demo:** https://check-duplicate-questions-nlp-29cap2e2aaruagxvxv5rco.streamlit.app  
📂 **Repository:** https://github.com/HafsaNoorMuhammad26/check-duplicate-questions-nlp

## 📌 Project Description

Detects whether two questions are duplicates (ask the same thing), as on Quora or Stack Overflow. It combines sentence embeddings, TF-IDF similarity and simple text statistics in a Random Forest classifier, with a Streamlit demo app.

## ⚙️ How It Works

1. **Preprocessing** (`features.py`): lowercasing, expanding abbreviations (ML, AI, NLP, CV, DL), removing non-letters and stopwords, tokenizing.
2. **Features:** text lengths, word counts, common words, TF-IDF cosine similarity, and embedding similarity (`all-MiniLM-L6-v2`, computed on the original text).
3. **Classifier:** Random Forest.

Training and the app both use `features.py`, so they process text the same way.

## 📊 Results

Evaluated on 20% of the first 50,000 rows of `questions.csv` (about 10,000 question pairs):

| Metric | Without embeddings | With embeddings |
|---|---|---|
| Accuracy | 0.70 | 0.81 |
| Precision (duplicate) | 0.59 | 0.73 |
| Recall (duplicate) | 0.66 | 0.79 |
| F1 (duplicate) | 0.62 | 0.76 |

These numbers are from the output of `train_model.py`.

## ⚠️ Limitations

- About 1 in 5 predictions on the test data is wrong. Do not use it for important decisions without human review.
- Some short paraphrases are missed. Example: "How old are you?" and "What is your age?" is predicted as **not duplicate**.
- Very short questions give the model little to work with.
- Stopword removal can drop meaningful words such as "how", "why" or "not".
- English only. Removing non-letters also drops numbers, which affects the word-based features.
- Trained on a 50,000-row sample of question pairs, so results may not carry over to other domains. Duplicate labels can be subjective.
- The confidence score is the Random Forest's vote share, not a calibrated probability.
- The plots in `models/` and the notebook are from an earlier version of the model.

## 📁 Project Structure

```
check-duplicate-questions-nlp/
├── models/              # Saved model, vectorizer and feature list
├── nltk_data/           # NLTK resources
├── app.py               # Streamlit demo app
├── features.py          # Shared preprocessing and features
├── train_model.py       # Training script
├── train_model.ipynb    # Earlier experiments (not used by the app)
├── questions.csv        # Question-pair dataset
├── requirements.txt
└── README.md
```

## 🛠️ Installation

```bash
git clone https://github.com/HafsaNoorMuhammad26/check-duplicate-questions-nlp.git
cd check-duplicate-questions-nlp
python -m venv venv
```

Activate the environment:

- Windows: `venv\Scripts\activate`
- Linux / macOS: `source venv/bin/activate`

```bash
pip install -r requirements.txt
```

The first run needs internet to download the embedding model.

## ▶️ Run the App

A trained model is already included.

```bash
streamlit run app.py
```

Open http://localhost:8501, enter two questions and click **Analyze Questions**.

## 🔁 Retrain (Optional)

```bash
python train_model.py
```

This overwrites the files in `models/`. Creating embeddings can take a long time on a CPU.

## 🚀 Future Improvements

- Try an embedding model trained specifically for duplicate questions.
- Train on the full dataset.
- Keep question words and negations during preprocessing.

## 📦 Technologies Used

Python, Sentence Transformers, scikit-learn, NLTK, pandas, NumPy, Streamlit

## 👩‍💻 Author

**Hafsa Noor Muhammad**  
GitHub: [@HafsaNoorMuhammad26](https://github.com/HafsaNoorMuhammad26)
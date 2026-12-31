import os, re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.metrics.pairwise import cosine_similarity

nltk.data.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "nltk_data"))
for pkg in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(pkg, quiet=True)

ABBREVIATIONS = {"ml": "machine learning", "ai": "artificial intelligence",
                 "nlp": "natural language processing", "cv": "computer vision", "dl": "deep learning"}
STOP = set(stopwords.words("english"))


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    for abbr, full in ABBREVIATIONS.items():
        text = re.sub(rf"\b{abbr}\b", full, text)
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join(w for w in word_tokenize(text) if w not in STOP)


_embedder = None


def embedding_similarity(q1_list, q2_list):
    """Meaning-based similarity, computed on the original question text."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    a = _embedder.encode([str(q) for q in q1_list], normalize_embeddings=True, batch_size=64)
    b = _embedder.encode([str(q) for q in q2_list], normalize_embeddings=True, batch_size=64)
    return (a * b).sum(axis=1)


def build_features(q1_list, q2_list, tfidf):
    a = [preprocess_text(q) for q in q1_list]
    b = [preprocess_text(q) for q in q2_list]
    va, vb = tfidf.transform(a), tfidf.transform(b)
    rows = []
    for i, (x, y) in enumerate(zip(a, b)):
        wx, wy = x.split(), y.split()
        rows.append({"q1_len": len(x), "q2_len": len(y), "len_diff": abs(len(x) - len(y)),
                     "q1_word_count": len(wx), "q2_word_count": len(wy),
                     "word_count_diff": abs(len(wx) - len(wy)),
                     "common_words": len(set(wx) & set(wy)),
                     "cosine_similarity": float(cosine_similarity(va[i], vb[i])[0, 0])})
    X = pd.DataFrame(rows)
    X["embedding_similarity"] = embedding_similarity(q1_list, q2_list)
    return X, a, b

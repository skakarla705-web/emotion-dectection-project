"""Baseline: TF-IDF + One-vs-Rest Logistic Regression."""
import sys, joblib, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from common import load_data, split, report

path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_poems.csv"
texts, Y = load_data(path)
Xtr, Xte, Ytr, Yte = split(texts, Y)

# Skip labels absent from the training split so every column has both classes.
keep = Ytr.sum(0) > 0
pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced")),
)
pipe.fit(Xtr, Ytr[:, keep])
full = np.zeros_like(Yte)
full[:, keep] = pipe.predict(Xte)
report(Yte, full, "TF-IDF + LogReg")
joblib.dump({"pipe": pipe, "keep": keep}, "models/baseline.joblib")
print("Saved models/baseline.joblib")

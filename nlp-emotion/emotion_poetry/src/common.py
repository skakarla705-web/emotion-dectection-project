import pandas as pd
import numpy as np

LABELS = ["joy", "sadness", "anger", "fear", "trust", "disgust",
          "surprise", "anticipation", "nostalgia", "longing", "hope"]
L2I = {l: i for i, l in enumerate(LABELS)}


def load_data(path="data/sample_poems.csv"):
    """CSV with columns: text, labels (pipe-separated, e.g. 'joy|hope')."""
    df = pd.read_csv(path)
    Y = np.zeros((len(df), len(LABELS)), dtype=np.float32)
    for r, labs in enumerate(df["labels"]):
        for l in str(labs).split("|"):
            Y[r, L2I[l.strip()]] = 1.0
    return df["text"].tolist(), Y


def split(texts, Y, seed=42, test_size=0.25):
    from sklearn.model_selection import train_test_split
    return train_test_split(texts, Y, test_size=test_size, random_state=seed)


def report(Y_true, Y_pred, name=""):
    from sklearn.metrics import f1_score, hamming_loss, classification_report
    print(f"\n=== {name} ===")
    print("Macro F1  :", round(f1_score(Y_true, Y_pred, average="macro", zero_division=0), 4))
    print("Micro F1  :", round(f1_score(Y_true, Y_pred, average="micro", zero_division=0), 4))
    print("Hamming   :", round(hamming_loss(Y_true, Y_pred), 4))
    print(classification_report(Y_true, Y_pred, target_names=LABELS, zero_division=0))

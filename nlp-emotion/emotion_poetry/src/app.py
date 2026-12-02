"""Streamlit demo: streamlit run src/app.py
Shows emotion probabilities, a line-by-line emotion arc, and
influential words (leave-one-word-out occlusion)."""
import os, numpy as np, pandas as pd, streamlit as st
from common import LABELS

st.set_page_config(page_title="Poetry Emotion Detector", layout="wide")
st.title("Emotion Detection in Poetry and Lyrics")


@st.cache_resource
def load_predictor():
    if os.path.isdir("models/transformer"):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained("models/transformer")
        m = AutoModelForSequenceClassification.from_pretrained("models/transformer").eval()

        def f(texts):
            enc = tok(texts, truncation=True, padding=True, max_length=64, return_tensors="pt")
            with torch.no_grad():
                return torch.sigmoid(m(**enc).logits).numpy()
        return f, "Fine-tuned transformer"
    import joblib
    b = joblib.load("models/baseline.joblib")

    def f(texts):
        p = np.zeros((len(texts), len(LABELS)))
        p[:, b["keep"]] = b["pipe"].predict_proba(texts)
        return p
    return f, "TF-IDF baseline"


predict, model_name = load_predictor()
st.caption(f"Model in use: {model_name}")

text = st.text_area("Paste a poem or lyrics (one line per row):", height=200,
                    value="The old swing still creaks in the yard\nI count the days until you come home\nTomorrow the sun will rise and so will we")
if st.button("Analyze") and text.strip():
    lines = [l for l in text.split("\n") if l.strip()]
    P = predict(lines)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Overall emotions")
        st.bar_chart(pd.Series(P.mean(0), index=LABELS))
    with c2:
        st.subheader("Emotion arc (line by line)")
        top = [LABELS[i] for i in np.argsort(-P.mean(0))[:4]]
        arc = pd.DataFrame(P, columns=LABELS)[top]
        arc.index = range(1, len(lines) + 1)
        st.line_chart(arc)

    st.subheader("Which words drive the prediction?")
    sel = st.selectbox("Line", range(len(lines)), format_func=lambda i: f"{i+1}: {lines[i][:60]}")
    emo = st.selectbox("Emotion", LABELS, index=int(np.argmax(P[sel])))
    words = lines[sel].split()
    base = predict([lines[sel]])[0][LABELS.index(emo)]
    variants = [" ".join(words[:i] + words[i+1:]) or "." for i in range(len(words))]
    drop = base - predict(variants)[:, LABELS.index(emo)]
    st.write(pd.DataFrame({"word": words, "influence": drop}).set_index("word").T)
    st.caption("Positive = removing the word lowers the probability, so the word supports this emotion.")

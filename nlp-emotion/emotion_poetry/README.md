# Fine-Grained Multi-Label Emotion Detection in Poetry and Song Lyrics

Compares TF-IDF + LogReg, fine-tuned XLM-R/MuRIL/RoBERTa, and (optionally) zero-shot LLM prompting.
Includes an emotion-arc visualiser and word-level explanations.

## Setup
    pip install -r requirements.txt

## Run
    python src/baseline.py                              # baseline + saves models/baseline.joblib
    python src/train_transformer.py data/your.csv xlm-roberta-base
    streamlit run src/app.py

## Data format (data/*.csv)
`text,labels` where labels is pipe-separated, e.g. `nostalgia|sadness`.
`data/sample_poems.csv` is a 24-line demo set only. **Replace it with your own 500 to 1000
annotated lines** (see ANNOTATION_GUIDELINES.md). Add public domain poems (Project Gutenberg),
GoEmotions for transfer tests, and a Hinglish/Gujarati subset for novelty.

## To do for the final submission
1. Build and annotate the real dataset, then report Cohen's kappa.
2. Use stratified or iterative splits and run 3 seeds; report mean and std of macro/micro F1.
3. Add the LLM zero-shot baseline and compare.
4. Tune the decision threshold per label on a validation split.
5. Write the error analysis (metaphor, sarcasm, mixed emotions) with 10+ concrete examples.
6. Write the ethics section (copyright for lyrics, subjectivity of emotion).

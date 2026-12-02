"""Fine-tune a transformer for multi-label emotion classification.
Usage: python src/train_transformer.py [csv] [model_name]
Use 'xlm-roberta-base' or 'google/muril-base-cased' for Hinglish/Gujarati,
'roberta-base' for English poems."""
import sys, numpy as np
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)
from sklearn.metrics import f1_score
from common import LABELS, load_data, split, report

path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_poems.csv"
name = sys.argv[2] if len(sys.argv) > 2 else "xlm-roberta-base"

texts, Y = load_data(path)
Xtr, Xte, Ytr, Yte = split(texts, Y)
tok = AutoTokenizer.from_pretrained(name)


def make_ds(X, Y):
    enc = tok(X, truncation=True, padding="max_length", max_length=64)
    d = dict(enc)
    d["labels"] = Y.tolist()
    return Dataset.from_dict(d)


tr, te = make_ds(Xtr, Ytr), make_ds(Xte, Yte)
model = AutoModelForSequenceClassification.from_pretrained(
    name, num_labels=len(LABELS), problem_type="multi_label_classification",
    id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})


def metrics(p):
    pred = (1 / (1 + np.exp(-p.predictions)) >= 0.5).astype(int)
    return {"macro_f1": f1_score(p.label_ids, pred, average="macro", zero_division=0),
            "micro_f1": f1_score(p.label_ids, pred, average="micro", zero_division=0)}


args = TrainingArguments(output_dir="models/ckpt", num_train_epochs=8,
                         per_device_train_batch_size=8, learning_rate=3e-5,
                         eval_strategy="epoch", save_strategy="no",
                         logging_steps=10, report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=te,
                  compute_metrics=metrics)
trainer.train()

logits = trainer.predict(te).predictions
pred = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)
report(Yte, pred, name)
trainer.save_model("models/transformer")
tok.save_pretrained("models/transformer")
print("Saved models/transformer")

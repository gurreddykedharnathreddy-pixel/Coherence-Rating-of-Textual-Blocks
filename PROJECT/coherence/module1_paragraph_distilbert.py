"""
MODULE 1 — Paragraph-Level Fine-Tuned DistilBERT
Task   : Tri-class coherence classification at paragraph level
Dataset: Coherence_bert_cls_embeddings_in_.csv
         515 paragraphs  |  Labels 1,2,3
         Sentences grouped by para_id → joined into full paragraph text

Architecture:
    Paragraph → DistilBERT Tokenizer → Token IDs + Attention Masks
    → DistilBERT Encoder → [CLS] → Dropout → Dense → Softmax → Class

Requirements:
    pip install transformers datasets torch scikit-learn
    pip install accelerate>=0.26.0 matplotlib seaborn
"""

# ─── IMPORTS ───────────────────────────────────────────────────────────────────
import os, warnings, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix
)

import torch
from datasets import Dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)

warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 65)
print("  MODULE 1 — Paragraph-Level DistilBERT Classifier")
print("=" * 65)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n  Device : {device.upper()}")

# ─── STEP 1 — CREATE PARAGRAPH DATASET ───────────────────────────────────────
print("\n[STEP 1] Building paragraph-level dataset...")
df = pd.read_csv("Coherence_bert_cls_embeddings(in) (1).csv")
print(f"  Sentence-level rows : {df.shape[0]}")

paragraph_df = df.groupby("para_id").agg(
    paragraph=("sentence", lambda x: " ".join(x)),
    label=("label", "first")
).reset_index()

print(f"  Paragraph-level rows: {paragraph_df.shape[0]}")
print(f"  Label distribution  : {paragraph_df['label'].value_counts().to_dict()}")
print(f"  Avg paragraph length: {paragraph_df['paragraph'].str.split().str.len().mean():.0f} words")

# ─── STEP 2 — ENCODE LABELS ───────────────────────────────────────────────────
print("\n[STEP 2] Encoding labels (1,2,3 → 0,1,2)...")
le = LabelEncoder()
paragraph_df["label"] = le.fit_transform(paragraph_df["label"])
CLASS_NAMES = [f"Class {c}" for c in le.classes_]
print(f"  Classes : {le.classes_.tolist()} → [0, 1, 2]")

# ─── STEP 3 — TRAIN / TEST SPLIT ─────────────────────────────────────────────
print("\n[STEP 3] Stratified Train/Test Split (80/20)...")
train_texts, test_texts, train_labels, test_labels = train_test_split(
    paragraph_df["paragraph"].tolist(),
    paragraph_df["label"].tolist(),
    test_size=0.2,
    stratify=paragraph_df["label"],
    random_state=SEED
)

# Val split from train
train_texts, val_texts, train_labels, val_labels = train_test_split(
    train_texts, train_labels,
    test_size=0.10,
    stratify=train_labels,
    random_state=SEED
)
print(f"  Train : {len(train_texts)}")
print(f"  Val   : {len(val_texts)}")
print(f"  Test  : {len(test_texts)}")

# ─── STEP 4 — LOAD TOKENIZER ─────────────────────────────────────────────────
print("\n[STEP 4] Loading DistilBERT tokenizer...")
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
print("  Tokenizer loaded.")

# ─── STEP 5 — TOKENIZATION ───────────────────────────────────────────────────
print("\n[STEP 5] Tokenizing paragraphs (max_length=256)...")
MAX_LEN = 256

train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=MAX_LEN)
val_encodings   = tokenizer(val_texts,   truncation=True, padding=True, max_length=MAX_LEN)
test_encodings  = tokenizer(test_texts,  truncation=True, padding=True, max_length=MAX_LEN)

print(f"  Train token matrix : {len(train_encodings['input_ids'])} × "
      f"{len(train_encodings['input_ids'][0])}")

# ─── STEP 6 — CREATE DATASET OBJECTS ─────────────────────────────────────────
print("\n[STEP 6] Creating HuggingFace Dataset objects...")

def make_dataset(encodings, labels):
    ds = Dataset.from_dict({
        "input_ids":      encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels":         labels
    })
    return ds.with_format("torch")

train_dataset = make_dataset(train_encodings, train_labels)
val_dataset   = make_dataset(val_encodings,   val_labels)
test_dataset  = make_dataset(test_encodings,  test_labels)

print(f"  train_dataset : {train_dataset}")

# ─── STEP 7 — LOAD MODEL ─────────────────────────────────────────────────────
print("\n[STEP 7] Loading DistilBertForSequenceClassification (3 classes)...")
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=3
)
model.to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Model loaded on {device.upper()}  |  Parameters: {n_params:,}")

# ─── STEP 8 — METRICS ────────────────────────────────────────────────────────
print("\n[STEP 8] Defining evaluation metrics...")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    acc = accuracy_score(labels, predictions)
    f1  = f1_score(labels, predictions, average='macro', zero_division=0)
    return {"accuracy": acc, "macro_f1": f1}

# ─── STEP 9 — TRAINING ARGUMENTS ─────────────────────────────────────────────
print("\n[STEP 9] Configuring TrainingArguments...")
os.makedirs("./module1_results", exist_ok=True)

training_args = TrainingArguments(
    output_dir="./module1_results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    logging_steps=10,
    report_to="none",
    seed=SEED,
    fp16=torch.cuda.is_available(),
)

# ─── STEP 10 — TRAINER ───────────────────────────────────────────────────────
print("\n[STEP 10] Creating Trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

# ─── STEP 11 — TRAIN ─────────────────────────────────────────────────────────
print("\n[STEP 11] Training DistilBERT...")
print("  (~3–5 min on GPU, ~10–20 min on CPU)")
print("-" * 65)
train_result = trainer.train()
print("-" * 65)
print(f"  Training complete | Runtime: {train_result.metrics['train_runtime']:.1f}s")

# ─── STEP 12 — EVALUATION ────────────────────────────────────────────────────
print("\n[STEP 12] Evaluating on Test Set...")
results = trainer.evaluate(eval_dataset=test_dataset)

# Full reports — train and test
train_preds = trainer.predict(train_dataset)
test_preds  = trainer.predict(test_dataset)

y_train_pred = np.argmax(train_preds.predictions, axis=-1)
y_test_pred  = np.argmax(test_preds.predictions,  axis=-1)
y_train_true = np.array(train_dataset["labels"])
y_test_true  = np.array(test_dataset["labels"])

train_acc = accuracy_score(y_train_true, y_train_pred)
test_acc  = accuracy_score(y_test_true,  y_test_pred)
train_f1  = f1_score(y_train_true, y_train_pred, average='macro', zero_division=0)
test_f1   = f1_score(y_test_true,  y_test_pred,  average='macro', zero_division=0)

print("\n" + "=" * 65)
print("  MODULE 1 RESULTS")
print("=" * 65)
print(f"\n  Train Accuracy : {train_acc:.4f}  |  Test Accuracy : {test_acc:.4f}")
print(f"  Train Macro F1 : {train_f1:.4f}  |  Test Macro F1 : {test_f1:.4f}")
print(f"  Accuracy Gap   : {train_acc - test_acc:.4f}")
print(f"  F1 Gap         : {train_f1 - test_f1:.4f}")

print("\n--- TRAIN Classification Report ---")
print(classification_report(y_train_true, y_train_pred,
                             target_names=CLASS_NAMES, zero_division=0))
print("--- TEST Classification Report ---")
print(classification_report(y_test_true, y_test_pred,
                             target_names=CLASS_NAMES, zero_division=0))

# Overfit verdict
gap = train_f1 - test_f1
verdict = ("No significant overfitting." if gap < 0.05 else
           "Mild overfitting — consider more epochs or higher dropout." if gap < 0.15 else
           "Significant overfitting — reduce epochs or use data augmentation.")
print(f"\n  Overfit Verdict: {verdict}")

# ── Plots ─────────────────────────────────────────────────────────────────────
# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Module 1 — Paragraph DistilBERT Confusion Matrices",
             fontsize=13, fontweight='bold')
for ax, yt, yp, title in [
    (axes[0], y_train_true, y_train_pred, "Train Set"),
    (axes[1], y_test_true,  y_test_pred,  "Test Set"),
]:
    cm = confusion_matrix(yt, yp)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax.set_title(f"{title} Confusion Matrix")
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("module1_confusion_matrices.png", dpi=150, bbox_inches='tight')
print("\n  Saved: module1_confusion_matrices.png")

# Training curves
log_history = trainer.state.log_history
val_acc_hist, val_f1_hist, val_loss_hist = [], [], []
for e in log_history:
    if 'eval_accuracy' in e:
        val_acc_hist.append(e['eval_accuracy'])
        val_f1_hist.append(e.get('eval_macro_f1', float('nan')))
        val_loss_hist.append(e['eval_loss'])

epochs_range = list(range(1, len(val_acc_hist) + 1))
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
fig2.suptitle("Module 1 — DistilBERT Training Curves", fontsize=12, fontweight='bold')
axes2[0].plot(epochs_range, val_loss_hist, 'o-', color='steelblue', label='Val Loss')
axes2[0].set_title("Validation Loss"); axes2[0].set_xlabel("Epoch")
axes2[0].set_ylabel("Loss"); axes2[0].legend()
axes2[1].plot(epochs_range, val_acc_hist,  'o-', color='green',     label='Val Accuracy')
axes2[1].plot(epochs_range, val_f1_hist,   's--', color='purple',   label='Val Macro F1')
axes2[1].set_title("Val Accuracy & F1"); axes2[1].set_xlabel("Epoch")
axes2[1].set_ylim(0, 1); axes2[1].legend()
plt.tight_layout()
plt.savefig("module1_training_curves.png", dpi=150, bbox_inches='tight')
print("  Saved: module1_training_curves.png")

# Save model
model.save_pretrained("./module1_distilbert_model")
tokenizer.save_pretrained("./module1_distilbert_model")
print("  Model saved → ./module1_distilbert_model/")

print("\n  Module 1 complete.")

"""
Pipeline 4 — Fine-Tuned BERT for Tri-Class Coherence Classification
Dataset : Coherence_bert_cls_embeddings_in_.csv
Labels  : 1, 2, 3  →  encoded as 0, 1, 2

Architecture:
    Sentence → BERT Tokenizer → Token IDs + Attention Masks
    → BERT Encoder → [CLS] Representation
    → Dropout(0.3) → Linear Layer → Softmax → Tri-Class Prediction

Requirements:
    pip install transformers datasets torch scikit-learn
    pip install accelerate>=0.26.0          # needed by Trainer
    pip install matplotlib seaborn pandas numpy
"""

# ─── IMPORTS ───────────────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix
)

import torch
from datasets import Dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
import evaluate

warnings.filterwarnings('ignore')

# ─── REPRODUCIBILITY ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 65)
print("  PIPELINE 4 — Fine-Tuned BERT (bert-base-uncased)")
print("=" * 65)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n  Device: {device.upper()}")

# ─── 1. LOAD DATA ──────────────────────────────────────────────────────────────
print("\n[1] Loading dataset...")
df = pd.read_csv("Coherence_bert_cls_embeddings(in) (1).csv")
print(f"    Rows: {df.shape[0]}  |  Columns: {df.columns.tolist()}")
print(f"    Label distribution: {df['label'].value_counts().to_dict()}")

# ─── 2. LABEL ENCODING ────────────────────────────────────────────────────────
print("\n[2] Encoding labels  (1,2,3 → 0,1,2)...")
encoder = LabelEncoder()
df['encoded_label'] = encoder.fit_transform(df['label'])   # 0, 1, 2
CLASS_NAMES = ['Class 1', 'Class 2', 'Class 3']
NUM_CLASSES = 3
print(f"    Original classes : {encoder.classes_.tolist()}")
print(f"    Encoded classes  : [0, 1, 2]")

# ─── 3. TRAIN / TEST SPLIT ────────────────────────────────────────────────────
print("\n[3] Stratified Train/Test Split  (80 / 20)...")
X = df['sentence'].values
y = df['encoded_label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

# Further split train → train + validation (90/10 of train)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.10, random_state=SEED, stratify=y_train
)

print(f"    Train : {len(X_train)}")
print(f"    Val   : {len(X_val)}")
print(f"    Test  : {len(X_test)}")

# ─── 4. LOAD BERT TOKENIZER ───────────────────────────────────────────────────
MODEL_NAME = "bert-base-uncased"
print(f"\n[4] Loading tokenizer  →  {MODEL_NAME}...")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
print("    Tokenizer loaded.")

# ─── 5. TOKENIZATION ──────────────────────────────────────────────────────────
print("\n[5] Tokenizing sentences  (max_length=128)...")
MAX_LEN = 128

def tokenize(texts, labels):
    enc = tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors=None    # return Python lists; Dataset handles tensors
    )
    return enc, list(labels)

train_enc, train_labels = tokenize(X_train, y_train)
val_enc,   val_labels   = tokenize(X_val,   y_val)
test_enc,  test_labels  = tokenize(X_test,  y_test)

print(f"    Token matrix (train): "
      f"{len(train_enc['input_ids'])} × {len(train_enc['input_ids'][0])}")

# ─── 6. CREATE HuggingFace DATASETS ──────────────────────────────────────────
print("\n[6] Building HuggingFace Dataset objects...")

train_dataset = Dataset.from_dict({
    "input_ids":      train_enc["input_ids"],
    "attention_mask": train_enc["attention_mask"],
    "labels":         train_labels
})

val_dataset = Dataset.from_dict({
    "input_ids":      val_enc["input_ids"],
    "attention_mask": val_enc["attention_mask"],
    "labels":         val_labels
})

test_dataset = Dataset.from_dict({
    "input_ids":      test_enc["input_ids"],
    "attention_mask": test_enc["attention_mask"],
    "labels":         test_labels
})

# Cast to torch tensors
train_dataset = train_dataset.with_format("torch")
val_dataset   = val_dataset.with_format("torch")
test_dataset  = test_dataset.with_format("torch")

print(f"    train_dataset: {train_dataset}")
print(f"    val_dataset  : {val_dataset}")
print(f"    test_dataset : {test_dataset}")

# ─── 7. LOAD FINE-TUNING MODEL ────────────────────────────────────────────────
print(f"\n[7] Loading {MODEL_NAME} for Sequence Classification (3 classes)...")
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    hidden_dropout_prob=0.3,          # Dropout(0.3) on [CLS] → Dense
    attention_probs_dropout_prob=0.1
)
model.to(device)
print(f"    Model loaded on {device.upper()}")

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"    Total parameters    : {total_params:,}")
print(f"    Trainable parameters: {trainable_params:,}")

# ─── 8. DEFINE EVALUATION METRICS ────────────────────────────────────────────
print("\n[8] Defining evaluation metrics...")

accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=predictions, references=labels)

    # per-class F1 via sklearn
    report = classification_report(
        labels, predictions,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )
    return {
        "accuracy":       acc["accuracy"],
        "macro_f1":       report["macro avg"]["f1-score"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall":   report["macro avg"]["recall"],
    }

# ─── 9. TRAINING CONFIGURATION ────────────────────────────────────────────────
print("\n[9] Setting up TrainingArguments...")

OUTPUT_DIR = "./bert_coherence_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    # ── Core hyperparameters (as specified) ───────────────────────────────────
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,

    # ── Evaluation & checkpointing ────────────────────────────────────────────
    eval_strategy="epoch",          # evaluate after every epoch
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,

    # ── Logging ───────────────────────────────────────────────────────────────
    logging_dir=f"{OUTPUT_DIR}/logs",
    logging_steps=50,
    report_to="none",               # disable W&B / HF Hub logging

    # ── Reproducibility ───────────────────────────────────────────────────────
    seed=SEED,

    # ── Performance ───────────────────────────────────────────────────────────
    fp16=torch.cuda.is_available(),  # mixed precision if GPU available
    dataloader_num_workers=0,
)

print("    Hyperparameters:")
print(f"      learning_rate : {training_args.learning_rate}")
print(f"      batch_size    : {training_args.per_device_train_batch_size}")
print(f"      epochs        : {training_args.num_train_epochs}")
print(f"      weight_decay  : {training_args.weight_decay}")

# ─── 10. CREATE TRAINER ───────────────────────────────────────────────────────
print("\n[10] Creating Trainer...")

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
print("    Trainer ready.")

# ─── 11. TRAIN ────────────────────────────────────────────────────────────────
print("\n[11] Fine-tuning BERT...")
print("     (This takes ~5–15 min on CPU, ~2–3 min on GPU)")
print("-" * 65)

train_result = trainer.train()

print("-" * 65)
print(f"\n    Training complete.")
print(f"    Total training time : {train_result.metrics['train_runtime']:.1f}s")
print(f"    Train samples/sec   : {train_result.metrics['train_samples_per_second']:.2f}")

# ─── 12. EVALUATE ON TEST SET ─────────────────────────────────────────────────
print("\n[12] Evaluating on Test Set...")
test_results = trainer.evaluate(eval_dataset=test_dataset)

print("\n  Test Set Metrics:")
for k, v in test_results.items():
    if isinstance(v, float):
        print(f"    {k:<30}: {v:.4f}")

# ─── 13. PREDICTIONS & FULL REPORT ───────────────────────────────────────────
print("\n[13] Generating predictions and full classification report...")

# Train set predictions (for overfit analysis)
train_preds_out = trainer.predict(train_dataset)
y_train_pred    = np.argmax(train_preds_out.predictions, axis=-1)

# Test set predictions
test_preds_out = trainer.predict(test_dataset)
y_test_pred    = np.argmax(test_preds_out.predictions, axis=-1)

# True labels
y_train_true = np.array(train_dataset["labels"])
y_test_true  = np.array(test_dataset["labels"])

train_acc = accuracy_score(y_train_true, y_train_pred)
test_acc  = accuracy_score(y_test_true,  y_test_pred)

train_rpt_dict = classification_report(
    y_train_true, y_train_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
)
test_rpt_dict  = classification_report(
    y_test_true, y_test_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
)

print("\n" + "=" * 65)
print("  EVALUATION RESULTS")
print("=" * 65)
print(f"\n  Train Accuracy : {train_acc:.4f}  ({train_acc*100:.2f}%)")
print(f"  Test  Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")

print("\n--- TRAIN SET Classification Report ---")
print(classification_report(
    y_train_true, y_train_pred, target_names=CLASS_NAMES, zero_division=0
))

print("--- TEST SET Classification Report ---")
print(classification_report(
    y_test_true, y_test_pred, target_names=CLASS_NAMES, zero_division=0
))

# ─── 14. OVERFIT ANALYSIS ────────────────────────────────────────────────────
train_f1 = train_rpt_dict['macro avg']['f1-score']
test_f1  = test_rpt_dict['macro avg']['f1-score']
gap_acc  = train_acc - test_acc
gap_f1   = train_f1  - test_f1

print("=" * 65)
print("  OVERFIT ANALYSIS")
print("=" * 65)

metrics_list = ['Accuracy', 'Precision', 'Recall', 'Macro F1']
train_vals = [
    train_acc,
    train_rpt_dict['macro avg']['precision'],
    train_rpt_dict['macro avg']['recall'],
    train_f1,
]
test_vals  = [
    test_acc,
    test_rpt_dict['macro avg']['precision'],
    test_rpt_dict['macro avg']['recall'],
    test_f1,
]

summary = pd.DataFrame({
    'Metric': metrics_list,
    'Train' : [f"{v:.4f}" for v in train_vals],
    'Test'  : [f"{v:.4f}" for v in test_vals],
    'Gap'   : [f"{abs(t-s):.4f}" for t, s in zip(train_vals, test_vals)],
})
print(f"\n{summary.to_string(index=False)}")

if gap_f1 < 0.05:
    verdict = "No significant overfitting — model generalises well."
elif gap_f1 < 0.10:
    verdict = "Mild overfitting — consider more dropout or early stopping."
else:
    verdict = "Significant overfitting — reduce epochs or increase dropout."
print(f"\n  Verdict: {verdict}")

# ─── 15. TRAINING HISTORY CURVES ─────────────────────────────────────────────
print("\n[15] Plotting training curves...")

# Extract epoch-level logs from trainer state
log_history = trainer.state.log_history

epoch_train_loss, epoch_val_loss = [], []
epoch_val_acc, epoch_val_f1      = [], []

for entry in log_history:
    if 'eval_loss' in entry:
        epoch_val_loss.append(entry['eval_loss'])
        epoch_val_acc.append(entry.get('eval_accuracy', float('nan')))
        epoch_val_f1.append(entry.get('eval_macro_f1', float('nan')))
    if 'loss' in entry and 'eval_loss' not in entry:
        epoch_train_loss.append(entry['loss'])

# Compute approximate per-epoch train loss (average over steps in each epoch)
steps_per_epoch = len(epoch_train_loss) // max(len(epoch_val_loss), 1)
epoch_avg_loss = [
    np.mean(epoch_train_loss[i*steps_per_epoch:(i+1)*steps_per_epoch])
    for i in range(len(epoch_val_loss))
] if steps_per_epoch > 0 else epoch_train_loss

epochs_range = list(range(1, len(epoch_val_loss) + 1))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Pipeline 4 — Fine-Tuned BERT Training History", fontsize=13, fontweight='bold')

# Loss
if epoch_avg_loss:
    axes[0].plot(epochs_range[:len(epoch_avg_loss)], epoch_avg_loss, 'o-', label='Train Loss', color='steelblue')
axes[0].plot(epochs_range, epoch_val_loss, 's--', label='Val Loss', color='darkorange')
axes[0].set_title("Loss per Epoch"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].legend(); axes[0].set_xticks(epochs_range)

# Accuracy
axes[1].plot(epochs_range, epoch_val_acc, 's--o', color='green', label='Val Accuracy')
axes[1].set_title("Validation Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0, 1); axes[1].legend(); axes[1].set_xticks(epochs_range)

# Macro F1
axes[2].plot(epochs_range, epoch_val_f1, 's--o', color='purple', label='Val Macro F1')
axes[2].set_title("Validation Macro F1"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Macro F1")
axes[2].set_ylim(0, 1); axes[2].legend(); axes[2].set_xticks(epochs_range)

plt.tight_layout()
plt.savefig("bert_training_curves.png", dpi=150, bbox_inches='tight')
print("    Saved: bert_training_curves.png")

# ─── 16. CONFUSION MATRICES ──────────────────────────────────────────────────
print("[16] Plotting confusion matrices...")

fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
fig2.suptitle("Pipeline 4 — Fine-Tuned BERT Confusion Matrices",
              fontsize=13, fontweight='bold')

for ax, y_true, y_pred, title in [
    (axes2[0], y_train_true, y_train_pred, "Train Set"),
    (axes2[1], y_test_true,  y_test_pred,  "Test Set"),
]:
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    ax.set_title(f"{title} Confusion Matrix", fontsize=11)
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")

plt.tight_layout()
plt.savefig("bert_confusion_matrices.png", dpi=150, bbox_inches='tight')
print("    Saved: bert_confusion_matrices.png")

# ─── 17. METRIC BAR CHART ────────────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(9, 5))
x, w = np.arange(len(metrics_list)), 0.35
b1 = ax3.bar(x - w/2, train_vals, w, label='Train', color='steelblue',  alpha=0.85)
b2 = ax3.bar(x + w/2, test_vals,  w, label='Test',  color='darkorange', alpha=0.85)
ax3.set_title("Pipeline 4 — Train vs Test Metrics (Fine-Tuned BERT)")
ax3.set_xticks(x); ax3.set_xticklabels(metrics_list)
ax3.set_ylim(0, 1.15); ax3.legend()
ax3.bar_label(b1, fmt='%.3f', padding=3, fontsize=9)
ax3.bar_label(b2, fmt='%.3f', padding=3, fontsize=9)
plt.tight_layout()
plt.savefig("bert_metrics_comparison.png", dpi=150, bbox_inches='tight')
print("    Saved: bert_metrics_comparison.png")

# ─── 18. SAVE MODEL ──────────────────────────────────────────────────────────
print("\n[18] Saving fine-tuned model...")
model.save_pretrained("./bert_coherence_model")
tokenizer.save_pretrained("./bert_coherence_model")
print("    Model saved to ./bert_coherence_model/")

# ─── 19. INFERENCE EXAMPLE ───────────────────────────────────────────────────
print("\n[19] Inference Example...")
model.eval()
sample_sentences = [
    "The results show a clear improvement in performance across all metrics.",
    "The method was applied.",
    "However, despite the initial promising results, further analysis revealed inconsistencies.",
]
label_map = {0: "Class 1", 1: "Class 2", 2: "Class 3"}

for sent in sample_sentences:
    inputs = tokenizer(
        sent, return_tensors="pt",
        truncation=True, max_length=MAX_LEN, padding=True
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
    pred  = int(np.argmax(probs))
    print(f"\n  Input  : {sent[:70]}")
    print(f"  Pred   : {label_map[pred]}  "
          f"| Probs: C1={probs[0]:.3f}  C2={probs[1]:.3f}  C3={probs[2]:.3f}")

print("\n" + "=" * 65)
print("  PIPELINE 4 COMPLETE")
print("=" * 65)
print(f"\n  Final Test Accuracy : {test_acc:.4f}")
print(f"  Final Test Macro F1 : {test_f1:.4f}")
print("\n  Output files:")
print("    bert_training_curves.png")
print("    bert_confusion_matrices.png")
print("    bert_metrics_comparison.png")
print("    ./bert_coherence_model/  (saved model)")
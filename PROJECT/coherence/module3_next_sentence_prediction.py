"""
MODULE 3 — Next Sentence Prediction (NSP)
Task   : Binary classification — does Sentence B logically follow Sentence A?
Dataset: Coherence_bert_cls_embeddings_in_.csv
         3,682 positive pairs (adjacent sentences) + 3,682 negative pairs
         = 7,364 total pairs

Architecture:
    (Sentence A, Sentence B) → BERT Tokenizer (pair encoding)
    → BERT Encoder → [CLS] → Dropout → Dense → Softmax → {0: Incoherent, 1: Coherent}

Requirements:
    pip install transformers datasets torch scikit-learn
    pip install accelerate>=0.26.0 matplotlib seaborn
"""

# ─── IMPORTS ───────────────────────────────────────────────────────────────────
import os, random, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve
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

warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 65)
print("  MODULE 3 — Next Sentence Prediction (NSP)")
print("=" * 65)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n  Device: {device.upper()}")

# ─── STEP 1 — LOAD DATA ───────────────────────────────────────────────────────
print("\n[STEP 1] Loading dataset...")
df = pd.read_csv("Coherence_bert_cls_embeddings_in_.csv")
print(f"  Rows: {df.shape[0]}  |  Paragraphs: {df['para_id'].nunique()}")

# ─── STEP 2 — BUILD POSITIVE PAIRS ───────────────────────────────────────────
print("\n[STEP 2] Building positive pairs (adjacent sentences)...")
positive_pairs = []

for para_id, group in df.groupby("para_id"):
    sentences = group["sentence"].tolist()
    for i in range(len(sentences) - 1):
        positive_pairs.append((
            sentences[i],       # Sentence A
            sentences[i + 1],   # Sentence B (next)
            1                   # label: coherent
        ))

print(f"  Positive pairs: {len(positive_pairs)}")

# ─── STEP 3 — BUILD NEGATIVE PAIRS ───────────────────────────────────────────
print("\n[STEP 3] Building negative pairs (random cross-paragraph sentences)...")

# Collect all sentences with their para_id
all_sents_by_para = df.groupby("para_id")["sentence"].apply(list).to_dict()
all_para_ids      = list(all_sents_by_para.keys())

negative_pairs = []
random.seed(SEED)

for para_id, group in df.groupby("para_id"):
    sentences = group["sentence"].tolist()
    for i in range(len(sentences) - 1):
        sent_a = sentences[i]
        # Pick a random sentence from a DIFFERENT paragraph
        other_para = random.choice(
            [p for p in all_para_ids if p != para_id]
        )
        sent_b_neg = random.choice(all_sents_by_para[other_para])
        negative_pairs.append((
            sent_a,
            sent_b_neg,
            0   # label: incoherent
        ))

print(f"  Negative pairs: {len(negative_pairs)}")

# ─── STEP 4 — COMBINE & SHUFFLE ──────────────────────────────────────────────
print("\n[STEP 4] Combining and shuffling dataset...")
all_pairs = positive_pairs + negative_pairs
random.shuffle(all_pairs)

sent_a_list = [p[0] for p in all_pairs]
sent_b_list = [p[1] for p in all_pairs]
label_list  = [p[2] for p in all_pairs]

pair_df = pd.DataFrame({
    'sent_a': sent_a_list,
    'sent_b': sent_b_list,
    'label' : label_list
})

print(f"  Total pairs : {len(pair_df)}")
print(f"  Label dist  : {pair_df['label'].value_counts().to_dict()}")

# ─── STEP 5 — TRAIN / VAL / TEST SPLIT ───────────────────────────────────────
print("\n[STEP 5] Stratified Train/Val/Test Split (72/8/20)...")
X_idx = np.arange(len(pair_df))

idx_train, idx_test = train_test_split(
    X_idx, test_size=0.20, random_state=SEED,
    stratify=pair_df['label'].values
)
idx_train, idx_val = train_test_split(
    idx_train, test_size=0.10, random_state=SEED,
    stratify=pair_df['label'].values[idx_train]
)

train_df = pair_df.iloc[idx_train].reset_index(drop=True)
val_df   = pair_df.iloc[idx_val].reset_index(drop=True)
test_df  = pair_df.iloc[idx_test].reset_index(drop=True)

print(f"  Train: {len(train_df)}  |  Val: {len(val_df)}  |  Test: {len(test_df)}")

# ─── STEP 6 — LOAD BERT TOKENIZER ────────────────────────────────────────────
print("\n[STEP 6] Loading BERT tokenizer (bert-base-uncased)...")
MODEL_NAME = "bert-base-uncased"
tokenizer  = BertTokenizer.from_pretrained(MODEL_NAME)
MAX_LEN    = 128
print("  Tokenizer loaded.")

# ─── STEP 7 — TOKENIZATION (PAIR ENCODING) ───────────────────────────────────
print("\n[STEP 7] Tokenizing sentence pairs...")

def tokenize_pairs(df_split):
    enc = tokenizer(
        list(df_split['sent_a']),   # Sentence A
        list(df_split['sent_b']),   # Sentence B
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_token_type_ids=True  # BERT uses token_type_ids to separate A/B
    )
    return enc

train_enc = tokenize_pairs(train_df)
val_enc   = tokenize_pairs(val_df)
test_enc  = tokenize_pairs(test_df)

print(f"  Pair token matrix (train): "
      f"{len(train_enc['input_ids'])} × {len(train_enc['input_ids'][0])}")

# ─── STEP 8 — HuggingFace DATASETS ───────────────────────────────────────────
print("\n[STEP 8] Creating HuggingFace Dataset objects...")

def make_dataset(enc, df_split):
    d = {
        "input_ids":       enc["input_ids"],
        "attention_mask":  enc["attention_mask"],
        "labels":          df_split["label"].tolist()
    }
    if "token_type_ids" in enc:
        d["token_type_ids"] = enc["token_type_ids"]
    return Dataset.from_dict(d).with_format("torch")

train_dataset = make_dataset(train_enc, train_df)
val_dataset   = make_dataset(val_enc,   val_df)
test_dataset  = make_dataset(test_enc,  test_df)
print(f"  Datasets created: {train_dataset}")

# ─── STEP 9 — LOAD MODEL ─────────────────────────────────────────────────────
print("\n[STEP 9] Loading BertForSequenceClassification (num_labels=2)...")
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,               # 0=incoherent, 1=coherent
    hidden_dropout_prob=0.3,
)
model.to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Model on {device.upper()}  |  Parameters: {n_params:,}")

# ─── STEP 10 — METRICS ───────────────────────────────────────────────────────
print("\n[STEP 10] Defining evaluation metrics...")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average='binary', zero_division=0)
    return {"accuracy": acc, "f1": f1}

# ─── STEP 11 — TRAINING ARGUMENTS ────────────────────────────────────────────
print("\n[STEP 11] Configuring TrainingArguments...")
os.makedirs("./module3_results", exist_ok=True)

training_args = TrainingArguments(
    output_dir="./module3_results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,  # larger batch ok for binary
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=50,
    report_to="none",
    seed=SEED,
    fp16=torch.cuda.is_available(),
)

# ─── STEP 12 — TRAINER ───────────────────────────────────────────────────────
print("\n[STEP 12] Creating Trainer...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

# ─── STEP 13 — TRAIN ─────────────────────────────────────────────────────────
print("\n[STEP 13] Training NSP model...")
print("  (~5–10 min on GPU, ~25–40 min on CPU)")
print("-" * 65)
train_result = trainer.train()
print("-" * 65)
print(f"  Training complete | Runtime: {train_result.metrics['train_runtime']:.1f}s")

# ─── STEP 14 — EVALUATE ──────────────────────────────────────────────────────
print("\n[STEP 14] Evaluating on Test Set...")

# Train predictions (overfit analysis)
train_preds_out = trainer.predict(train_dataset)
test_preds_out  = trainer.predict(test_dataset)

y_train_pred  = np.argmax(train_preds_out.predictions, axis=-1)
y_test_pred   = np.argmax(test_preds_out.predictions,  axis=-1)
y_train_true  = np.array(train_dataset["labels"])
y_test_true   = np.array(test_dataset["labels"])

# Probabilities for ROC-AUC
prob_train = torch.softmax(torch.tensor(train_preds_out.predictions), dim=-1).numpy()[:, 1]
prob_test  = torch.softmax(torch.tensor(test_preds_out.predictions),  dim=-1).numpy()[:, 1]

train_acc = accuracy_score(y_train_true, y_train_pred)
test_acc  = accuracy_score(y_test_true,  y_test_pred)
train_f1  = f1_score(y_train_true, y_train_pred, average='binary', zero_division=0)
test_f1   = f1_score(y_test_true,  y_test_pred,  average='binary', zero_division=0)
test_auc  = roc_auc_score(y_test_true, prob_test)

CLASS_NAMES = ["Incoherent (0)", "Coherent (1)"]

print("\n" + "=" * 65)
print("  MODULE 3 RESULTS — NSP Binary Classification")
print("=" * 65)
print(f"\n  Train Accuracy : {train_acc:.4f}  |  Test Accuracy : {test_acc:.4f}")
print(f"  Train F1       : {train_f1:.4f}  |  Test F1       : {test_f1:.4f}")
print(f"  Test ROC-AUC   : {test_auc:.4f}")
print(f"\n  Accuracy Gap   : {train_acc - test_acc:.4f}")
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
           "Mild overfitting." if gap < 0.15 else
           "Significant overfitting.")
print(f"  Overfit Verdict: {verdict}")

# ─── PLOTS ───────────────────────────────────────────────────────────────────
print("\n[15] Generating plots...")

# ── Confusion matrices ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Module 3 — NSP Confusion Matrices", fontsize=13, fontweight='bold')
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
plt.savefig("module3_confusion_matrices.png", dpi=150, bbox_inches='tight')
print("  Saved: module3_confusion_matrices.png")

# ── ROC Curve ─────────────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test_true, prob_test)
fig2, ax2 = plt.subplots(figsize=(6, 5))
ax2.plot(fpr, tpr, lw=2, color='steelblue',
         label=f"NSP BERT (AUC = {test_auc:.3f})")
ax2.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.500)')
ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
ax2.set_title("Module 3 — ROC Curve (NSP)")
ax2.legend(); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("module3_roc_curve.png", dpi=150, bbox_inches='tight')
print("  Saved: module3_roc_curve.png")

# ── Training curves ───────────────────────────────────────────────────────────
log_history = trainer.state.log_history
val_acc_h, val_f1_h, val_loss_h = [], [], []
for e in log_history:
    if 'eval_accuracy' in e:
        val_acc_h.append(e['eval_accuracy'])
        val_f1_h.append(e.get('eval_f1', float('nan')))
        val_loss_h.append(e['eval_loss'])

epochs_range = list(range(1, len(val_acc_h) + 1))
fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4))
fig3.suptitle("Module 3 — NSP Training Curves", fontsize=12, fontweight='bold')
axes3[0].plot(epochs_range, val_loss_h, 'o-', color='steelblue', label='Val Loss')
axes3[0].set_title("Validation Loss"); axes3[0].set_xlabel("Epoch")
axes3[0].set_ylabel("Loss"); axes3[0].legend()
axes3[1].plot(epochs_range, val_acc_h, 'o-', color='green',  label='Val Accuracy')
axes3[1].plot(epochs_range, val_f1_h,  's--', color='purple', label='Val F1')
axes3[1].set_title("Val Accuracy & F1")
axes3[1].set_xlabel("Epoch"); axes3[1].set_ylim(0, 1); axes3[1].legend()
plt.tight_layout()
plt.savefig("module3_training_curves.png", dpi=150, bbox_inches='tight')
print("  Saved: module3_training_curves.png")

# ─── SAVE MODEL ──────────────────────────────────────────────────────────────
model.save_pretrained("./module3_nsp_model")
tokenizer.save_pretrained("./module3_nsp_model")
print("  Model saved → ./module3_nsp_model/")

# ─── INFERENCE EXAMPLE ───────────────────────────────────────────────────────
print("\n[16] Inference Examples...")
model.eval()
label_map_nsp = {0: "INCOHERENT", 1: "COHERENT"}
examples = [
    ("The model was trained on a large dataset.",
     "It achieved 92% accuracy on the test set."),
    ("The experiment involved measuring temperature.",
     "The stock market closed higher on Thursday."),
    ("Data preprocessing is a critical step.",
     "Feature scaling improves model convergence."),
]

for sa, sb in examples:
    inputs = tokenizer(sa, sb, return_tensors="pt", truncation=True,
                       max_length=MAX_LEN, padding=True).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
    pred  = int(np.argmax(probs))
    print(f"\n  A: {sa[:65]}")
    print(f"  B: {sb[:65]}")
    print(f"  → {label_map_nsp[pred]}  "
          f"(P_coherent={probs[1]:.3f}, P_incoherent={probs[0]:.3f})")

print("\n" + "=" * 65)
print("  MODULE 3 COMPLETE")
print("=" * 65)
print(f"\n  Test Accuracy : {test_acc:.4f}")
print(f"  Test F1       : {test_f1:.4f}")
print(f"  Test ROC-AUC  : {test_auc:.4f}")
print("\n  Output files:")
print("    module3_confusion_matrices.png")
print("    module3_roc_curve.png")
print("    module3_training_curves.png")
print("    ./module3_nsp_model/")

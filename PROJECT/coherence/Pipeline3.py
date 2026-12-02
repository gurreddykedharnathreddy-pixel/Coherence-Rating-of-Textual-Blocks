"""
Pipeline 3 — TF-IDF + Linear SVM
Task   : Tri-class coherence classification (labels 1, 2, 3)
Dataset: Coherence_bert_cls_embeddings_in_.csv
"""

# ─── IMPORTS ───────────────────────────────────────────────────────────────────
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

import nltk
nltk.download('stopwords',   quiet=True)
nltk.download('wordnet',     quiet=True)
nltk.download('punkt',       quiet=True)
nltk.download('punkt_tab',   quiet=True)
nltk.download('omw-1.4',     quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings('ignore')

# ─── 1. LOAD DATA ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  PIPELINE 3 — TF-IDF + Linear SVM")
print("=" * 60)

df = pd.read_csv("Coherence_bert_cls_embeddings_in_.csv")
print(f"\n[1] Dataset loaded — {df.shape[0]} rows, {df.shape[1]} columns")
print(f"    Label distribution:\n{df['label'].value_counts().to_string()}")

# ─── 2. TEXT PREPROCESSING ────────────────────────────────────────────────────
print("\n[2] Text Preprocessing...")

STOP_WORDS  = set(stopwords.words('english'))
lemmatizer  = WordNetLemmatizer()

def preprocess(text: str) -> str:
    """
    Lowercase → punctuation removal → stopword removal → lemmatization
    """
    text = str(text).lower()                              # lowercase
    text = re.sub(r'[^a-z\s]', ' ', text)                # remove punctuation / digits
    text = re.sub(r'\s+', ' ', text).strip()              # collapse whitespace
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS]  # stopword removal
    tokens = [lemmatizer.lemmatize(t) for t in tokens]   # lemmatization
    return ' '.join(tokens)

df['clean_text'] = df['sentence'].apply(preprocess)

print("    Sample before:", df['sentence'].iloc[0][:80])
print("    Sample after :", df['clean_text'].iloc[0][:80])

# ─── 3. LABEL ENCODING ────────────────────────────────────────────────────────
print("\n[3] Label Encoding...")
encoder = LabelEncoder()
y = encoder.fit_transform(df['label'])          # 1,2,3 → 0,1,2
X_text = df['clean_text'].values
print(f"    Classes: {encoder.classes_}  →  encoded as [0, 1, 2]")

# ─── 4. TRAIN / TEST SPLIT ────────────────────────────────────────────────────
print("\n[4] Train-Test Split (80/20, stratified)...")
X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    X_text, y, test_size=0.20, random_state=42, stratify=y
)
print(f"    Train: {len(X_train_txt)}  |  Test: {len(X_test_txt)}")

# ─── 5. TF-IDF FEATURE EXTRACTION ────────────────────────────────────────────
print("\n[5] TF-IDF Feature Extraction...")
tfidf = TfidfVectorizer(
    max_features=10_000,    # top 10k terms
    ngram_range=(1, 2),     # unigrams + bigrams
    sublinear_tf=True       # apply log(1+tf) — helps with very frequent words
)

X_train_tfidf = tfidf.fit_transform(X_train_txt)  # fit on train only
X_test_tfidf  = tfidf.transform(X_test_txt)        # transform test

print(f"    Train matrix : {X_train_tfidf.shape}")
print(f"    Test  matrix : {X_test_tfidf.shape}")
print(f"    Vocabulary   : {len(tfidf.vocabulary_)} terms")

# ─── 6. MODEL TRAINING — LINEAR SVM ──────────────────────────────────────────
print("\n[6] Training Linear SVM...")
svm = LinearSVC(
    C=1.0,          # regularization strength (lower C = more regularization)
    max_iter=2000,
    random_state=42
)
svm.fit(X_train_tfidf, y_train)
print("    Training complete.")

# ─── 7. PREDICTION ────────────────────────────────────────────────────────────
print("\n[7] Predicting...")
y_train_pred = svm.predict(X_train_tfidf)
y_test_pred  = svm.predict(X_test_tfidf)

# ─── 8. EVALUATION ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  EVALUATION RESULTS")
print("=" * 60)

class_names = ['Class 1', 'Class 2', 'Class 3']

# ── 8a. Accuracy ──────────────────────────────────────────────────────────────
train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test,  y_test_pred)

print(f"\n  Train Accuracy : {train_acc:.4f}  ({train_acc*100:.2f}%)")
print(f"  Test  Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")

# ── 8b. Classification Reports ────────────────────────────────────────────────
print("\n--- TRAIN SET Classification Report ---")
train_report = classification_report(
    y_train, y_train_pred, target_names=class_names
)
print(train_report)

print("--- TEST SET Classification Report ---")
test_report = classification_report(
    y_test, y_test_pred, target_names=class_names
)
print(test_report)

# ── 8c. Overfit Analysis ──────────────────────────────────────────────────────
train_report_dict = classification_report(
    y_train, y_train_pred, target_names=class_names, output_dict=True
)
test_report_dict  = classification_report(
    y_test, y_test_pred, target_names=class_names, output_dict=True
)

train_f1 = train_report_dict['macro avg']['f1-score']
test_f1  = test_report_dict['macro avg']['f1-score']
gap      = train_f1 - test_f1

print("=" * 60)
print("  OVERFIT ANALYSIS")
print("=" * 60)
print(f"\n  Train Accuracy  : {train_acc:.4f}")
print(f"  Test  Accuracy  : {test_acc:.4f}")
print(f"  Accuracy Gap    : {train_acc - test_acc:.4f}")
print(f"\n  Train Macro F1  : {train_f1:.4f}")
print(f"  Test  Macro F1  : {test_f1:.4f}")
print(f"  F1 Gap          : {gap:.4f}")

if gap < 0.05:
    print("\n  Verdict → No significant overfitting detected.")
    print("            Model generalises well to unseen data.")
elif gap < 0.15:
    print("\n  Verdict → Mild overfitting.")
    print("            Consider lowering C or increasing stopword list.")
else:
    print("\n  Verdict → Significant overfitting.")
    print("            Try lower C (e.g. 0.1), or L2 penalty via LinearSVC.")

# ─── 9. CONFUSION MATRICES ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Pipeline 3 — TF-IDF + Linear SVM", fontsize=13, fontweight='bold')

for ax, y_true, y_pred, title in [
    (axes[0], y_train, y_train_pred, "Train Set Confusion Matrix"),
    (axes[1], y_test,  y_test_pred,  "Test Set Confusion Matrix"),
]:
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=class_names, yticklabels=class_names
    )
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")

plt.tight_layout()
plt.savefig("confusion_matrices_svm.png", dpi=150, bbox_inches='tight')
print("\n  Saved: confusion_matrices_svm.png")

# ─── 10. METRIC COMPARISON BAR CHART (Train vs Test) ─────────────────────────
metrics    = ['Accuracy', 'Precision', 'Recall', 'Macro F1']
train_vals = [
    train_acc,
    train_report_dict['macro avg']['precision'],
    train_report_dict['macro avg']['recall'],
    train_f1,
]
test_vals  = [
    test_acc,
    test_report_dict['macro avg']['precision'],
    test_report_dict['macro avg']['recall'],
    test_f1,
]

x    = np.arange(len(metrics))
w    = 0.35

fig2, ax2 = plt.subplots(figsize=(9, 5))
bars1 = ax2.bar(x - w/2, train_vals, w, label='Train', color='steelblue',  alpha=0.85)
bars2 = ax2.bar(x + w/2, test_vals,  w, label='Test',  color='darkorange', alpha=0.85)

ax2.set_xlabel("Metric")
ax2.set_ylabel("Score")
ax2.set_title("Pipeline 3 — Train vs Test Metrics (TF-IDF + Linear SVM)")
ax2.set_xticks(x)
ax2.set_xticklabels(metrics)
ax2.set_ylim(0, 1.1)
ax2.legend()
ax2.bar_label(bars1, fmt='%.3f', padding=3, fontsize=9)
ax2.bar_label(bars2, fmt='%.3f', padding=3, fontsize=9)

plt.tight_layout()
plt.savefig("metrics_comparison_svm.png", dpi=150, bbox_inches='tight')
print("  Saved: metrics_comparison_svm.png")

# ─── 11. SUMMARY TABLE ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SUMMARY TABLE — Train vs Test")
print("=" * 60)

summary = pd.DataFrame({
    'Metric': metrics,
    'Train' : [f"{v:.4f}" for v in train_vals],
    'Test'  : [f"{v:.4f}" for v in test_vals],
    'Gap'   : [f"{abs(t-s):.4f}" for t, s in zip(train_vals, test_vals)],
})
print(summary.to_string(index=False))
print("\nPipeline 3 complete.")

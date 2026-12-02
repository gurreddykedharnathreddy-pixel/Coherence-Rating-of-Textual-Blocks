"""
Triclass Text Classification — Full BiLSTM Pipeline
Dataset: Coherence_bert_cls_embeddings_in_.csv
Labels: 1, 2, 3 (coherence classes)
Embeddings: 768-dim BERT CLS vectors (pre-computed)

Pipeline:
  Data Loading → Preprocessing → Train/Test Split
  → BiLSTM Model (L1/L2 + Dropout 0.7)
  → Data Augmentation → Training → Evaluation → Comparison Table
"""

# ─── 1. IMPORTS ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import ast
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Bidirectional, LSTM, Dense, Dropout,
    Input, Reshape
)
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("TF version:", tf.__version__)
print("GPU available:", len(tf.config.list_physical_devices('GPU')) > 0)

# ─── 2. LOAD DATA ──────────────────────────────────────────────────────────────
print("\n[1] Loading data...")
df = pd.read_csv("Coherence_bert_cls_embeddings_in_.csv")
print(f"    Shape: {df.shape}")
print(f"    Label distribution:\n{df['label'].value_counts()}")

# Parse the embedding column (stored as string)
print("\n[2] Parsing BERT embeddings (768-dim)...")
embeddings = np.array([ast.literal_eval(e) for e in df['embedding']])
print(f"    Embeddings shape: {embeddings.shape}")

labels = df['label'].values  # values: 1, 2, 3

# ─── 3. ENCODE LABELS (1,2,3 → 0,1,2) ─────────────────────────────────────────
encoder = LabelEncoder()
y = encoder.fit_transform(labels)  # now 0, 1, 2
print(f"\n[3] Encoded labels: {encoder.classes_} → [0, 1, 2]")

# ─── 4. TRAIN / VAL / TEST SPLIT ──────────────────────────────────────────────
print("\n[4] Splitting data (70/15/15, stratified)...")
X_train, X_temp, y_train, y_temp = train_test_split(
    embeddings, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)
print(f"    Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# ─── 5. RESHAPE FOR BiLSTM ─────────────────────────────────────────────────────
# BiLSTM expects (batch, timesteps, features)
# We treat the 768-dim vector as 1 timestep of 768 features
X_train_3d = X_train.reshape(-1, 1, 768)
X_val_3d   = X_val.reshape(-1, 1, 768)
X_test_3d  = X_test.reshape(-1, 1, 768)

# ─── 6. DATA AUGMENTATION (Gaussian noise on embeddings) ──────────────────────
print("\n[5] Data augmentation (Gaussian noise on embeddings)...")

def augment_embeddings(X, y, noise_std=0.01, n_augments=1):
    """
    NLP augmentation for embedding-level data:
    Add small Gaussian noise to BERT embeddings.
    This simulates slight paraphrase variation.
    """
    X_aug_list = [X]
    y_aug_list = [y]
    for _ in range(n_augments):
        noise = np.random.normal(0, noise_std, X.shape)
        X_aug_list.append(X + noise)
        y_aug_list.append(y)
    X_aug = np.vstack(X_aug_list)
    y_aug = np.concatenate(y_aug_list)
    return X_aug, y_aug

X_train_aug, y_train_aug = augment_embeddings(X_train, y_train, noise_std=0.01, n_augments=1)
X_train_aug_3d = X_train_aug.reshape(-1, 1, 768)
print(f"    After augmentation — Train: {X_train_aug_3d.shape}")

# ─── 7. BUILD BiLSTM MODEL ─────────────────────────────────────────────────────
def build_bilstm(dropout_rate=0.7, l1_val=0.001, l2_val=0.001):
    """
    BiLSTM with:
      - L1/L2 regularization on LSTM and Dense layers
      - Dropout at specified rate (faculty: 0.7)
      - Softmax output for 3 classes
    """
    model = Sequential([
        # Input: (batch, 1, 768)
        Bidirectional(
            LSTM(
                128,
                kernel_regularizer=l1_l2(l1=l1_val, l2=l2_val),
                recurrent_regularizer=l1_l2(l1=l1_val, l2=l2_val),
                return_sequences=False
            ),
            input_shape=(1, 768)
        ),
        Dropout(dropout_rate),

        Dense(
            64,
            activation='relu',
            kernel_regularizer=l1_l2(l1=l1_val, l2=l2_val)
        ),
        Dropout(dropout_rate),

        Dense(3, activation='softmax')  # 3 output classes
    ])
    return model

# ─── 8. EXPERIMENT RUNNER ──────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
]

results = {}

def run_experiment(name, X_tr, y_tr, X_v, y_v, X_te, y_te,
                   dropout=0.7, l1_val=0.001, l2_val=0.001, epochs=20):
    print(f"\n{'='*50}")
    print(f"  EXPERIMENT: {name}")
    print(f"{'='*50}")

    model = build_bilstm(dropout_rate=dropout, l1_val=l1_val, l2_val=l2_val)
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    model.summary()

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_v, y_v),
        epochs=epochs,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    y_pred = model.predict(X_te).argmax(axis=1)
    report = classification_report(y_te, y_pred, output_dict=True)
    acc = report['accuracy']
    print(f"\n  Test Accuracy: {acc:.4f}")
    print(classification_report(y_te, y_pred,
                                 target_names=['Class 1', 'Class 2', 'Class 3']))

    results[name] = {
        'model': model,
        'history': history,
        'y_pred': y_pred,
        'accuracy': acc,
        'report': report
    }
    return model, history

# ─── 9. RUN ALL EXPERIMENTS ───────────────────────────────────────────────────

# Experiment 1: BiLSTM, no dropout, no regularization
run_experiment(
    "BiLSTM (baseline)",
    X_train_3d, y_train, X_val_3d, y_val, X_test_3d, y_test,
    dropout=0.0, l1_val=0.0, l2_val=0.0
)

# Experiment 2: BiLSTM + Dropout 0.7 only
run_experiment(
    "BiLSTM + Dropout(0.7)",
    X_train_3d, y_train, X_val_3d, y_val, X_test_3d, y_test,
    dropout=0.7, l1_val=0.0, l2_val=0.0
)

# Experiment 3: BiLSTM + L1/L2 only
run_experiment(
    "BiLSTM + L1/L2",
    X_train_3d, y_train, X_val_3d, y_val, X_test_3d, y_test,
    dropout=0.0, l1_val=0.001, l2_val=0.001
)

# Experiment 4: BiLSTM + Data Augmentation
run_experiment(
    "BiLSTM + Augmentation",
    X_train_aug_3d, y_train_aug, X_val_3d, y_val, X_test_3d, y_test,
    dropout=0.0, l1_val=0.0, l2_val=0.0
)

# Experiment 5: BiLSTM + ALL (Dropout + L1/L2 + Augmentation)
run_experiment(
    "BiLSTM + ALL",
    X_train_aug_3d, y_train_aug, X_val_3d, y_val, X_test_3d, y_test,
    dropout=0.7, l1_val=0.001, l2_val=0.001
)

# ─── 10. COMPARISON TABLE ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("  FINAL COMPARISON TABLE")
print("="*60)
rows = []
for name, res in results.items():
    r = res['report']
    rows.append({
        'Experiment': name,
        'Accuracy': f"{r['accuracy']:.4f}",
        'Macro Precision': f"{r['macro avg']['precision']:.4f}",
        'Macro Recall':    f"{r['macro avg']['recall']:.4f}",
        'Macro F1':        f"{r['macro avg']['f1-score']:.4f}",
    })

comparison_df = pd.DataFrame(rows)
print(comparison_df.to_string(index=False))

# ─── 11. PLOTS ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(len(results), 2, figsize=(14, 5 * len(results)))
fig.suptitle("BiLSTM Experiments — Training Curves", fontsize=14)

for i, (name, res) in enumerate(results.items()):
    h = res['history']
    ax1, ax2 = axes[i]

    ax1.plot(h.history['accuracy'], label='Train Acc')
    ax1.plot(h.history['val_accuracy'], label='Val Acc')
    ax1.set_title(f"{name} — Accuracy")
    ax1.legend()
    ax1.set_xlabel("Epoch")

    ax2.plot(h.history['loss'], label='Train Loss')
    ax2.plot(h.history['val_loss'], label='Val Loss')
    ax2.set_title(f"{name} — Loss")
    ax2.legend()
    ax2.set_xlabel("Epoch")

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150, bbox_inches='tight')
print("\nSaved: training_curves.png")

# ─── 12. CONFUSION MATRIX for best model ──────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['accuracy'])
print(f"\nBest model: {best_name}")

best_pred = results[best_name]['y_pred']
cm = confusion_matrix(y_test, best_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Class 1', 'Class 2', 'Class 3'],
            yticklabels=['Class 1', 'Class 2', 'Class 3'])
plt.title(f"Confusion Matrix — {best_name}")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved: confusion_matrix.png")

print("\nDone! All experiments completed.")

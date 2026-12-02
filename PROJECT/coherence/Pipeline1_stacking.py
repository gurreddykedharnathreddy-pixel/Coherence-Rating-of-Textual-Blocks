"""
Stacking Ensemble Pipeline
Dataset: Coherence BERT CLS Embeddings
Pipeline: Sentence → CLS Embeddings → StandardScaler
         → [SVM, XGBoost, MLP] (base learners, holdout stacking)
         → Logistic Regression (meta-learner)
         → Final Prediction

Overfitting control:
  - Holdout stacking: base learners trained on 70% of train,
    meta-features generated on held-out 30%, so meta-learner
    never sees targets it was trained on.
  - Explicit train/val/test reporting for all models.
"""

import ast
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report
)
import xgboost as xgb

warnings.filterwarnings("ignore")

# ─── 1. LOAD & PARSE ──────────────────────────────────────────
print("=" * 65)
print("       STACKING ENSEMBLE PIPELINE")
print("=" * 65)

CSV_PATH = "Coherence_bert_cls_embeddings(in) (1).csv"
df = pd.read_csv(CSV_PATH)
df["embedding"] = df["embedding"].apply(ast.literal_eval)

X = np.array(df["embedding"].tolist())
le = LabelEncoder()
y = le.fit_transform(df["label"].values)
n_classes = len(le.classes_)

print(f"\nSamples       : {X.shape[0]}")
print(f"Embedding dim : {X.shape[1]}")
print(f"Classes       : {le.classes_.tolist()}  → encoded 0,1,2")
print(f"Distribution  : { {str(c): int(s) for c, s in zip(le.classes_, np.bincount(y))} }")

# ─── 2. TRAIN / TEST SPLIT ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain : {X_train.shape[0]} samples  |  Test : {X_test.shape[0]} samples")

# ─── 3. FEATURE SCALING ──────────────────────────────────────
# IMPORTANT: scaler is fit ONLY on training data (no leakage)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─── 4. HOLDOUT STACKING SPLIT ───────────────────────────────
# Base learners train on 70% of train; 30% used to build meta-features.
# This prevents the meta-learner from seeing targets it trained on.
X_base, X_meta, y_base, y_meta = train_test_split(
    X_train_sc, y_train, test_size=0.30, random_state=42, stratify=y_train
)
print(f"Base layer    : {X_base.shape[0]} samples for base learners")
print(f"Meta layer    : {X_meta.shape[0]} samples for meta-learner")

# ─── 5. BASE LEARNERS ────────────────────────────────────────
print("\n" + "=" * 65)
print("  TRAINING PHASE — BASE LEARNERS")
print("=" * 65)

def evaluate(name, clf, X_tr, y_tr, X_va, y_va, X_te, y_te):
    tr_p = clf.predict(X_tr)
    va_p = clf.predict(X_va)
    te_p = clf.predict(X_te)
    print(f"\n  {name}")
    print(f"    Train  acc={accuracy_score(y_tr,tr_p):.4f}  F1={f1_score(y_tr,tr_p,average='macro'):.4f}")
    print(f"    Val    acc={accuracy_score(y_va,va_p):.4f}  F1={f1_score(y_va,va_p,average='macro'):.4f}")
    print(f"    Test   acc={accuracy_score(y_te,te_p):.4f}  F1={f1_score(y_te,te_p,average='macro'):.4f}")
    gap = accuracy_score(y_tr,tr_p) - accuracy_score(y_te,te_p)
    print(f"    Gap    {gap:+.4f} {'⚠ overfit' if gap > 0.1 else '✓ good'}")

# SVM (linear kernel via SGD, calibrated for probabilities)
svm = CalibratedClassifierCV(
    SGDClassifier(loss="hinge", alpha=0.0001, max_iter=100,
                  random_state=42, n_jobs=-1)
)
svm.fit(X_base, y_base)
evaluate("SVM (linear, calibrated)", svm, X_base, y_base, X_meta, y_meta, X_test_sc, y_test)
svm_meta = svm.predict_proba(X_meta)
svm_test = svm.predict_proba(X_test_sc)

# XGBoost
xgb_clf = xgb.XGBClassifier(
    n_estimators=50, max_depth=3, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric="mlogloss",
    random_state=42, verbosity=0, n_jobs=-1
)
xgb_clf.fit(X_base, y_base)
evaluate("XGBoost", xgb_clf, X_base, y_base, X_meta, y_meta, X_test_sc, y_test)
xgb_meta = xgb_clf.predict_proba(X_meta)
xgb_test = xgb_clf.predict_proba(X_test_sc)

# MLP
mlp = MLPClassifier(
    hidden_layer_sizes=(128,), activation="relu", solver="adam",
    alpha=1e-3, max_iter=50, early_stopping=True,
    validation_fraction=0.1, random_state=42
)
mlp.fit(X_base, y_base)
evaluate("MLP", mlp, X_base, y_base, X_meta, y_meta, X_test_sc, y_test)
mlp_meta = mlp.predict_proba(X_meta)
mlp_test = mlp.predict_proba(X_test_sc)

# ─── 6. META-LEARNER ─────────────────────────────────────────
print("\n" + "=" * 65)
print("  TRAINING PHASE — META-LEARNER (Logistic Regression)")
print("=" * 65)

meta_train = np.hstack([svm_meta, xgb_meta, mlp_meta])  # shape: (n_meta, 9)
meta_test  = np.hstack([svm_test,  xgb_test,  mlp_test])

meta_lr = LogisticRegression(C=1.0, max_iter=300, random_state=42)
meta_lr.fit(meta_train, y_meta)

stack_tr = meta_lr.predict(meta_train)
stack_te = meta_lr.predict(meta_test)

meta_tr_acc = accuracy_score(y_meta, stack_tr)
meta_te_acc = accuracy_score(y_test,  stack_te)
meta_tr_f1  = f1_score(y_meta, stack_tr, average="macro")
meta_te_f1  = f1_score(y_test,  stack_te, average="macro")
gap = meta_tr_acc - meta_te_acc

print(f"\n  Train  acc={meta_tr_acc:.4f}  F1={meta_tr_f1:.4f}")
print(f"  Test   acc={meta_te_acc:.4f}  F1={meta_te_f1:.4f}")
print(f"  Gap    {gap:+.4f} {'⚠ overfit' if gap > 0.1 else '✓ good'}")

# ─── 7. FINAL REPORT ─────────────────────────────────────────
print("\n" + "=" * 65)
print("  TESTING PHASE — FINAL CLASSIFICATION REPORT (Stacking)")
print("=" * 65)
class_names = [str(c) for c in le.classes_]
print(classification_report(y_test, stack_te, target_names=class_names))

print("=" * 65)
print("  OVERFITTING SUMMARY")
print("=" * 65)
print(f"  {'Model':<18}  {'Train-Test Gap':>18}  Status")
print("-" * 55)
models_summary = [
    ("SVM",     X_base, y_base, svm,     X_test_sc, y_test),
    ("XGBoost", X_base, y_base, xgb_clf, X_test_sc, y_test),
    ("MLP",     X_base, y_base, mlp,     X_test_sc, y_test),
]
for name, Xtr, ytr, clf, Xte, yte in models_summary:
    tr_acc = accuracy_score(ytr, clf.predict(Xtr))
    te_acc = accuracy_score(yte, clf.predict(Xte))
    g = tr_acc - te_acc
    status = "✓ Good" if g <= 0.05 else ("⚠ Mild overfit" if g <= 0.10 else "✗ Overfit")
    print(f"  {name:<18}  {g:>18.4f}  {status}")
print(f"  {'Stacking (meta-LR)':<18}  {gap:>18.4f}  {'✓ Good' if abs(gap) <= 0.05 else '⚠ Check'}")
print("\n  Pipeline complete.")
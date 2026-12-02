import pandas as pd
import numpy as np
import ast
import warnings

# --- Evaluation & Splitting ---
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# --- The 10 Models ---
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb

warnings.filterwarnings('ignore')

# ==============================================================================
# PHASE 1: LOAD AND PREP DATA
# ==============================================================================
print("Loading data...")
df = pd.read_csv("Coherence_bert_cls_embeddings(in) (1).csv")
df['embedding'] = df['embedding'].apply(ast.literal_eval).apply(np.array)

X = np.array(df['embedding'].tolist())
y = df['label'].values

# ==============================================================================
# PHASE 2: MULTI-MODEL BENCHMARKING (Train vs Test)
# ==============================================================================
print("\n" + "="*70)
print("ALGORITHM BENCHMARKING (Overfitting Analysis)")
print("="*70)

# Create a standard 80/20 split for the benchmark
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te, is_xgb=False):
    # XGBoost requires labels to start at 0 (e.g., 0, 1, 2 instead of 1, 2, 3)
    if is_xgb:
        y_tr = y_tr - 1
        y_te = y_te - 1
        
    model.fit(X_tr, y_tr)
    
    # Training Metrics
    train_preds = model.predict(X_tr)
    train_acc = accuracy_score(y_tr, train_preds)
    train_f1 = f1_score(y_tr, train_preds, average="macro")
    
    # Testing Metrics
    test_preds = model.predict(X_te)
    test_acc = accuracy_score(y_te, test_preds)
    test_f1 = f1_score(y_te, test_preds, average="macro")
    
    print(f"Model: {name:<18} | TRAIN Acc: {train_acc:.4f} | TEST Acc: {test_acc:.4f}")
    
    return {
        "Model": name, 
        "Train_Accuracy": round(train_acc, 4), 
        "Test_Accuracy": round(test_acc, 4), 
        "Test_F1_Macro": round(test_f1, 4)
    }

benchmark_results = []

# 1. Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
benchmark_results.append(evaluate_model("Logistic Reg.", lr, X_train, y_train, X_test, y_test))

# 2. Support Vector Machine (SVM)
svm = SVC(kernel='rbf', random_state=42)
benchmark_results.append(evaluate_model("SVM", svm, X_train, y_train, X_test, y_test))

# 3. K-Nearest Neighbors (KNN)
knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
benchmark_results.append(evaluate_model("KNN (k=5)", knn, X_train, y_train, X_test, y_test))

# 4. Naive Bayes (Gaussian)
nb = GaussianNB()
benchmark_results.append(evaluate_model("Naive Bayes", nb, X_train, y_train, X_test, y_test))

# 5. Decision Trees
dt = DecisionTreeClassifier(max_depth=10, random_state=42)
benchmark_results.append(evaluate_model("Decision Tree", dt, X_train, y_train, X_test, y_test))

# 6. Random Forest
rf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
benchmark_results.append(evaluate_model("Random Forest", rf, X_train, y_train, X_test, y_test))

# 7. XGBoost (Extreme Gradient Boosting)
xgbm = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, eval_metric="mlogloss", random_state=42, verbosity=0)
benchmark_results.append(evaluate_model("XGBoost", xgbm, X_train, y_train, X_test, y_test, is_xgb=True))

# 8. AdaBoost (Adaptive Boosting)
adab = AdaBoostClassifier(n_estimators=100, algorithm='SAMME', random_state=42)
benchmark_results.append(evaluate_model("AdaBoost", adab, X_train, y_train, X_test, y_test))

# 9. Stochastic Gradient Descent (SGD) Classifier
sgd = SGDClassifier(max_iter=1000, tol=1e-3, random_state=42)
benchmark_results.append(evaluate_model("SGD Classifier", sgd, X_train, y_train, X_test, y_test))

# 10. Artificial Neural Networks (ANN / MLP Classifier)
ann = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
benchmark_results.append(evaluate_model("ANN (MLP)", ann, X_train, y_train, X_test, y_test))

# ==============================================================================
# PHASE 3: SUMMARY TABLE
# ==============================================================================
print("\n" + "="*70)
print("FINAL SUMMARY RANKING (By Test Accuracy)")
print("="*70)

# Convert results to a DataFrame and sort by Test Accuracy
summary_df = pd.DataFrame(benchmark_results).sort_values(by="Test_Accuracy", ascending=False)
summary_df.index = np.arange(1, len(summary_df) + 1) # Reset index to 1, 2, 3...

print(summary_df.to_string())
print("="*70)
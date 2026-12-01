import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. Load data (already cleaned, encoded and scaled)
# ------------------------------------------------------------------
TRAIN_PATH = "workforce_train_scaled.csv"
TEST_PATH = "workforce_test_preprocessed_scaled__2_.csv"
TARGET = "future_outlook"

train = pd.read_csv("workforce_train_label_encoded.csv")
test = pd.read_csv("workforce_test_preprocessed_scaled (2).csv")

X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
class_names = le.classes_
print("Classes:", dict(enumerate(class_names)))
print("Train:", X_train.shape, "| Test:", X_test.shape)

# ------------------------------------------------------------------
# 2. Four Logistic Regression configurations
#    Varied: C, penalty (L1/L2), random_state. Solver fixed = liblinear
#    (the only simple solver that supports both L1 and L2).
# ------------------------------------------------------------------
configs = {
    "LR1: L2, C=0.01, rs=42":  dict(penalty="l2", C=0.01, random_state=42),
    "LR2: L2, C=1,    rs=0":   dict(penalty="l2", C=1.0,  random_state=0),
    "LR3: L1, C=0.1,  rs=7":   dict(penalty="l1", C=0.1,  random_state=7),
    "LR4: L1, C=10,   rs=123": dict(penalty="l1", C=10.0, random_state=123),
}

def get_coef(ovr):
    # stack per-class coefficients -> shape (n_classes, n_features)
    return np.vstack([est.coef_ for est in ovr.estimators_])


results, models, preds = [], {}, {}
for name, params in configs.items():
    # liblinear is binary-only in recent scikit-learn, so we wrap it in
    # One-vs-Rest (this is exactly what liblinear did internally before).
    model = OneVsRestClassifier(LogisticRegression(solver="liblinear", max_iter=1000, **params))
    model.fit(X_train, y_train_enc)

    tr_pred = model.predict(X_train)
    te_pred = model.predict(X_test)
    models[name], preds[name] = model, te_pred

    results.append({
        "Model": name,
        "Penalty": params["penalty"],
        "C": params["C"],
        "random_state": params["random_state"],
        "Non-zero coefs": int((get_coef(model) != 0).sum()),
        "Train Acc": accuracy_score(y_train_enc, tr_pred),
        "Test Acc": accuracy_score(y_test_enc, te_pred),
        "Test Precision (macro)": precision_score(y_test_enc, te_pred, average="macro", zero_division=0),
        "Test Recall (macro)": recall_score(y_test_enc, te_pred, average="macro", zero_division=0),
        "Test F1 (macro)": f1_score(y_test_enc, te_pred, average="macro"),
        "Test F1 (weighted)": f1_score(y_test_enc, te_pred, average="weighted"),
    })

results_df = pd.DataFrame(results).set_index("Model")
pd.set_option("display.width", 250, "display.max_columns", None)
print("\n=== Model comparison ===")
print(results_df.round(4))

best = results_df["Test F1 (macro)"].idxmax()
print(f"\nBest model (macro F1): {best}")
print(classification_report(y_test_enc, preds[best], target_names=class_names))

# ------------------------------------------------------------------
# 3. Visualizations
# ------------------------------------------------------------------
# 3a. Confusion matrix for every model
fig, axes = plt.subplots(2, 2, figsize=(13, 11))
for ax, (name, p) in zip(axes.ravel(), preds.items()):
    ConfusionMatrixDisplay.from_predictions(
        y_test_enc, p, display_labels=class_names, ax=ax,
        cmap="Blues", xticks_rotation=30, colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig("lr_confusion_matrices.png", dpi=150)

# 3b. Effect of C for L1 vs L2 (hyperparameter analysis)
C_values = [0.001, 0.01, 0.1, 1, 10, 100]
sweep = []
for pen in ["l1", "l2"]:
    for C in C_values:
        m = OneVsRestClassifier(LogisticRegression(solver="liblinear", penalty=pen, C=C,
                                max_iter=1000, random_state=42)).fit(X_train, y_train_enc)
        p = m.predict(X_test)
        sweep.append({"penalty": pen, "C": C,
                      "Train Acc": accuracy_score(y_train_enc, m.predict(X_train)),
                      "Test Acc": accuracy_score(y_test_enc, p),
                      "Test F1 (macro)": f1_score(y_test_enc, p, average="macro"),
                      "Non-zero coefs": int((get_coef(m) != 0).sum())})
sweep_df = pd.DataFrame(sweep)
print("\n=== Sweep of C for L1 / L2 ===")
print(sweep_df.round(4))

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for pen, g in sweep_df.groupby("penalty"):
    axes[0].plot(g["C"], g["Test Acc"], marker="o", label=f"{pen.upper()} test")
    axes[0].plot(g["C"], g["Train Acc"], marker="x", ls="--", label=f"{pen.upper()} train")
    axes[1].plot(g["C"], g["Test F1 (macro)"], marker="o", label=pen.upper())
    axes[2].plot(g["C"], g["Non-zero coefs"], marker="o", label=pen.upper())
for ax, t in zip(axes, ["Accuracy vs C", "Macro F1 vs C", "Non-zero coefficients vs C"]):
    ax.set_xscale("log"); ax.set_xlabel("C (larger = weaker regularization)")
    ax.set_title(t); ax.grid(alpha=.3); ax.legend()
plt.tight_layout()
plt.savefig("lr_C_sweep.png", dpi=150)

# 3c. Top features of the best model (mean |coef| across classes)
coef = np.abs(get_coef(models[best])).mean(axis=0)
top = pd.Series(coef, index=X_train.columns).sort_values().tail(15)
plt.figure(figsize=(8, 6))
top.plot(kind="barh", color="steelblue")
plt.title(f"Top 15 features - {best}")
plt.xlabel("Mean |coefficient|")
plt.tight_layout()
plt.savefig("lr_top_features.png", dpi=150)

results_df.to_csv("lr_results.csv")
sweep_df.to_csv("lr_C_sweep.csv", index=False)
plt.show()

import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. Load data and split TRAIN into train / validation
#    The test file is loaded here but NOT used until the very last step.
# ------------------------------------------------------------------
TRAIN_PATH = "data/preprocessed/workforce_train_label_encoded.csv"
TEST_PATH = "data/preprocessed/workforce_test_preprocessed.csv"
TARGET = "future_outlook"

train_full = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

le = LabelEncoder()
y_full = le.fit_transform(train_full[TARGET])
X_full = train_full.drop(columns=[TARGET])
class_names = le.classes_

X_test = test.drop(columns=[TARGET])
y_test = le.transform(test[TARGET])

# 80% train / 20% validation, stratified so the rare "Stable" class is kept in both
X_train, X_val, y_train, y_val = train_test_split(
    X_full, y_full, test_size=0.2, stratify=y_full, random_state=42)

print(f"Train: {X_train.shape} | Validation: {X_val.shape} | Test (held out): {X_test.shape}")

# ------------------------------------------------------------------
# 2. Classifiers and the hyperparameter values to rotate through
# ------------------------------------------------------------------
search_space = {
    "Logistic Regression": (
        OneVsRestClassifier(LogisticRegression(solver="liblinear", max_iter=1000)),
        {"estimator__C": [0.01, 0.1, 1, 10, 100],
         "estimator__penalty": ["l1", "l2"],
         "estimator__random_state": [0, 42]},
    ),
    "KNN": (
        KNeighborsClassifier(),
        {"n_neighbors": [3, 5, 7, 11, 15, 21],
         "weights": ["uniform", "distance"],
         "metric": ["euclidean", "manhattan"]},
    ),
    "SVM": (
        SVC(random_state=42),
        {"C": [0.1, 1, 10, 100],
         "kernel": ["linear", "rbf"],
         "gamma": ["scale", 0.001, 0.01]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {"max_depth": [3, 5, 8, 12, None],
         "min_samples_split": [2, 10, 30],
         "criterion": ["gini", "entropy"]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {"n_estimators": [100, 200, 300],
         "max_depth": [8, 15, None],
         "min_samples_split": [2, 10]},
    ),
}

# ------------------------------------------------------------------
# 3. Hyperparameter search: fit on TRAIN, score on VALIDATION only
# ------------------------------------------------------------------
best_info, all_tables = {}, {}
clean = lambda p: {k.replace("estimator__", ""): v for k, v in p.items()}

for name, (est, grid) in search_space.items():
    combos = list(ParameterGrid(grid))
    print(f"\n{'=' * 70}\n{name}: trying {len(combos)} combinations")
    t0 = time.time()
    rows, best_f1, best_model, best_params = [], -1, None, None
    for params in combos:
        model = clone(est).set_params(**params).fit(X_train, y_train)
        p_val = model.predict(X_val)
        f1 = f1_score(y_val, p_val, average="macro")
        rows.append({**clean(params),
                     "train_acc": accuracy_score(y_train, model.predict(X_train)),
                     "val_acc": accuracy_score(y_val, p_val),
                     "val_macro_f1": f1})
        if f1 > best_f1:
            best_f1, best_model, best_params = f1, model, params

    table = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    all_tables[name] = table
    best_info[name] = {"model": best_model, "params": clean(best_params),
                       "val_f1": best_f1,
                       "val_acc": table.iloc[0]["val_acc"],
                       "time": time.time() - t0}
    print("Top 5 combinations (validation macro F1):")
    print(table.head(5).round(4).to_string(index=False))
    print(f"-> Best for {name}: {clean(best_params)}  (val macro F1 = {best_f1:.4f})")

# Overall winner is chosen from VALIDATION scores only
winner = max(best_info, key=lambda n: best_info[n]["val_f1"])

# ------------------------------------------------------------------
# 4. FINAL EVALUATION on the test set (first and only time it is used)
# ------------------------------------------------------------------
summary, test_preds = [], {}
for name, info in best_info.items():
    p = info["model"].predict(X_test)
    test_preds[name] = p
    summary.append({
        "Classifier": name,
        "Best hyperparameters": info["params"],
        "Val macro F1": info["val_f1"],
        "Val Acc": info["val_acc"],
        "Test Acc": accuracy_score(y_test, p),
        "Test Precision (macro)": precision_score(y_test, p, average="macro", zero_division=0),
        "Test Recall (macro)": recall_score(y_test, p, average="macro", zero_division=0),
        "Test F1 (macro)": f1_score(y_test, p, average="macro"),
        "Test F1 (weighted)": f1_score(y_test, p, average="weighted"),
    })
summary_df = pd.DataFrame(summary).set_index("Classifier")

pd.set_option("display.width", 250, "display.max_columns", None, "display.max_colwidth", 80)
print(f"\n{'=' * 70}\nFINAL SUMMARY - best hyperparameters per classifier (chosen on validation)")
for n, r in summary_df.iterrows():
    print(f"  {n:<20} {r['Best hyperparameters']}")
print("\nResults (validation used for selection, test used only for final evaluation):")
print(summary_df.drop(columns="Best hyperparameters").round(4))

print(f"\nOVERALL BEST CLASSIFIER (selected by validation macro F1): {winner}")
print(f"   hyperparameters : {best_info[winner]['params']}")
print(f"   validation F1   : {best_info[winner]['val_f1']:.4f}")
print(f"   test accuracy   : {summary_df.loc[winner, 'Test Acc']:.4f}")
print(f"   test macro F1   : {summary_df.loc[winner, 'Test F1 (macro)']:.4f}\n")
print(classification_report(y_test, test_preds[winner], target_names=class_names))

# ------------------------------------------------------------------
# 5. Plots (shown only, nothing is saved)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(summary_df)); w = 0.27
ax.bar(x - w, summary_df["Val macro F1"], w, label="Validation macro F1")
ax.bar(x, summary_df["Test F1 (macro)"], w, label="Test macro F1")
ax.bar(x + w, summary_df["Test Acc"], w, label="Test accuracy")
ax.set_xticks(x); ax.set_xticklabels(summary_df.index, rotation=15)
ax.set_ylim(0.5, 1.02); ax.set_title("Best configuration of each classifier")
ax.legend(); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(len(all_tables), 3, figsize=(16, 3.2 * len(all_tables)))
for i, (name, tab) in enumerate(all_tables.items()):
    hp = [c for c in tab.columns if c not in ("train_acc", "val_acc", "val_macro_f1")][:3]
    for j in range(3):
        ax = axes[i, j]
        if j < len(hp):
            g = tab.groupby(tab[hp[j]].astype(str))["val_macro_f1"].max()
            g.plot(kind="bar", ax=ax, color="steelblue")
            ax.set_title(f"{name}: {hp[j]}", fontsize=10)
            ax.set_ylim(max(0, g.min() - 0.05), min(1, g.max() + 0.03))
            ax.tick_params(axis="x", rotation=0, labelsize=8); ax.set_xlabel("")
        else:
            ax.axis("off")
plt.suptitle("Best validation macro F1 reached with each hyperparameter value", y=1.0)
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
for ax, (name, p) in zip(axes.ravel(), test_preds.items()):
    ConfusionMatrixDisplay.from_predictions(
        y_test, p, display_labels=class_names, ax=ax, cmap="Blues",
        xticks_rotation=30, colorbar=False)
    ax.set_title(name + " (test)")
for ax in axes.ravel()[len(test_preds):]:
    ax.axis("off")
plt.tight_layout(); plt.show()

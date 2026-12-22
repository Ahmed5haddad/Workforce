"""
Training and evaluation of the classification models.

Run:  python classification_models.py
Saves: models/*.joblib, metrics.json and figures/*.png

Everything is chosen on the validation split. The test set is used once, at the end.
"""
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import ParameterGrid
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

from preprocessing import (NUMERIC, ORDINALS, ROOT, SEED, TARGET, VAL_SIZE,
                           Preprocessor, load_split, save_figure)

warnings.filterwarnings("ignore", category=FutureWarning)

MODELS = ROOT / "models"
METRICS = ROOT / "metrics.json"


def search_space():
    return {
        "Logistic Regression": (
            OneVsRestClassifier(LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED)),
            {"estimator__C": [0.01, 0.1, 1, 10, 100],
             "estimator__l1_ratio": [0.0, 1.0]}),          # 0 = L2 penalty, 1 = L1 penalty
        "KNN": (
            KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7, 11, 15, 21],
             "weights": ["uniform", "distance"],
             "metric": ["euclidean", "manhattan"]}),
        "SVM": (
            SVC(random_state=SEED),
            {"C": [0.1, 1, 10, 100], "kernel": ["linear", "rbf"],
             "gamma": ["scale", 0.001, 0.01]}),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [3, 5, 8, 12, None], "min_samples_split": [2, 10, 30],
             "criterion": ["gini", "entropy"]}),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [100, 200, 300], "max_depth": [8, 15, None],
             "min_samples_split": [2, 10]}),
    }


def feature_selection_experiment(X_train, y_train, X_val, y_val):
    """Compare three feature sets on validation, using every model with default settings."""
    unique = list(X_train.columns[~X_train.T.duplicated()])
    mi = pd.Series(mutual_info_classif(X_train, y_train, random_state=SEED),
                   index=X_train.columns).sort_values(ascending=False)
    sets = {"all features": list(X_train.columns),
            "without duplicate columns": unique,
            "top 20 by mutual information": list(mi.head(20).index)}
    rows = {}
    for set_name, columns in sets.items():
        rows[set_name] = {"n_features": len(columns)}
        for model_name, (model, _) in search_space().items():
            fitted = clone(model).fit(X_train[columns], y_train)
            rows[set_name][model_name] = f1_score(y_val, fitted.predict(X_val[columns]), average="macro")
    table = pd.DataFrame(rows).T
    table["mean_macro_f1"] = table.drop(columns="n_features").mean(axis=1)
    best = table["mean_macro_f1"].idxmax()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    mi.head(20)[::-1].plot(kind="barh", ax=axes[0])
    axes[0].set_title("Top 20 features by mutual information")
    table.drop(columns=["n_features"]).T.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Validation macro F1 of each feature set")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(loc="lower right")
    save_figure(fig, "09_feature_selection.png")
    return sets[best], best, table


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }


def result_figures(results, best_name, y_test, test_predictions, models, columns):
    class_names = results["class_names"]

    summary = results["summary"][["Val macro F1", "Test F1 (macro)", "Test Acc"]]
    fig, ax = plt.subplots(figsize=(10, 5))
    summary.plot(kind="bar", ax=ax)
    ax.set_ylim(0.5, 1.02)
    ax.tick_params(axis="x", rotation=15)
    ax.set_title("Best configuration of each classifier")
    ax.legend(loc="lower right")
    save_figure(fig, "10_model_comparison.png")

    tables = results["all_tables"]
    fig, axes = plt.subplots(len(tables), 3, figsize=(16, 3.2 * len(tables)))
    for row, (name, table) in zip(axes, tables.items()):
        params = [c for c in table.columns if c not in ("train_acc", "val_acc", "val_macro_f1")]
        for j, ax in enumerate(row):
            if j >= len(params):
                ax.axis("off")
                continue
            grouped = table.groupby(table[params[j]].astype(str))["val_macro_f1"].agg(["mean", "max"])
            grouped = grouped.loc[sorted(grouped.index, key=lambda v: (not v.replace(".", "").isdigit(),
                                  float(v) if v.replace(".", "").isdigit() else 0))]
            grouped.plot(kind="bar", ax=ax, legend=(j == 0))
            ax.set_title(f"{name}: {params[j]}", fontsize=10)
            ax.set_ylim(max(0, grouped.values.min() - 0.05), 1.01)
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=0)
    fig.suptitle("Validation macro F1 (mean and max) for each hyperparameter value", y=1.0)
    save_figure(fig, "11_hyperparameter_effect.png")

    fig, axes = plt.subplots(2, 3, figsize=(17, 11))
    for ax, (name, pred) in zip(axes.ravel(), test_predictions.items()):
        ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=class_names, ax=ax,
                                                cmap="Blues", xticks_rotation=30, colorbar=False)
        ax.set_title(f"{name} (test)")
    axes.ravel()[-1].axis("off")
    save_figure(fig, "12_confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    results["importances"].head(15)[::-1].plot(kind="barh", ax=ax)
    ax.set_title("Top 15 features (Random Forest importance)")
    save_figure(fig, "13_feature_importance.png")

    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(models["Decision Tree"], feature_names=columns, class_names=class_names,
              filled=True, max_depth=3, fontsize=8, ax=ax)
    ax.set_title("Decision Tree (numeric features are z-scores)")
    save_figure(fig, "14_decision_tree.png")


def run(progress=None):
    """Full experiment. `progress(name, done, total, message)` is used by the GUI."""
    train, val, test = load_split()
    prep = Preprocessor().fit(train)                      # fitted on the training split only
    encoder = LabelEncoder().fit(train[TARGET])
    X_train, X_val, X_test = prep.transform(train), prep.transform(val), prep.transform(test)
    y_train, y_val, y_test = (encoder.transform(f[TARGET]) for f in (train, val, test))
    class_names = list(encoder.classes_)

    print("Feature selection experiment...")
    columns, feature_set, selection = feature_selection_experiment(X_train, y_train, X_val, y_val)
    print(selection.round(4).to_string())
    print(f"-> Using: {feature_set} ({len(columns)} features)")
    prep.feature_columns = columns
    X_train, X_val, X_test = X_train[columns], X_val[columns], X_test[columns]

    spaces = search_space()
    total = sum(len(ParameterGrid(grid)) for _, grid in spaces.values())
    done = 0
    models, best_info, all_tables = {}, {}, {}
    for name, (estimator, grid) in spaces.items():
        start, rows, best_f1 = time.time(), [], -1
        for params in ParameterGrid(grid):
            model = clone(estimator).set_params(**params).fit(X_train, y_train)
            val_pred = model.predict(X_val)
            row = {k.replace("estimator__", ""): v for k, v in params.items()}
            row.update(train_acc=accuracy_score(y_train, model.predict(X_train)),
                       val_acc=accuracy_score(y_val, val_pred),
                       val_macro_f1=f1_score(y_val, val_pred, average="macro"))
            rows.append(row)
            if row["val_macro_f1"] > best_f1:
                best_f1, best_row, models[name] = row["val_macro_f1"], row, model
            done += 1
            if progress:
                progress(name, done, total, name)
        all_tables[name] = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False, kind="stable")
        best_info[name] = {
            "params": {k: v for k, v in best_row.items() if k not in ("train_acc", "val_acc", "val_macro_f1")},
            "val_f1": best_f1, "val_acc": best_row["val_acc"], "time": time.time() - start,
        }
        print(f"{name}: best {best_info[name]['params']}  val macro F1 = {best_f1:.4f}")

    # the best model is selected on validation, never on test
    best_name = max(best_info, key=lambda n: best_info[n]["val_f1"])

    summary, reports, matrices, predictions, metrics = {}, {}, {}, {}, {}
    for name, model in models.items():
        pred = predictions[name] = model.predict(X_test)
        val_scores, test_scores = scores(y_val, model.predict(X_val)), scores(y_test, pred)
        reports[name] = classification_report(y_test, pred, target_names=class_names,
                                              output_dict=True, zero_division=0)
        matrices[name] = confusion_matrix(y_test, pred)
        summary[name] = {
            "Val macro F1": val_scores["f1_macro"], "Val Acc": val_scores["accuracy"],
            "Test Acc": test_scores["accuracy"], "Test Precision (macro)": test_scores["precision_macro"],
            "Test Recall (macro)": test_scores["recall_macro"], "Test F1 (macro)": test_scores["f1_macro"],
            "Test F1 (weighted)": test_scores["f1_weighted"],
        }
        metrics[name] = {
            "best_hyperparameters": best_info[name]["params"],
            "train": scores(y_train, model.predict(X_train)),
            "validation": val_scores,
            "test": test_scores,
            "test_per_class": {c: reports[name][c] for c in class_names},
            "test_confusion_matrix": matrices[name].tolist(),
        }

    importances = pd.Series(models["Random Forest"].feature_importances_,
                            index=columns).sort_values(ascending=False)
    results = {
        "sklearn_version": sklearn.__version__, "class_names": class_names, "feature_columns": columns,
        "best_name": best_name, "best_info": best_info, "all_tables": all_tables,
        "summary": pd.DataFrame(summary).T, "reports": reports, "confusion": matrices,
        "importances": importances, "n_train": len(train), "n_val": len(val), "n_test": len(test),
    }

    MODELS.mkdir(exist_ok=True)
    joblib.dump(prep, MODELS / "preprocessor.joblib")
    joblib.dump(encoder, MODELS / "label_encoder.joblib")
    for name, model in models.items():
        joblib.dump(model, MODELS / f"{name.lower().replace(' ', '_')}.joblib", compress=3)
    joblib.dump(results, MODELS / "results.joblib", compress=3)

    METRICS.write_text(json.dumps({
        "seed": SEED,
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "validation_fraction_of_training_file": VAL_SIZE,
        "feature_set": feature_set,
        "n_features": len(columns),
        "feature_selection_validation": selection.to_dict(orient="index"),
        "best_model_by_validation": best_name,
        "models": metrics,
    }, indent=2))

    result_figures(results, best_name, y_test, predictions, models, columns)
    print("\n" + results["summary"].round(4).to_string())
    print(f"\nBest model (chosen on validation): {best_name}")
    return results


if __name__ == "__main__":
    run()

"""
Preprocessing of the Workforce Outlook dataset.

Run:  python preprocessing.py
Saves the processed CSV files (data/preprocessed), the data analysis figures
(figures/) and a data quality summary (data/data_quality.json).

The Preprocessor learns everything (medians, means, categories, skills) from the
training split only, then applies the same steps to validation, test and GUI input.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

SEED = 42
VAL_SIZE = 0.2
TARGET = "future_outlook"
ORDINALS = {
    "required_education": ["High School", "Associate", "Bachelor's", "Master's"],
    "experience_level": ["Entry", "Mid", "Senior", "Executive"],
    "ai_adoption_level": ["Moderate", "High", "Transformative"],
}
NUMERIC = ["median_salary_usd", "remote_work_ratio", "skill_transferability",
           "repetitive_task_score", "automation_risk_pct", "projected_growth_2030",
           "retraining_feasibility_score", "workplace_flexibility_index",
           "estimated_openings_2030"]
NOMINAL = ["job_title", "industry", "country", "company_size", "employment_type"]


def split_skills(value):
    return {skill.strip() for skill in str(value).split(",") if skill.strip()}


class Preprocessor:
    def fit(self, train):
        # imputation values (the given data has no missing values, but new input might)
        self.median = train[NUMERIC].median()
        self.mode = train[NOMINAL + list(ORDINALS)].mode().iloc[0]
        # z-score parameters
        self.mean = train[NUMERIC].mean()
        self.std = train[NUMERIC].std(ddof=0)
        # categories for one-hot and multi-hot encoding
        self.categories = {col: sorted(train[col].unique()) for col in NOMINAL}
        self.skills = sorted(set().union(*train["top_skills_required"].map(split_skills)))
        # used by the GUI to fill industry and skills from the job title
        self.title_skills = train.groupby("job_title")["top_skills_required"].first().to_dict()
        self.title_industry = train.groupby("job_title")["industry"].first().to_dict()
        self.feature_columns = list(self._encode(train).columns)
        return self

    def _encode(self, raw):
        raw = raw.copy()
        if "top_skills_required" not in raw.columns:
            raw["top_skills_required"] = raw["job_title"].map(self.title_skills)
        columns = {}
        for col, order in ORDINALS.items():
            codes = {value: i for i, value in enumerate(order)}
            columns[col] = raw[col].fillna(self.mode[col]).map(codes)
        for col in NUMERIC:
            values = raw[col].fillna(self.median[col]).astype(float)
            columns[col] = (values - self.mean[col]) / self.std[col]
        for col in NOMINAL:
            values = raw[col].fillna(self.mode[col])
            for category in self.categories[col]:
                columns[f"{col}_{category}"] = (values == category).astype(int)
        skill_sets = raw["top_skills_required"].fillna("").map(split_skills)
        for skill in self.skills:
            columns[f"skill_{skill}"] = skill_sets.map(lambda s: int(skill in s))
        return pd.DataFrame(columns, index=raw.index)

    def transform(self, raw):
        # job_id is never used: it is an identifier, not a property of the job
        return self._encode(raw)[self.feature_columns]


def load_raw():
    return (pd.read_csv(DATA / "raw/workforce_train_data.csv"),
            pd.read_csv(DATA / "raw/workforce_test_data.csv"))


def load_split():
    """80/20 stratified split of the training file into train and validation."""
    train_full, test = load_raw()
    train, val = train_test_split(train_full, test_size=VAL_SIZE,
                                  stratify=train_full[TARGET], random_state=SEED)
    return train, val, test


def quality_report(train):
    q1, q3 = train[NUMERIC].quantile(0.25), train[NUMERIC].quantile(0.75)
    outside = (train[NUMERIC] < q1 - 1.5 * (q3 - q1)) | (train[NUMERIC] > q3 + 1.5 * (q3 - q1))
    return {
        "rows": len(train),
        "missing_values": int(train.isna().sum().sum()),
        "duplicate_rows": int(train.duplicated().sum()),
        "duplicate_job_ids": int(train["job_id"].duplicated().sum()),
        "iqr_outliers_per_column": outside.sum().astype(int).to_dict(),
        "industries_per_job_title_max": int(train.groupby("job_title")["industry"].nunique().max()),
        "skill_lists_per_job_title_max": int(train.groupby("job_title")["top_skills_required"].nunique().max()),
    }


def save_figure(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def eda_figures(train):
    """Figures of the data analysis (training split only)."""
    order = ["High Demand", "Transforming", "Stable", "At Risk / Declining"]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts = train[TARGET].value_counts().reindex(order)
    ax.bar(order, counts, color=colors)
    for i, value in enumerate(counts):
        ax.text(i, value, f"{value / len(train):.1%}", ha="center", va="bottom")
    ax.set_title("Class distribution (imbalanced)")
    save_figure(fig, "01_class_distribution.png")

    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for ax, col in zip(axes.ravel(), NUMERIC):
        ax.boxplot([train.loc[train[TARGET] == c, col] for c in order])
        ax.set_xticks(range(1, 5), ["High D.", "Transf.", "Stable", "At Risk"])
        ax.set_title(col)
    save_figure(fig, "02_numeric_by_class.png")

    data = train[NUMERIC].copy()
    for col, levels in ORDINALS.items():
        data[col] = train[col].map({v: i for i, v in enumerate(levels)})
    corr = data.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image)
    ax.set_title("Correlation between numeric and ordinal features")
    save_figure(fig, "03_correlation.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    for c, color in zip(order, colors):
        part = train[train[TARGET] == c]
        ax.scatter(part["automation_risk_pct"], part["projected_growth_2030"],
                   s=5, alpha=0.4, color=color, label=c)
    ax.set_xlabel("automation_risk_pct")
    ax.set_ylabel("projected_growth_2030")
    ax.set_title("Automation risk and growth separate the classes")
    ax.legend(markerscale=3)
    save_figure(fig, "04_risk_vs_growth.png")

    for number, col in enumerate(["job_title", "industry", "experience_level", "ai_adoption_level"], 5):
        table = pd.crosstab(train[col], train[TARGET], normalize="index").reindex(columns=order)
        if col in ORDINALS:
            table = table.reindex(ORDINALS[col])
        fig, ax = plt.subplots(figsize=(10, max(3.5, 0.4 * len(table))))
        table.plot(kind="barh", stacked=True, color=colors, ax=ax)
        ax.set_title(f"Outlook by {col}")
        ax.set_ylabel("")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
        save_figure(fig, f"{number:02d}_outlook_by_{col}.png")


def main():
    train, val, test = load_split()
    report = quality_report(train)
    (DATA / "data_quality.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    prep = Preprocessor().fit(train)
    out = DATA / "preprocessed"
    out.mkdir(exist_ok=True)
    for name, frame in [("train", train), ("validation", val), ("test", test)]:
        processed = prep.transform(frame)
        processed[TARGET] = frame[TARGET]
        processed.to_csv(out / f"workforce_{name}_preprocessed.csv", index=False)
        print(f"{name}: {processed.shape}")
    eda_figures(train)
    print(f"Figures saved in {FIGURES}")


if __name__ == "__main__":
    main()

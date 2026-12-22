"""Helpers of the GUI: loads the models saved by classification_models.py."""
import joblib
import numpy as np
import sklearn

import classification_models as cm
from preprocessing import NUMERIC, ORDINALS, TARGET, load_raw  # used by app.py

RAW_FEATURES = ["job_title", "industry", "country", "company_size", "employment_type",
                "required_education", "experience_level", "median_salary_usd",
                "remote_work_ratio", "ai_adoption_level", "top_skills_required",
                "skill_transferability", "repetitive_task_score", "automation_risk_pct",
                "projected_growth_2030", "retraining_feasibility_score",
                "workplace_flexibility_index", "estimated_openings_2030"]


def load_artifacts():
    """Return the saved results and models, or None if they must be trained."""
    try:
        art = joblib.load(cm.MODELS / "results.joblib")
        if art["sklearn_version"] != sklearn.__version__:
            return None
        art["preprocessor"] = joblib.load(cm.MODELS / "preprocessor.joblib")
        for name, info in art["best_info"].items():
            info["model"] = joblib.load(cm.MODELS / f"{name.lower().replace(' ', '_')}.joblib")
    except FileNotFoundError:
        return None
    return art


def train_all(progress=None):
    cm.run(progress)


def class_scores(model, X):
    """Probabilities (or softmax of the decision function for SVM)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    d = model.decision_function(X)
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def has_true_proba(model):
    return hasattr(model, "predict_proba")

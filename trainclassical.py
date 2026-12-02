"""
Classical baselines for Eclipse bug triage (component prediction).

Loads the TF-IDF matrices produced by preprocess.py and trains:
  Logistic Regression, Complement Naive Bayes, Linear SVM, XGBoost (if installed).
Reports Top-1 / Top-3 / Top-5 accuracy and macro-F1 on the held-out test set,
and saves a results table plus per-class reports.

It also saves the XGBoost model, TF-IDF vectorizer and label encoder into models/
so the Streamlit app (appy.py) can load them.

Usage:
  python trainclassical.py             # train all baselines + save app models
  python trainclassical.py --app-only  # ONLY train XGBoost and save app models (fastest)
"""
import argparse
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
RANDOM_STATE = 42


def top_k_accuracy(scores, y_true, classes, k):
    """Fraction of samples whose true class is among the k highest-scoring classes."""
    topk = np.argsort(scores, axis=1)[:, -k:]
    return float(np.mean([classes[t] in classes[row] for t, row in zip(y_true, topk)]))


def get_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return model.decision_function(X)


def build_models():
    models = {
        "Logistic Regression": LogisticRegression(
            C=10, max_iter=300, solver="saga", random_state=RANDOM_STATE
        ),
        "Naive Bayes (Complement)": ComplementNB(alpha=0.3),
        "Linear SVM": LinearSVC(C=0.5, random_state=RANDOM_STATE),
    }
    try:
        from xgboost import XGBClassifier

        # Smaller settings than before so it finishes in reasonable time on CPU.
        models["XGBoost"] = XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.2,
            tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
        )
    except ImportError:
        print("NOTE: xgboost is not installed -> skipping XGBoost (pip install xgboost)")
    return models


def save_app_artifacts(xgb_model):
    """Save the files that appy.py loads from the models/ folder."""
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(xgb_model, MODELS_DIR / "xgboost_model.joblib")
    joblib.dump(joblib.load(DATA_DIR / "tfidf_vectorizer.joblib"), MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(joblib.load(DATA_DIR / "label_encoder.joblib"), MODELS_DIR / "label_encoder.joblib")
    print(f"\nSaved app models to {MODELS_DIR}")


def main(app_only=False):
    X_train = sparse.load_npz(DATA_DIR / "X_train_tfidf.npz")
    X_test = sparse.load_npz(DATA_DIR / "X_test_tfidf.npz")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv")["label"].to_numpy()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv")["label"].to_numpy()
    label_encoder = joblib.load(DATA_DIR / "label_encoder.joblib")
    names = label_encoder.classes_
    classes = np.arange(len(names))
    print(f"train {X_train.shape} | test {X_test.shape} | classes {len(names)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    all_models = build_models()
    if app_only:
        if "XGBoost" not in all_models:
            raise SystemExit("xgboost is not installed. Run: python -m pip install xgboost")
        all_models = {"XGBoost": all_models["XGBoost"]}

    rows = []
    xgb_model = None
    for name, model in all_models.items():
        print(f"\n=== {name} ===")
        t0 = time.time()
        model.fit(X_train, y_train)
        fit_s = time.time() - t0
        print(f"  fitted in {fit_s:.0f}s")

        if name == "XGBoost":
            xgb_model = model

        pred = model.predict(X_test)
        scores = get_scores(model, X_test)
        row = {
            "model": name,
            "top1": accuracy_score(y_test, pred),
            "top3": top_k_accuracy(scores, y_test, classes, 3),
            "top5": top_k_accuracy(scores, y_test, classes, 5),
            "macro_f1": f1_score(y_test, pred, average="macro"),
            "weighted_f1": f1_score(y_test, pred, average="weighted"),
            "fit_seconds": round(fit_s, 1),
        }
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

        report = classification_report(
            y_test, pred, labels=classes, target_names=names, zero_division=0
        )
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        (RESULTS_DIR / f"report_{slug}.txt").write_text(report)

    results = pd.DataFrame(rows).sort_values("top1", ascending=False)
    if not app_only:
        results.to_csv(RESULTS_DIR / "classical_results.csv", index=False)
    print("\n" + results.round(4).to_string(index=False))

    if xgb_model is not None:
        save_app_artifacts(xgb_model)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-only", action="store_true",
                    help="train only XGBoost and save the models/ files for the Streamlit app")
    args = ap.parse_args()
    main(app_only=args.app_only)
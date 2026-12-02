"""
Evaluate MPNet sentence embeddings for Eclipse bug-component triage.

  bug title -> MPNet embedding (768 numbers) -> Logistic Regression -> component

Outputs (in the results/ folder):
  per_class_<model>.csv     precision / recall / f1 / support for every component
  predictions_<model>.csv   every test bug with its true label, predicted label, top-3
  summary_<model>.txt       overall top-1 / top-3 accuracy
Run:  python eval_mpnet.py --model mpnet      (or --model minilm)
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ============================== SETTINGS ====================================
BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_FILES = [                      # first one that exists is used
    BASE_DIR / "data" / "eclipse_bug_reports.csv",
    BASE_DIR / "data" / "eclipse_bugs.csv",
]
RESULTS_DIR = BASE_DIR / "results"
MODELS = {
    "mpnet":  "sentence-transformers/all-mpnet-base-v2",   # most accurate, slower
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",    # ~5x faster
}
ALIASES = {"minil": "minilm", "minilm-l6": "minilm", "all-minilm-l6-v2": "minilm",
           "mpnet-base": "mpnet", "all-mpnet-base-v2": "mpnet"}
MODEL_KEY = "mpnet"        # set by --model; used in file names
MODEL_NAME = MODELS[MODEL_KEY]
BATCH_SIZE = 64
MIN_SAMPLES_PER_CLASS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42
USE_PRODUCT = False        # True = prepend product name (CDT/JDT/PDE/Platform) to the title
# ============================================================================


def clean_title(text: str) -> str:
    """Light cleaning for embeddings: keep natural wording, drop paths/hex/whitespace noise."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"0x[0-9a-fA-F]+", " ", text)
    text = re.sub(r"(?:[a-zA-Z]\:)?(?:[/\\][\w\.-]+)+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_dataset() -> Path:
    for p in CANDIDATE_FILES:
        if p.exists():
            return p
    raise FileNotFoundError("CSV not found. Looked for:\n  " + "\n  ".join(map(str, CANDIDATE_FILES)))


def load_data() -> pd.DataFrame:
    path = find_dataset()
    print(f"Loading {path} ...")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"short_desc", "component"} - set(df.columns)
    if need:
        raise ValueError(f"Missing columns {sorted(need)}. Found: {list(df.columns)}")
    text = df["short_desc"]
    if USE_PRODUCT and "product" in df.columns:
        text = df["product"] + " " + text
    df["text"] = text.apply(clean_title)
    df["component"] = df["component"].str.strip()
    df = df[(df["text"] != "") & (df["component"] != "")]
    if "report_id" in df.columns:
        df = df.drop_duplicates(subset="report_id")
    counts = df["component"].value_counts()
    keep = counts[counts >= MIN_SAMPLES_PER_CLASS].index
    df = df[df["component"].isin(keep)].reset_index(drop=True)
    print(f"  {len(df)} bugs, {df['component'].nunique()} components")
    return df


def embed(texts, tag):
    """Embed texts with MPNet; cached on disk so reruns are instant."""
    cache = RESULTS_DIR / f"emb_{MODEL_NAME.split('/')[-1]}_{tag}.npy"
    if cache.exists():
        arr = np.load(cache)
        if len(arr) == len(texts):
            print(f"  loaded cached embeddings: {cache.name}")
            return arr
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise SystemExit("Install it first:  pip install sentence-transformers")
    global _model
    if "_model" not in globals():
        print(f"Loading model {MODEL_NAME} (first run downloads ~400 MB) ...")
        _model = SentenceTransformer(MODEL_NAME)
    t = time.time()
    arr = _model.encode(list(texts), batch_size=BATCH_SIZE, show_progress_bar=True,
                        normalize_embeddings=True)
    print(f"  embedded {len(texts)} texts in {time.time() - t:.0f}s")
    np.save(cache, arr)
    return arr


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_data()

    le = LabelEncoder()
    y = le.fit_transform(df["component"])
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"  train: {len(tr)} | test: {len(te)}")

    print("Embedding titles ...")
    X_train = embed(df["text"].iloc[tr].tolist(), "train")
    X_test = embed(df["text"].iloc[te].tolist(), "test")
    y_train, y_test = y[tr], y[te]

    print("Training Logistic Regression on embeddings ...")
    clf = LogisticRegression(max_iter=2000, C=10, n_jobs=-1)
    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)
    pred = proba.argmax(axis=1)
    top3 = np.argsort(proba, axis=1)[:, -3:][:, ::-1]
    top1_acc = accuracy_score(y_test, pred)
    top3_acc = np.mean([y_test[i] in top3[i] for i in range(len(y_test))])

    summary = f"Top-1 accuracy: {top1_acc * 100:.2f}%\nTop-3 accuracy: {top3_acc * 100:.2f}%\n"
    print("\n" + summary)
    (RESULTS_DIR / f"summary_{MODEL_KEY}.txt").write_text(summary, encoding="utf-8")

    # ---- per-class table -----------------------------------------------------
    report = classification_report(y_test, pred, labels=range(len(le.classes_)),
                                   target_names=le.classes_, zero_division=0, output_dict=True)
    rows = [{"component": c, "precision": report[c]["precision"], "recall": report[c]["recall"],
             "f1": report[c]["f1-score"], "support": int(report[c]["support"])}
            for c in le.classes_]
    pc = pd.DataFrame(rows).sort_values("f1")
    pc.to_csv(RESULTS_DIR / f"per_class_{MODEL_KEY}.csv", index=False)

    # ---- per-bug predictions (used by error_analysis.py) ------------------------
    test_df = df.iloc[te]
    out = pd.DataFrame({
        "report_id": test_df["report_id"].values if "report_id" in test_df else te,
        "title": test_df["text"].values,
        "true": le.classes_[y_test],
        "pred": le.classes_[pred],
        "top3": [" | ".join(le.classes_[row]) for row in top3],
    })
    out.to_csv(RESULTS_DIR / f"predictions_{MODEL_KEY}.csv", index=False)
    print(f"Saved results to {RESULTS_DIR}")


def parse_model_arg():
    global MODEL_KEY, MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mpnet",
                    help="mpnet (default) or minilm; also accepts a full sentence-transformers name")
    arg = ap.parse_args().model.strip()
    key = ALIASES.get(arg.lower(), arg.lower())
    if key in MODELS:
        MODEL_KEY, MODEL_NAME = key, MODELS[key]
    else:                                   # custom Hugging Face model name
        MODEL_KEY, MODEL_NAME = re.sub(r"[^\w\-]", "_", arg.split("/")[-1]), arg


if __name__ == "__main__":
    parse_model_arg()
    main()
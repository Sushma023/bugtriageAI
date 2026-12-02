"""
Data preprocessing for Eclipse bug triage (component prediction).

Steps
  1. Combine summary + description into one text field
  2. Clean the text (lowercase, strip stack traces / paths / hex addresses, etc.)
  3. Remove rare components (fewer than MIN_SAMPLES_PER_CLASS bugs)
  4. Label-encode the component names
  5. Stratified 80/20 train/test split
  6. TF-IDF vectorisation (unigrams + bigrams), fitted on the training set only
Outputs are saved to OUT_DIR so the training script can load them.
"""
import re
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ============================== SETTINGS ====================================
# Folder that contains preprocess.py; data/ is expected next to it.
BASE_DIR = Path(__file__).resolve().parent

# Option A (default): CSV in a "data" folder next to this script
RAW_PATH = BASE_DIR / "data" / "eclipse_bug_reports.csv"
OUT_DIR = BASE_DIR / "data" / "processed"

# Option B: use your Desktop folder instead (uncomment these two lines)
# RAW_PATH = Path(r"C:\Users\User\Desktop\data\eclipse_bug_reports.csv")
# OUT_DIR = Path(r"C:\Users\User\Desktop\data\processed")

MIN_SAMPLES_PER_CLASS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42
USE_PRODUCT = False      # True = also prepend the product name (CDT/JDT/PDE/Platform)
# ============================================================================


def clean_bug_text(text: str) -> str:
    """Lowercase, strip stack traces / file paths / hex addresses, keep plain words."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"at\s+[\w\.\$]+(?:\/[\w\.\$]+)?\([\w-]+\.java:\d+\)", " ", text)  # stack traces
    text = re.sub(r"(?:[a-zA-Z]\:)?(?:[/\\][\w\.-]+)+", " ", text)                   # file paths
    text = re.sub(r"0x[0-9a-fA-F]+", " ", text)                                      # hex addresses
    text = re.sub(r"[^a-z\s]", " ", text)                                            # non-letters
    text = re.sub(r"\s+", " ", text).strip()                                         # whitespace
    return text


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Put the CSV there, or edit RAW_PATH at the top of this script."
        )
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df.rename(columns={"short_desc": "summary", "long_desc": "description"})
    missing = {"summary", "component"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)}. Found: {list(df.columns)}")
    return df


def preprocess():
    print(f"Loading dataset from {RAW_PATH} ...")
    df = load_raw(RAW_PATH)
    print(f"  raw rows: {len(df)}")

    # Step 1: combine summary + description
    if "description" not in df.columns:
        print("  (no description column in this dataset -> using summary only)")
        df["description"] = ""
    df["description"] = df["description"].fillna("")
    df["combined_text"] = df["summary"].astype(str) + " " + df["description"]
    if USE_PRODUCT and "product" in df.columns:
        df["combined_text"] = df["product"].astype(str) + " " + df["combined_text"]

    # Step 2: clean text
    print("Cleaning text ...")
    df["cleaned_text"] = df["combined_text"].apply(clean_bug_text)
    df["component"] = df["component"].astype(str).str.strip()
    df = df[(df["cleaned_text"] != "") & (df["component"] != "")]
    if "report_id" in df.columns:
        df = df.drop_duplicates(subset="report_id")

    # Step 3: remove rare classes
    counts = df["component"].value_counts()
    valid = counts[counts >= MIN_SAMPLES_PER_CLASS].index
    dropped = sorted(set(counts.index) - set(valid))
    df = df[df["component"].isin(valid)].reset_index(drop=True)
    print(f"  kept {len(df)} rows, {df['component'].nunique()} components "
          f"(dropped rare: {dropped})")

    X = df["cleaned_text"]
    y = df["component"]

    # Step 4: label encoding
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Step 5: stratified 80/20 split
    print("Splitting into train (80%) / test (20%), stratified ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
    )
    print(f"  train: {len(X_train)} | test: {len(X_test)}")

    # Step 6: TF-IDF (fit on train only, then transform test)
    print("Fitting TF-IDF vectorizer (unigrams + bigrams) ...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=25000,
        sublinear_tf=True,
        min_df=3,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"  TF-IDF matrix: train {X_train_tfidf.shape}, test {X_test_tfidf.shape}")

    # Save outputs
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(OUT_DIR / "X_train_tfidf.npz", X_train_tfidf)
    sparse.save_npz(OUT_DIR / "X_test_tfidf.npz", X_test_tfidf)
    pd.Series(y_train).to_csv(OUT_DIR / "y_train.csv", index=False, header=["label"])
    pd.Series(y_test).to_csv(OUT_DIR / "y_test.csv", index=False, header=["label"])
    # Save the split text too (same row order as the matrices) so the transformer /
    # RAG experiments use exactly the same train/test split.
    # "raw_text" keeps case, digits and identifiers (better for transformers).
    X_train_df = pd.DataFrame({
        "report_id": df.loc[X_train.index, "report_id"].values if "report_id" in df.columns else X_train.index,
        "raw_text": df.loc[X_train.index, "combined_text"].str.strip().values,
        "cleaned_text": X_train.values,
        "label": y_train,
        "component": label_encoder.inverse_transform(y_train),
    })
    X_test_df = pd.DataFrame({
        "report_id": df.loc[X_test.index, "report_id"].values if "report_id" in df.columns else X_test.index,
        "raw_text": df.loc[X_test.index, "combined_text"].str.strip().values,
        "cleaned_text": X_test.values,
        "label": y_test,
        "component": label_encoder.inverse_transform(y_test),
    })
    X_train_df.to_csv(OUT_DIR / "train_text.csv", index=False)
    X_test_df.to_csv(OUT_DIR / "test_text.csv", index=False)
    joblib.dump(vectorizer, OUT_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(label_encoder, OUT_DIR / "label_encoder.joblib")
    print(f"Saved matrices, labels, vectorizer and label encoder to {OUT_DIR}")


if __name__ == "__main__":
    preprocess()
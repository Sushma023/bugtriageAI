"""
Error analysis for the MPNet component classifier.
Reads results/per_class_<model>.csv and results/predictions_<model>.csv
(created by eval_mpnet.py) and reports:
  1. the weakest components (lowest F1)
  2. the most common confusions (true -> predicted)
  3. example misclassified bug titles
Saves results/confusions_<model>.csv. Run:  python error_analysis.py --model mpnet      (or --model minilm)
"""
import argparse
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
ALIASES = {"minil": "minilm", "minilm-l6": "minilm", "all-minilm-l6-v2": "minilm",
           "mpnet-base": "mpnet", "all-mpnet-base-v2": "mpnet"}

N_WEAKEST = 10
N_CONFUSIONS = 15
N_EXAMPLES = 3


def main(model_key):
    PER_CLASS = RESULTS_DIR / f"per_class_{model_key}.csv"
    PREDS = RESULTS_DIR / f"predictions_{model_key}.csv"
    for p in (PER_CLASS, PREDS):
        if not p.exists():
            raise SystemExit(f"Missing {p}\nRun  python eval_mpnet.py --model {model_key}  first.")

    pc = pd.read_csv(PER_CLASS)
    preds = pd.read_csv(PREDS, dtype=str, keep_default_na=False)
    preds["correct"] = preds["true"] == preds["pred"]

    # ---- overall -------------------------------------------------------------
    print(f"Test bugs: {len(preds)} | correct: {preds['correct'].mean() * 100:.2f}%")
    in_top3 = preds.apply(lambda r: r["true"] in r["top3"].split(" | "), axis=1)
    print(f"Correct within top-3: {in_top3.mean() * 100:.2f}%")

    # ---- 1. weakest components ------------------------------------------------
    print(f"\n=== {N_WEAKEST} weakest components (by F1) ===")
    print(pc.sort_values("f1").head(N_WEAKEST).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print(f"\n=== {N_WEAKEST} strongest components (by F1) ===")
    print(pc.sort_values("f1", ascending=False).head(N_WEAKEST)
            .to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # ---- 2. most common confusions ----------------------------------------------
    wrong = preds[~preds["correct"]]
    conf = (wrong.groupby(["true", "pred"]).size().reset_index(name="count")
                 .sort_values("count", ascending=False))
    conf.to_csv(RESULTS_DIR / f"confusions_{model_key}.csv", index=False)
    print(f"\n=== Top {N_CONFUSIONS} confusions (true -> predicted) ===")
    print(conf.head(N_CONFUSIONS).to_string(index=False))

    # ---- 3. example mistakes in the weakest components --------------------------
    print("\n=== Example mistakes in the weakest components ===")
    for comp in pc.sort_values("f1").head(5)["component"]:
        errs = wrong[wrong["true"] == comp].head(N_EXAMPLES)
        if errs.empty:
            continue
        print(f"\n[{comp}]")
        for _, r in errs.iterrows():
            print(f"  '{r['title'][:90]}'  ->  predicted {r['pred']}")

    print(f"\nSaved: {RESULTS_DIR / f'confusions_{model_key}.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mpnet", help="mpnet (default) or minilm")
    arg = ap.parse_args().model.strip().lower()
    main(ALIASES.get(arg, arg))
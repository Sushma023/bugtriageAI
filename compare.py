from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
SKIP = {"comparison.csv"}


def kind(name):
    n = name.lower()
    if "fine-tuned" in n:
        return "Fine-tuned"
    if "frozen" in n:
        return "Frozen + MLP"
    return "TF-IDF baseline"


def main():
    frames = []
    for f in sorted(RESULTS_DIR.glob("*.csv")):
        if f.name in SKIP:
            continue
        df = pd.read_csv(f)
        if "model" in df.columns and "top1" in df.columns:
            frames.append(df)
            print(f"loaded {f.name}: {len(df)} rows")
    if not frames:
        print("No result files found in results/")
        return

    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.drop_duplicates(subset="model", keep="last")
    all_df["type"] = all_df["model"].map(kind)
    cols = ["model", "type", "top1", "top3", "top5", "macro_f1", "weighted_f1"]
    cols = [c for c in cols if c in all_df.columns]
    all_df = all_df[cols].sort_values("top1", ascending=False).reset_index(drop=True)

    out_csv = RESULTS_DIR / "comparison.csv"
    all_df.to_csv(out_csv, index=False)
    print("\n" + all_df.round(4).to_string(index=False))

    md = all_df.round(4)
    lines = ["| " + " | ".join(md.columns) + " |",
             "|" + "|".join(["---"] * len(md.columns)) + "|"]
    for _, r in md.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    (RESULTS_DIR / "comparison.md").write_text("\n".join(lines), encoding="utf-8")

    colors = {"TF-IDF baseline": "#9aa0a6", "Frozen + MLP": "#4285f4", "Fine-tuned": "#0f9d58"}

    d = all_df.set_index("model")
    ax = d[["top1", "top3", "top5"]].plot(kind="bar", figsize=(11, 5), width=0.8)
    ax.set_ylabel("Accuracy")
    ax.set_title("Top-k accuracy by model")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "topk_accuracy.png", dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    srt = all_df.sort_values("macro_f1")
    ax.barh(srt["model"], srt["macro_f1"], color=[colors[t] for t in srt["type"]])
    ax.set_xlabel("Macro-F1")
    ax.set_title("Macro-F1 by model")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, colors.keys(), loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "macro_f1.png", dpi=200)
    plt.close()

    print(f"\nSaved: {out_csv.name}, comparison.md, topk_accuracy.png, macro_f1.png in results/")


if __name__ == "__main__":
    main()
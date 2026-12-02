"""
Step 2: frozen transformer embeddings + MLP head (Eclipse bug triage).

Install:  python -m pip install torch sentence-transformers scikit-learn pandas numpy
Usage:    python embed_frozen.py --models minilm
          python embed_frozen.py                 # e5, bge, mpnet
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
EMB_DIR = BASE_DIR / "embeddings"
RESULTS_DIR = BASE_DIR / "results"
SEED = 42

MODELS = {
    "e5": ("intfloat/e5-base-v2", "query: "),
    "bge": ("BAAI/bge-base-en-v1.5", ""),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", ""),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
}


def embed(key, texts_train, texts_test, max_len, batch_size, device):
    EMB_DIR.mkdir(exist_ok=True)
    f_tr, f_te = EMB_DIR / f"{key}_train.npy", EMB_DIR / f"{key}_test.npy"
    if f_tr.exists() and f_te.exists():
        print(f"  using cached embeddings for {key}")
        return np.load(f_tr), np.load(f_te)

    from sentence_transformers import SentenceTransformer

    hf_id, prefix = MODELS[key]
    print(f"  loading {hf_id} on {device} ...")
    model = SentenceTransformer(hf_id, device=device)
    model.max_seq_length = max_len

    def enc(texts):
        return model.encode(
            [prefix + str(t) for t in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    t0 = time.time()
    e_tr, e_te = enc(texts_train), enc(texts_test)
    print(f"  encoded in {time.time() - t0:.0f}s, dim={e_tr.shape[1]}")
    np.save(f_tr, e_tr)
    np.save(f_te, e_te)
    return e_tr, e_te


def make_mlp(dim, n_classes):
    return nn.Sequential(
        nn.Linear(dim, 512), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(512, n_classes),
    )


def train_mlp(X_tr, y_tr, X_val, y_val, n_classes, device, epochs=60, patience=6):
    torch.manual_seed(SEED)
    model = make_mlp(X_tr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

    best_acc, best_state, bad = -1.0, None, 0
    epoch = 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss_fn(model(X_tr_t[idx]), y_tr_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_acc = (model(X_val_t).argmax(1).cpu().numpy() == y_val).mean()
        if val_acc > best_acc:
            best_acc, bad = val_acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    print(f"  MLP stopped at epoch {epoch + 1}, best val acc {best_acc:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


def evaluate(model, X_te, y_te, device):
    with torch.no_grad():
        logits = model(torch.tensor(X_te, dtype=torch.float32, device=device))
    k = min(5, logits.shape[1])
    top5 = torch.topk(logits, k, dim=1).indices.cpu().numpy()
    pred = top5[:, 0]
    return {
        "top1": accuracy_score(y_te, pred),
        "top3": float(np.mean([t in row[:3] for t, row in zip(y_te, top5)])),
        "top5": float(np.mean([t in row for t, row in zip(y_te, top5)])),
        "macro_f1": f1_score(y_te, pred, average="macro"),
        "weighted_f1": f1_score(y_te, pred, average="weighted"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["e5", "bge", "mpnet"], choices=list(MODELS))
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    train = pd.read_csv(DATA_DIR / "train_text.csv", keep_default_na=False)
    test = pd.read_csv(DATA_DIR / "test_text.csv", keep_default_na=False)
    y_tr_all, y_te = train["label"].to_numpy(), test["label"].to_numpy()
    n_classes = int(max(y_tr_all.max(), y_te.max()) + 1)

    tr_idx, val_idx = train_test_split(
        np.arange(len(train)), test_size=0.10, random_state=SEED, stratify=y_tr_all
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for key in args.models:
        print(f"\n=== {key} ({MODELS[key][0]}) ===")
        e_tr, e_te = embed(
            key, train["raw_text"].tolist(), test["raw_text"].tolist(),
            args.max_len, args.batch_size, device,
        )
        mlp = train_mlp(e_tr[tr_idx], y_tr_all[tr_idx], e_tr[val_idx], y_tr_all[val_idx],
                        n_classes, device)
        res = {"model": f"{key} + MLP (frozen)", **evaluate(mlp, e_te, y_te, device)}
        rows.append(res)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})

    out = RESULTS_DIR / "frozen_results.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[~old["model"].isin(new["model"])], new])
    new = new.sort_values("top1", ascending=False)
    new.to_csv(out, index=False)
    print("\n" + new.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
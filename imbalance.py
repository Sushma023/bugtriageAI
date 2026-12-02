import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn

import embed_frozen as ef


def train_weighted(X_tr, y_tr, X_val, y_val, n_classes, device, power,
                   epochs=60, patience=8):
    torch.manual_seed(ef.SEED)
    counts = np.maximum(np.bincount(y_tr, minlength=n_classes), 1).astype(float)
    w = counts ** (-power)
    w = w / (w * counts).sum() * counts.sum()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))

    model = ef.make_mlp(X_tr.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

    best, best_state, bad, epoch = -1.0, None, 0, 0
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
            pred = model(X_val_t).argmax(1).cpu().numpy()
        score = f1_score(y_val, pred, average="macro")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    print(f"  stopped at epoch {epoch + 1}, best val macro-F1 {best:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="minilm", choices=list(ef.MODELS))
    ap.add_argument("--power", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = pd.read_csv(ef.DATA_DIR / "train_text.csv", keep_default_na=False)
    test = pd.read_csv(ef.DATA_DIR / "test_text.csv", keep_default_na=False)
    y_all, y_te = train["label"].to_numpy(), test["label"].to_numpy()
    n_classes = int(max(y_all.max(), y_te.max()) + 1)

    e_tr = np.load(ef.EMB_DIR / f"{args.model}_train.npy")
    e_te = np.load(ef.EMB_DIR / f"{args.model}_test.npy")
    tr_idx, val_idx = train_test_split(
        np.arange(len(train)), test_size=0.10, random_state=ef.SEED, stratify=y_all
    )

    mlp = train_weighted(e_tr[tr_idx], y_all[tr_idx], e_tr[val_idx], y_all[val_idx],
                         n_classes, device, args.power)
    name = f"{args.model} + MLP (frozen, weighted p={args.power})"
    res = {"model": name, **ef.evaluate(mlp, e_te, y_te, device)}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})

    ef.RESULTS_DIR.mkdir(exist_ok=True)
    out = ef.RESULTS_DIR / "frozen_results.csv"
    new = pd.DataFrame([res])
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[~old["model"].isin(new["model"])], new])
    new.sort_values("top1", ascending=False).to_csv(out, index=False)
    print("\n" + new.sort_values("top1", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
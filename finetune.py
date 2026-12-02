"""
Step 3: fine-tune a transformer end to end (Eclipse bug triage).
Usage:  .\venv\Scripts\python.exe finetune.py --model minilm --epochs 4
        .\venv\Scripts\python.exe finetune.py --model bge --epochs 3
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
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
SEED = 42

MODELS = {
    "e5": ("intfloat/e5-base-v2", "query: "),
    "bge": ("BAAI/bge-base-en-v1.5", ""),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", ""),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
}


class Classifier(nn.Module):
    def __init__(self, hf_id, n_classes):
        super().__init__()
        self.enc = AutoModel.from_pretrained(hf_id)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.enc.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(self.drop(pooled))


def batchify(tok, texts, max_len, device):
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


@torch.no_grad()
def predict_logits(model, tok, texts, max_len, bs, device):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        ids, mask = batchify(tok, texts[i:i + bs], max_len, device)
        out.append(model(ids, mask).float().cpu())
    return torch.cat(out)


def metrics(logits, y):
    k = min(5, logits.shape[1])
    top = torch.topk(logits, k, dim=1).indices.numpy()
    pred = top[:, 0]
    return {
        "top1": accuracy_score(y, pred),
        "top3": float(np.mean([t in r[:3] for t, r in zip(y, top)])),
        "top5": float(np.mean([t in r for t, r in zip(y, top)])),
        "macro_f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="minilm", choices=list(MODELS))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--patience", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_id, prefix = MODELS[args.model]
    lr = args.lr or (1e-4 if args.model == "minilm" else 3e-5)
    print(f"device: {device} | model: {hf_id} | lr: {lr}")

    train = pd.read_csv(DATA_DIR / "train_text.csv", keep_default_na=False)
    test = pd.read_csv(DATA_DIR / "test_text.csv", keep_default_na=False)
    y_all, y_te = train["label"].to_numpy(), test["label"].to_numpy()
    n_classes = int(max(y_all.max(), y_te.max()) + 1)
    texts_all = [prefix + str(t) for t in train["raw_text"]]
    texts_te = [prefix + str(t) for t in test["raw_text"]]

    tr_idx, val_idx = train_test_split(
        np.arange(len(train)), test_size=0.10, random_state=SEED, stratify=y_all
    )
    X_tr = [texts_all[i] for i in tr_idx]
    y_tr = y_all[tr_idx]
    X_val = [texts_all[i] for i in val_idx]
    y_val = y_all[val_idx]

    tok = AutoTokenizer.from_pretrained(hf_id)
    model = Classifier(hf_id, n_classes).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = (len(X_tr) + args.batch_size - 1) // args.batch_size
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    loss_fn = nn.CrossEntropyLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_acc, best_state, bad = -1.0, None, 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = np.random.permutation(len(X_tr))
        running = 0.0
        for s, i in enumerate(range(0, len(perm), args.batch_size)):
            idx = perm[i:i + args.batch_size]
            ids, mask = batchify(tok, [X_tr[j] for j in idx], args.max_len, device)
            y = torch.tensor(y_tr[idx], dtype=torch.long, device=device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(ids, mask), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if s % 200 == 0:
                print(f"  epoch {epoch + 1} step {s}/{steps_per_epoch} loss {running / (s + 1):.4f} "
                      f"[{time.time() - t0:.0f}s]", flush=True)

        val_logits = predict_logits(model, tok, X_val, args.max_len, 128, device)
        val_acc = (val_logits.argmax(1).numpy() == y_val).mean()
        print(f"epoch {epoch + 1}: val acc {val_acc:.4f} [{time.time() - t0:.0f}s]")
        if val_acc > best_acc:
            best_acc, bad = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    te_logits = predict_logits(model, tok, texts_te, args.max_len, 128, device)
    res = {"model": f"{args.model} fine-tuned", **metrics(te_logits, y_te)}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "finetune_results.csv"
    new = pd.DataFrame([res])
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[~old["model"].isin(new["model"])], new])
    new.sort_values("top1", ascending=False).to_csv(out, index=False)
    print("\n" + new.sort_values("top1", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
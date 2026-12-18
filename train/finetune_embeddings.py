"""Fine-tune the embedding model (bge-small) on (question, chunk) pairs with a plain PyTorch loop.

The idea, contrastive learning with in-batch negatives: take a batch of N pairs. Question i should be
closer to its own chunk i than to the other N-1 chunks in the batch, so those chunks act as free
wrong answers. The loss is cross-entropy over the N x N similarity matrix.

Leave-one-document-out: to test on a document, train on the OTHER documents only, so the model never
sees the passages the golden questions point at. Run one fold, or all three:

    python -m train.finetune_embeddings --held-out CN_Transport_UDP_TCP.pdf
    python -m train.finetune_embeddings --all-folds
"""
import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from evals.benchmark import load_docs, load_golden, log_results
from study.config import EMBED_MODEL
from study.retrieval import Embedder
from train.pairs import (chunk_sha, chunk_texts, drop_leaky, load_pairs, pair_key, pairs_without_doc,
                         split_train_val)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SCALE = 20.0           # similarities are multiplied by this before the softmax (temperature 0.05)
MAX_SEQ_LENGTH = 256
NUM_THREADS = 2
DEFAULTS = {"epochs": 3, "batch_size": 16, "lr": 2e-5, "warmup_ratio": 0.1, "weight_decay": 0.01, "seed": 42}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def embed(model, texts):
    """Texts -> unit-length vectors, WITH gradients (unlike model.encode, which is for inference)."""
    prepare = getattr(model, "preprocess", None) or model.tokenize     # tokenize() was renamed in newer versions
    features = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in prepare(texts).items()}
    return F.normalize(model(features)["sentence_embedding"], dim=-1)


def contrastive_loss(queries, passages, passage_ids, scale=SCALE):
    """Cross-entropy over the question-vs-chunk similarity matrix; the diagonal is the right answer.

    If two pairs in a batch are about the same chunk, that chunk is not a wrong answer for the
    other question, so those cells are masked out instead of being counted as negatives.
    """
    n = queries.shape[0]
    logits = scale * queries @ passages.T
    passage_ids = passage_ids.cpu()
    duplicate = (passage_ids[:, None] == passage_ids[None, :]) & ~torch.eye(n, dtype=torch.bool)
    return F.cross_entropy(logits.masked_fill(duplicate.to(logits.device), float("-inf")), torch.arange(n, device=logits.device))


def batch_loss(model, batch, texts, prefix):
    ids = {}
    passage_ids = torch.tensor([ids.setdefault(pair_key(p), len(ids)) for p in batch])
    queries = embed(model, [prefix + p["question"] for p in batch])
    passages = embed(model, [texts[pair_key(p)] for p in batch])
    return contrastive_loss(queries, passages, passage_ids)


def make_batches(pairs, batch_size, rng=None):
    order = list(range(len(pairs)))
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        batch = [pairs[i] for i in order[start:start + batch_size]]
        if len(batch) >= 2:          # one pair has no negatives to learn from
            yield batch


@torch.no_grad()
def validation_loss(model, pairs, texts, batch_size, prefix):
    model.eval()
    total, count = 0.0, 0
    for batch in make_batches(pairs, batch_size):
        total += batch_loss(model, batch, texts, prefix).item() * len(batch)
        count += len(batch)
    return total / count if count else float("nan")


def save_checkpoint(model, out_dir, model_name, history, best_epoch, n_train, n_val, lr, batch_size, seed, complete):
    out_dir = Path(out_dir)
    model.save(str(out_dir))
    (out_dir / "training_log.json").write_text(json.dumps(
        {"base_model": model_name, "history": history, "kept_epoch": best_epoch, "n_train": n_train,
         "n_val": n_val, "lr": lr, "batch_size": batch_size, "seed": seed, "complete": complete}, indent=2))


def finetune(model_name, train_pairs, val_pairs, texts, out_dir=None, epochs=DEFAULTS["epochs"],
             batch_size=DEFAULTS["batch_size"], lr=DEFAULTS["lr"], warmup_ratio=DEFAULTS["warmup_ratio"],
             weight_decay=DEFAULTS["weight_decay"], seed=DEFAULTS["seed"], prefix=Embedder.QUERY_PREFIX, log=print):
    """Train, log train/validation loss per epoch, keep the epoch with the lowest validation loss.

    Epoch 0 in the history is the untouched base model, for reference. Returns (model, history).
    The golden questions are not involved at any point: only the validation loss picks the epoch.
    """
    from sentence_transformers import SentenceTransformer
    seed_everything(seed)
    torch.set_num_threads(NUM_THREADS)             # keep the laptop usable while training
    device = "cuda" if torch.cuda.is_available() else "cpu"      # a free Colab GPU makes this ~20x faster
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = math.ceil(len(train_pairs) / batch_size)
    total_steps, warmup_steps = epochs * steps_per_epoch, max(1, int(warmup_ratio * epochs * steps_per_epoch))
    scheduler = LambdaLR(optimizer, lambda s: (s + 1) / warmup_steps if s < warmup_steps
                         else max(0.0, (total_steps - s) / max(1, total_steps - warmup_steps)))

    history = [{"epoch": 0, "train_loss": None, "val_loss": validation_loss(model, val_pairs, texts, batch_size, prefix)}]
    log(f"  epoch 0 (base model): val loss {history[0]['val_loss']:.4f}")
    best_val, best_state, shuffle = float("inf"), None, random.Random(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in make_batches(train_pairs, batch_size, shuffle):
            optimizer.zero_grad()
            loss = batch_loss(model, batch, texts, prefix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "val_loss": validation_loss(model, val_pairs, texts, batch_size, prefix)}
        history.append(row)
        log(f"  epoch {epoch}: train loss {row['train_loss']:.4f}  val loss {row['val_loss']:.4f}")
        if row["val_loss"] < best_val:
            best_val, best_epoch = row["val_loss"], epoch
            best_state = copy.deepcopy(model.state_dict())
            if out_dir:                            # checkpoint: the best epoch so far is always on disk
                save_checkpoint(model, out_dir, model_name, history, best_epoch, len(train_pairs), len(val_pairs),
                                lr, batch_size, seed, complete=False)

    model.load_state_dict(best_state)
    model.eval()
    log(f"  kept epoch {best_epoch} (lowest validation loss {best_val:.4f})")
    if out_dir:
        save_checkpoint(model, out_dir, model_name, history, best_epoch, len(train_pairs), len(val_pairs),
                        lr, batch_size, seed, complete=True)
    return model, history


def fold_dir(held_out):
    return MODELS_DIR / f"bge-small-ft-heldout-{Path(held_out).stem}"


def prepare_fold(held_out, pairs, docs, golden_cases, val_fraction=0.1, seed=DEFAULTS["seed"]):
    """The leakage rules in code: returns (train, val, report) and prints every check."""
    texts = chunk_texts(docs)
    stale = [p for p in pairs if chunk_sha(texts.get(pair_key(p), "")) != p["chunk_sha"]]
    if stale:
        raise SystemExit(f"{len(stale)} pairs no longer match the chunk text (chunking changed?). Re-run train.make_pairs.")
    clean, _ = drop_leaky(pairs, [c["question"] for c in golden_cases])
    usable = pairs_without_doc(clean, held_out)
    train, val = split_train_val(usable, val_fraction, seed)

    gold_pages = {p for c in golden_cases if c["doc"] == held_out for p in c["gold_pages"]}
    gold_chunks = {k for k in texts if k.startswith(held_out + "|") and int(k.split("|")[1]) in gold_pages}
    seen = {pair_key(p) for p in train + val}
    assert not any(p["doc"] == held_out for p in train + val), "held-out document leaked into training"
    assert not (seen & gold_chunks), "a gold passage leaked into training"
    print(f"Fold '{held_out}': {len(train) + len(val)} pairs from {len(seen)} chunks of the other documents "
          f"-> train {len(train)} / validation {len(val)} (split by chunk, seed {seed}). "
          f"Chunks of the held-out document used: 0. Gold passages used: {len(seen & gold_chunks)}.")
    return train, val, texts


def run_fold(held_out, docs, pairs, golden_cases, **hyper):
    train, val, texts = prepare_fold(held_out, pairs, docs, golden_cases)
    out = fold_dir(held_out)
    done = out / "training_log.json"
    if done.exists() and json.loads(done.read_text()).get("complete"):
        print(f"  fold already trained ({out.name}); skipping")
        return out, json.loads(done.read_text())["history"]
    _, history = finetune(EMBED_MODEL, train, val, texts, out_dir=out, **hyper)
    cfg = {**DEFAULTS, **hyper}
    for h in history[1:]:
        log_results({"eval": "finetune", "note": f"leave-one-doc-out, held out {held_out}", "mode": "train",
                     "n": len(train), "embed_model": EMBED_MODEL, "epoch": h["epoch"],
                     "train_loss": h["train_loss"], "val_loss": h["val_loss"], "n_val": len(val),
                     "lr": str(cfg["lr"]), "batch_size": cfg["batch_size"]})
    return out, history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--held-out", help="document to leave out of training, e.g. CN_Transport_UDP_TCP.pdf")
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    a = ap.parse_args()
    docs, all_pairs, golden = load_docs(), load_pairs(), load_golden()
    folds = sorted(docs) if a.all_folds else [a.held_out]
    if not folds[0]:
        ap.error("give --held-out <pdf name> or --all-folds")
    for name in folds:
        run_fold(name, docs, all_pairs, golden, epochs=a.epochs, lr=a.lr, batch_size=a.batch_size)

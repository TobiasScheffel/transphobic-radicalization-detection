"""Fine-tuning and embedding with transformer encoders (PyTorch, CPU).

The training loop is written out explicitly rather than hidden in a trainer class,
so every step is visible:

1. **Batches.** Texts are tokenized once. Training batches group texts of similar
   length (shuffled buckets), so little compute is wasted on padding.
2. **Forward pass.** The encoder turns each batch into two logits per text
   (not transphobic / transphobic).
3. **Loss.** Cross-entropy with class weights n / (2 · n_class), so mistakes on the
   rarer class cost more. This counters imbalance without resampling.
4. **Backward pass and update.** Gradients are clipped to norm 1.0 for stability;
   AdamW updates the weights; the learning rate warms up linearly for the first
   10% of steps, then decays linearly to zero.
5. **Early stopping.** After each epoch the model scores the validation set; the
   epoch with the best validation PR-AUC is kept, and training stops after
   ``patience`` epochs without improvement.

The token-embedding matrix is frozen (see D-013): for mmBERT it holds 98M of the
141M parameters because of the large multilingual vocabulary, and updating it on
3,000 English texts adds cost and over-fitting risk for little benefit.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from hate_detection.metrics import pr_auc


def class_weights(y: Sequence[int]) -> torch.Tensor:
    """Balanced class weights n / (2 · n_c) for a binary label vector."""
    y = np.asarray(y)
    counts = np.bincount(y, minlength=2).astype(float)
    if (counts == 0).any():
        raise ValueError("Both classes must be present to compute class weights.")
    return torch.tensor(len(y) / (2 * counts), dtype=torch.float32)


def length_bucketed_batches(
    lengths: Sequence[int], batch_size: int, rng: np.random.Generator, bucket_factor: int = 50
) -> list[np.ndarray]:
    """Shuffle, then sort by length within buckets of ``bucket_factor`` batches.

    Batches contain similar lengths (less padding) but their order and composition
    still change every epoch.
    """
    order = rng.permutation(len(lengths))
    lengths = np.asarray(lengths)
    bucket = batch_size * bucket_factor
    batches = []
    for start in range(0, len(order), bucket):
        chunk = order[start : start + bucket]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def pad_batch(input_ids: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad token id lists to the longest sequence in the batch."""
    width = max(len(ids) for ids in input_ids)
    ids = torch.full((len(input_ids), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(input_ids), width), dtype=torch.long)
    for i, seq in enumerate(input_ids):
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, : len(seq)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average token vectors, ignoring padding."""
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def last_token_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Vector of the last non-padding token (right padding)."""
    last = mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0]), last]


@dataclass
class TrainConfig:
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    batch_size: int = 16
    max_epochs: int = 4
    patience: int = 1
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    freeze_embeddings: bool = True
    seed: int = 42


@dataclass
class TrainResult:
    best_epoch: int
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0


@torch.no_grad()
def predict_logit_margin(
    model: nn.Module, input_ids: list[list[int]], pad_id: int, batch_size: int = 64
) -> np.ndarray:
    """Score = logit(transphobic) − logit(not transphobic), in the input order."""
    model.eval()
    order = np.argsort([len(x) for x in input_ids], kind="stable")
    scores = np.empty(len(input_ids), dtype=np.float64)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        logits = model(**pad_batch([input_ids[i] for i in idx], pad_id)).logits.float()
        scores[idx] = (logits[:, 1] - logits[:, 0]).numpy()
    return scores


def train_classifier(
    model: nn.Module,
    train_ids: list[list[int]],
    y_train: Sequence[int],
    val_ids: list[list[int]],
    y_val: Sequence[int],
    pad_id: int,
    cfg: TrainConfig,
    log: Callable[[str], None] = print,
) -> TrainResult:
    """Fine-tune ``model`` (a sequence classifier with 2 outputs) with early stopping.

    The model is modified in place and ends up holding the weights of the best epoch.
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    y_train_t = torch.tensor(np.asarray(y_train), dtype=torch.long)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train))

    if cfg.freeze_embeddings:
        for p in model.get_input_embeddings().parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    steps_per_epoch = math.ceil(len(train_ids) / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.max_epochs
    warmup = max(1, int(cfg.warmup_ratio * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    lengths = [len(x) for x in train_ids]
    best_score, best_state, best_epoch, bad_epochs = -np.inf, None, 0, 0
    result = TrainResult(best_epoch=0)
    start = time.perf_counter()

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running, n_seen = 0.0, 0
        for step, idx in enumerate(length_bucketed_batches(lengths, cfg.batch_size, rng), 1):
            batch = pad_batch([train_ids[i] for i in idx], pad_id)
            logits = model(**batch).logits
            loss = loss_fn(logits.float(), y_train_t[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(idx)
            n_seen += len(idx)
            if step % 50 == 0:
                log(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {running / n_seen:.4f}")

        val_score = pr_auc(np.asarray(y_val), predict_logit_margin(model, val_ids, pad_id))
        result.history.append(
            {
                "epoch": epoch,
                "train_loss": round(running / n_seen, 5),
                "val_pr_auc": round(val_score, 5),
                "elapsed_s": round(time.perf_counter() - start, 1),
            }
        )
        log(f"epoch {epoch}: train loss {running / n_seen:.4f}, val PR-AUC {val_score:.4f}")
        if val_score > best_score:
            best_score, best_epoch, bad_epochs = val_score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                log(f"early stopping after epoch {epoch} (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    result.best_epoch = best_epoch
    result.seconds = round(time.perf_counter() - start, 1)
    return result


@torch.no_grad()
def embed(
    model: nn.Module,
    input_ids: list[list[int]],
    pad_id: int,
    pooling: str = "mean",
    batch_size: int = 32,
    normalize: bool = True,
) -> np.ndarray:
    """Frozen sentence embeddings (mean or last-token pooling), in the input order."""
    model.eval()
    pool = {"mean": mean_pool, "last": last_token_pool}[pooling]
    order = np.argsort([len(x) for x in input_ids], kind="stable")
    out = None
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = pad_batch([input_ids[i] for i in idx], pad_id)
        hidden = model(**batch).last_hidden_state.float()
        vectors = pool(hidden, batch["attention_mask"])
        if normalize:
            vectors = torch.nn.functional.normalize(vectors, dim=-1)
        if out is None:
            out = np.empty((len(input_ids), vectors.shape[1]), dtype=np.float32)
        out[idx] = vectors.numpy()
    return out


# ------------------------------------------------------------------ LP-FT
# Linear probing then fine-tuning (Kumar et al., 2022): first fit only the classification
# head on frozen features, then fine-tune everything starting from that head. A random
# head sends large, noisy gradients into the pretrained layers at the start of fine-tuning
# and distorts the features; a fitted head keeps those early updates small.


@torch.no_grad()
def pooled_features(
    model: nn.Module, input_ids: list[list[int]], pad_id: int, batch_size: int = 64
) -> torch.Tensor:
    """Frozen encoder output, pooled the way the classifier pools it (``mean`` or ``cls``)."""
    model.eval()
    pooling = model.config.classifier_pooling
    order = np.argsort([len(x) for x in input_ids], kind="stable")
    out = None
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch = pad_batch([input_ids[i] for i in idx], pad_id)
        hidden = model.model(**batch).last_hidden_state.float()
        vectors = hidden[:, 0] if pooling == "cls" else mean_pool(hidden, batch["attention_mask"])
        if out is None:
            out = torch.empty((len(input_ids), vectors.shape[1]))
        out[torch.as_tensor(idx)] = vectors
    return out


@dataclass
class ProbeConfig:
    learning_rate: float = 1e-3
    max_steps: int = 500
    eval_every: int = 25
    patience: int = 4


def linear_probe(
    model: nn.Module,
    train_ids: list[list[int]],
    y_train: Sequence[int],
    val_ids: list[list[int]],
    y_val: Sequence[int],
    pad_id: int,
    cfg: ProbeConfig,
    seed: int = 42,
) -> dict:
    """Fit only the classification head (``model.head`` + ``model.classifier``) on frozen features.

    Features are computed once, then the head is trained full-batch with class-weighted
    cross-entropy; the step with the best validation PR-AUC is kept. Returns a summary.
    """
    torch.manual_seed(seed)
    x_train = pooled_features(model, train_ids, pad_id)
    x_val = pooled_features(model, val_ids, pad_id)
    y_t = torch.tensor(np.asarray(y_train), dtype=torch.long)
    head = nn.ModuleList([model.head, model.classifier])
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train))
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg.learning_rate)

    def logits(x: torch.Tensor) -> torch.Tensor:
        return model.classifier(model.drop(model.head(x)))

    best, best_state, best_step, bad, history = -np.inf, None, 0, 0, []
    for step in range(1, cfg.max_steps + 1):
        head.train()
        loss = loss_fn(logits(x_train), y_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % cfg.eval_every == 0:
            head.eval()
            with torch.no_grad():
                z = logits(x_val)
            score = pr_auc(np.asarray(y_val), (z[:, 1] - z[:, 0]).numpy())
            history.append(
                {"step": step, "train_loss": round(loss.item(), 5), "val_pr_auc": round(score, 5)}
            )
            if score > best:
                best, best_step, bad = score, step, 0
                best_state = copy.deepcopy(head.state_dict())
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    head.load_state_dict(best_state)
    return {"best_step": best_step, "best_val_pr_auc": round(best, 5), "history": history}

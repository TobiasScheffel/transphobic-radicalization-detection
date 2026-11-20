import numpy as np
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel

from hate_detection.encoder import (
    TrainConfig,
    class_weights,
    embed,
    last_token_pool,
    length_bucketed_batches,
    mean_pool,
    pad_batch,
    predict_logit_margin,
    train_classifier,
)

TINY = BertConfig(
    vocab_size=20,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
    max_position_embeddings=32,
    num_labels=2,
)


def synthetic_ids(n: int, seed: int) -> tuple[list[list[int]], np.ndarray]:
    """Token-id sequences where token 5 marks class 1 and token 6 marks class 0."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    ids = []
    for label in y:
        length = int(rng.integers(3, 10))
        body = rng.integers(7, 20, length).tolist()
        body[int(rng.integers(0, length))] = 5 if label else 6
        ids.append([1, *body, 2])
    return ids, y


def test_class_weights_balance_classes():
    w = class_weights([0, 0, 0, 1])
    assert torch.allclose(w, torch.tensor([4 / 6, 4 / 2]))
    with pytest.raises(ValueError):
        class_weights([1, 1])


def test_length_bucketed_batches_cover_every_item_once():
    lengths = np.random.default_rng(0).integers(1, 100, 103)
    batches = length_bucketed_batches(
        lengths, batch_size=8, rng=np.random.default_rng(1), bucket_factor=2
    )
    flat = np.concatenate(batches)
    assert sorted(flat.tolist()) == list(range(103))
    assert max(len(b) for b in batches) == 8


def test_pad_batch_and_pooling():
    batch = pad_batch([[3, 4, 5], [6]], pad_id=0)
    assert batch["input_ids"].tolist() == [[3, 4, 5], [6, 0, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    hidden = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    assert torch.allclose(mean_pool(hidden, batch["attention_mask"])[1], hidden[1, 0])
    assert torch.allclose(last_token_pool(hidden, batch["attention_mask"])[0], hidden[0, 2])
    assert torch.allclose(last_token_pool(hidden, batch["attention_mask"])[1], hidden[1, 0])


def test_train_classifier_learns_and_keeps_best_epoch():
    torch.manual_seed(0)
    train_ids, y_train = synthetic_ids(200, seed=0)
    val_ids, y_val = synthetic_ids(80, seed=1)
    model = BertForSequenceClassification(TINY)
    cfg = TrainConfig(learning_rate=5e-3, batch_size=16, max_epochs=3, patience=1, seed=0)
    result = train_classifier(model, train_ids, y_train, val_ids, y_val, 0, cfg, log=lambda _: None)
    assert 1 <= result.best_epoch <= 3
    best_val = max(h["val_pr_auc"] for h in result.history)
    assert best_val == result.history[result.best_epoch - 1]["val_pr_auc"]
    assert best_val > 0.9
    scores = predict_logit_margin(model, val_ids, pad_id=0)
    assert scores[y_val == 1].mean() > scores[y_val == 0].mean()
    # embeddings stay frozen
    assert not model.get_input_embeddings().weight.requires_grad


def test_predict_and_embed_preserve_input_order():
    torch.manual_seed(0)
    ids, _ = synthetic_ids(30, seed=2)
    model = BertForSequenceClassification(TINY)
    together = predict_logit_margin(model, ids, pad_id=0, batch_size=7)
    alone = np.array([predict_logit_margin(model, [x], pad_id=0)[0] for x in ids])
    assert np.allclose(together, alone, atol=1e-5)
    encoder = BertModel(TINY)
    vectors = embed(encoder, ids, pad_id=0, pooling="mean", batch_size=7)
    single = embed(encoder, [ids[3]], pad_id=0, pooling="mean")
    assert vectors.shape == (30, 16)
    assert np.allclose(vectors[3], single[0], atol=1e-5)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_linear_probe_trains_only_the_head():
    from transformers import ModernBertConfig, ModernBertForSequenceClassification

    from hate_detection.encoder import ProbeConfig, linear_probe, pooled_features

    torch.manual_seed(0)
    config = ModernBertConfig(
        vocab_size=20,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        classifier_pooling="mean",
        num_labels=2,
    )
    model = ModernBertForSequenceClassification(config)
    train_ids, y_train = synthetic_ids(200, seed=0)
    val_ids, y_val = synthetic_ids(80, seed=1)
    encoder_before = {k: v.clone() for k, v in model.model.state_dict().items()}
    head_before = model.classifier.weight.clone()

    summary = linear_probe(
        model,
        train_ids,
        y_train,
        val_ids,
        y_val,
        pad_id=0,
        cfg=ProbeConfig(learning_rate=1e-2, max_steps=200, eval_every=20, patience=3),
        seed=0,
    )

    for k, v in model.model.state_dict().items():
        assert torch.equal(v, encoder_before[k]), f"encoder weight {k} changed"
    assert not torch.equal(model.classifier.weight, head_before)
    assert summary["best_val_pr_auc"] == max(h["val_pr_auc"] for h in summary["history"])
    features = pooled_features(model, val_ids[:5], pad_id=0)
    assert features.shape == (5, 16)

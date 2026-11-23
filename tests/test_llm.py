import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from hate_detection.llm import (
    PLACEHOLDER,
    PrefixCachedScorer,
    candidate_token_ids,
    level_scores,
    split_prompt,
)

TEMPLATE = (
    "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)


@pytest.fixture(scope="module")
def tokenizer():
    """Character-level tokenizer with a tiny chat template (no download needed)."""
    chars = list("abcdefghijklmnopqrstuvwxyz0123456789 :<>/.,!?'\n") + [PLACEHOLDER]
    vocab = {"[UNK]": 0, "[PAD]": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]")
    fast.chat_template = TEMPLATE
    return fast


@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    return LlamaForCausalLM(config).eval()


MESSAGES = [
    {"role": "system", "content": "policy: rate content."},
    {"role": "user", "content": "content: {content}"},
]


def test_split_prompt_around_placeholder(tokenizer):
    parts = split_prompt(tokenizer, MESSAGES, answer_prefix="level:")
    assert parts.prefix == "<system>policy: rate content.</system><user>content: "
    assert parts.suffix == "</user><assistant>level:"
    with pytest.raises(ValueError):
        split_prompt(tokenizer, [{"role": "user", "content": "no placeholder"}], "x")


def test_candidate_token_ids_must_be_distinct(tokenizer):
    assert len(candidate_token_ids(tokenizer, ["0", "1", "2"])) == 3
    with pytest.raises(ValueError):
        candidate_token_ids(tokenizer, ["ab", "ac"])


def test_prefix_cache_matches_full_forward_pass(model, tokenizer):
    scorer = PrefixCachedScorer(model, tokenizer, MESSAGES, "level:", ["0", "1", "2", "3"])
    for text in ["hello there", "a much longer piece of synthetic text, ok?", ""]:
        cached = scorer.score_one(text)
        full = scorer.score_uncached(text)
        assert np.allclose(cached, full, atol=1e-5)
        assert np.exp(cached).sum() == pytest.approx(1.0)
    # The cache is reused, not mutated: scoring twice gives the same result.
    assert np.allclose(scorer.score_one("hello"), scorer.score_one("hello"))


def test_score_returns_log_probabilities_and_timings(model, tokenizer):
    scorer = PrefixCachedScorer(
        model, tokenizer, MESSAGES, "level:", ["0", "1"], max_content_tokens=5
    )
    probs, seconds = scorer.score(["abcdefghij", "abcdexxxxx"])
    assert probs.shape == (2, 2) and (seconds > 0).all()
    # Content is truncated to 5 tokens, so both texts score identically.
    assert np.allclose(probs[0], probs[1])


def test_level_scores():
    probs = np.array([[0.7, 0.2, 0.1, 1e-9], [0.1, 0.1, 0.2, 0.6]])
    s = level_scores(np.log(probs))
    assert np.allclose(s["p_positive"], [0.3, 0.9])
    assert np.allclose(s["log_odds"], np.log([0.3 / 0.7, 0.9 / 0.1]))
    assert np.allclose(s["expected_level"], [0.4, 2.3])
    assert s["argmax_level"].tolist() == [0, 3]


def test_log_odds_rank_items_whose_probabilities_saturate():
    """P(level 0) of 1e-20 and 1e-40 are both 1.0 as p_positive but differ in log-odds."""
    logprobs = np.log(np.array([[1e-20, 1.0, 1e-30, 1e-30], [1e-40, 1.0, 1e-30, 1e-30]]))
    s = level_scores(logprobs)
    assert np.float32(s["p_positive"][0]) == np.float32(s["p_positive"][1]) == 1.0
    assert s["log_odds"][1] > s["log_odds"][0] + 40


def test_level_scores_with_an_intervention_category():
    """Category 4 (interventions) counts as not positive, like 0."""
    probs = np.array([[0.1, 0.2, 0.1, 0.0 + 1e-12, 0.6], [0.05, 0.05, 0.1, 0.8, 1e-12]])
    probs = probs / probs.sum(axis=1, keepdims=True)
    s = level_scores(np.log(probs), positive_levels=[1, 2, 3])
    assert np.allclose(s["p_positive"], probs[:, 1:4].sum(axis=1))
    p0, p4 = probs[0, 0], probs[0, 4]
    assert s["log_odds"][0] == pytest.approx(np.log(probs[0, 1:4].sum() / (p0 + p4)))
    assert s["argmax_level"].tolist() == [4, 3]
    # expected level over 0..3 only, renormalized
    q = probs[1, :4] / probs[1, :4].sum()
    assert s["expected_level"][1] == pytest.approx(q @ np.arange(4))
    with pytest.raises(ValueError):
        level_scores(np.log(probs), positive_levels=[5])

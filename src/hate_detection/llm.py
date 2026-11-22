"""Policy-based classification with instruction-following language models (CPU).

The model reads a prompt that ends right before its answer (e.g. "... Level: ") and we
read the log-probabilities of the allowed answer tokens ("0", "1", "2", "3") from a
single forward pass. No free text is generated, so scoring is deterministic and yields
a continuous score, which the same evaluation code as for trained models can use.

**Log-odds, not probabilities.** Instruction-tuned models are often extremely
confident: P(level 0) can be 1e-12 for one item and 1e-30 for another. As
probabilities (float32, or rounded for storage) both become exactly 0, which creates
large ties at the top of the ranking and destroys low-FPR metrics. The binary score is
therefore the log-odds log P(level >= 1) - log P(level 0), computed in float64 from
the log-softmax over the candidates.

**Prefix caching.** Everything before the content (system prompt with the policy,
chat-template tokens) is identical for every item. Its key/value cache is computed
once and reused, so each item only costs a forward pass over its own tokens plus the
short suffix. With a policy of several hundred tokens this cuts compute per item by
an order of magnitude.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

PLACEHOLDER = "⁣CONTENT⁣"  # invisible separator characters make collisions unlikely


@dataclass
class PromptParts:
    prefix: str
    suffix: str


def split_prompt(
    tokenizer,
    messages: list[dict[str, str]],
    answer_prefix: str,
    chat_template_kwargs: dict | None = None,
) -> PromptParts:
    """Render the chat prompt with a placeholder and split it around the content.

    ``messages`` must contain ``{content}`` exactly once. The returned suffix includes
    the generation prompt and ``answer_prefix`` (e.g. "Level:").
    """
    rendered = [{**m, "content": m["content"].replace("{content}", PLACEHOLDER)} for m in messages]
    text = tokenizer.apply_chat_template(
        rendered, tokenize=False, add_generation_prompt=True, **(chat_template_kwargs or {})
    )
    if text.count(PLACEHOLDER) != 1:
        raise ValueError("The prompt must contain the {content} placeholder exactly once.")
    prefix, suffix = text.split(PLACEHOLDER)
    return PromptParts(prefix=prefix, suffix=suffix + answer_prefix)


def candidate_token_ids(tokenizer, candidates: Sequence[str]) -> list[int]:
    """First token id of each answer candidate; candidates must start with distinct tokens."""
    ids = [tokenizer(c, add_special_tokens=False)["input_ids"][0] for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Answer candidates {list(candidates)} do not start with distinct tokens.")
    return ids


class PrefixCachedScorer:
    """Probability distribution over answer candidates for each content string."""

    def __init__(
        self,
        model,
        tokenizer,
        messages: list[dict[str, str]],
        answer_prefix: str,
        candidates: Sequence[str],
        chat_template_kwargs: dict | None = None,
        max_content_tokens: int = 512,
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.parts = split_prompt(tokenizer, messages, answer_prefix, chat_template_kwargs)
        self.candidate_ids = candidate_token_ids(tokenizer, candidates)
        self.max_content_tokens = max_content_tokens
        self.prefix_ids = tokenizer(self.parts.prefix, add_special_tokens=False)["input_ids"]
        self.suffix_ids = tokenizer(self.parts.suffix, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            out = model(input_ids=torch.tensor([self.prefix_ids]), use_cache=True)
        self.prefix_cache = out.past_key_values

    def content_ids(self, text: str) -> list[int]:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return ids[: self.max_content_tokens]

    @torch.no_grad()
    def score_one(self, text: str) -> np.ndarray:
        ids = self.content_ids(text) + self.suffix_ids
        cache = copy.deepcopy(self.prefix_cache)
        logits = self.model(
            input_ids=torch.tensor([ids]), past_key_values=cache, use_cache=True
        ).logits[0, -1]
        return torch.log_softmax(logits.double()[self.candidate_ids], dim=-1).numpy()

    @torch.no_grad()
    def score_uncached(self, text: str) -> np.ndarray:
        """Reference implementation without the cache (used in tests)."""
        ids = self.prefix_ids + self.content_ids(text) + self.suffix_ids
        logits = self.model(input_ids=torch.tensor([ids])).logits[0, -1]
        return torch.log_softmax(logits.double()[self.candidate_ids], dim=-1).numpy()

    def score(self, texts: Sequence[str], log_every: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Candidate log-probabilities (n × candidates) and seconds per item."""
        probs = np.empty((len(texts), len(self.candidate_ids)))
        seconds = np.empty(len(texts))
        for i, text in enumerate(texts):
            start = time.perf_counter()
            probs[i] = self.score_one(text)
            seconds[i] = time.perf_counter() - start
            if log_every and (i + 1) % log_every == 0:
                print(
                    f"  {i + 1}/{len(texts)} items, {seconds[: i + 1].mean():.2f}s/item", flush=True
                )
        return probs, seconds


def level_scores(
    logprobs: np.ndarray, positive_levels: Sequence[int] | None = None
) -> dict[str, np.ndarray]:
    """Summaries of a distribution over answer categories 0..K-1, given log-probabilities.

    ``positive_levels`` are the categories that count as transphobic (default: all
    except 0). The AT policy uses 1..3; the VEEM policy uses 1..3 and treats 4
    (interventions) like 0.

    ``log_odds`` = log P(positive) - log P(not positive) is the binary score (no ties
    from saturation); ``p_positive`` = P(positive) is the same on the probability scale;
    ``expected_level`` is the probability-weighted mean over the ordinal scale 0 and the
    positive levels (renormalized), a graded score.
    """
    logprobs = np.asarray(logprobs, dtype=np.float64)
    k = logprobs.shape[1]
    pos = list(range(1, k)) if positive_levels is None else sorted(positive_levels)
    if not pos or min(pos) < 1 or max(pos) >= k:
        raise ValueError(f"positive_levels must lie in 1..{k - 1}")
    neg = [i for i in range(k) if i not in pos]
    log_pos = np.logaddexp.reduce(logprobs[:, pos], axis=1)
    log_neg = np.logaddexp.reduce(logprobs[:, neg], axis=1)
    ordinal = [0, *pos]
    p_ord = np.exp(
        logprobs[:, ordinal] - np.logaddexp.reduce(logprobs[:, ordinal], axis=1)[:, None]
    )
    return {
        "log_odds": log_pos - log_neg,
        "p_positive": np.exp(log_pos),
        "expected_level": p_ord @ np.array(ordinal, dtype=np.float64),
        "argmax_level": logprobs.argmax(axis=1),
    }

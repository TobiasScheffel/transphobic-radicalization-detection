import pytest

from hate_detection.dedup import (
    cluster_ids,
    duplicate_clusters,
    exact_duplicate_pairs,
    near_duplicate_pairs,
    normalize_text,
)


def test_normalize_text_drops_urls_mentions_and_punctuation():
    assert normalize_text("Hello, @someone!! See https://x.org/a?b=1  NOW") == "hello see now"


def test_exact_duplicate_pairs_link_to_first_occurrence():
    assert exact_duplicate_pairs(["a b", "c", "a b", "a b"]) == [(0, 2), (0, 3)]


def test_near_duplicate_pairs_finds_small_edits_only():
    texts = [
        "the weather in the city was sunny and warm all afternoon",
        "the weather in the city was sunny and warm all afternoon today",
        "a completely different sentence about cooking pasta at home",
    ]
    pairs = near_duplicate_pairs(texts, threshold=0.8)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]
    assert 0.8 <= pairs[0][2] <= 1.0


def test_near_duplicate_pairs_validates_threshold():
    with pytest.raises(ValueError):
        near_duplicate_pairs(["a", "b"], threshold=0)


def test_near_duplicate_pairs_handles_all_empty_texts():
    assert near_duplicate_pairs(["", ""], threshold=0.9) == []


def test_cluster_ids_are_transitive_and_compact():
    assert cluster_ids(5, [(0, 1), (1, 3)]).tolist() == [0, 0, 1, 0, 2]


def test_duplicate_clusters_merges_exact_and_near_duplicates():
    texts = [
        "Breaking: the council approved the new park budget today",
        "BREAKING the council approved the new park budget today!!",  # exact after normalization
        "Breaking: the council approved the new park budget today via",  # near duplicate
        "An unrelated post about a football match last night",
    ]
    ids, summary = duplicate_clusters(texts, threshold=0.8)
    assert ids[0] == ids[1] == ids[2] != ids[3]
    assert summary["exact_duplicate_pairs"] == 1
    assert summary["n_multi_item_clusters"] == 1
    assert summary["n_items_in_multi_item_clusters"] == 3

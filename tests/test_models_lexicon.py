import numpy as np
import pandas as pd
import pytest

from hate_detection.lexicon import LexiconScorer, load_hurtlex, load_terms
from hate_detection.models import (
    LexiconModel,
    MetadataModel,
    TfidfLogReg,
    TrivialModel,
    platform_balanced_weights,
)


def test_load_terms_skips_comments_and_blanks(tmp_path):
    path = tmp_path / "terms.txt"
    path.write_text("# header\n\nalpha\nbeta gamma  # inline comment\n", encoding="utf-8")
    assert load_terms(path) == ["alpha", "beta gamma"]


def test_load_hurtlex_filters_level(tmp_path):
    path = tmp_path / "hl.tsv"
    path.write_text(
        "id\tpos\tcategory\tstereotype\tlemma\tlevel\n"
        "1\tn\tcds\tno\tbadword\tconservative\n"
        "2\tn\tqas\tno\tmildword\tinclusive\n",
        encoding="utf-8",
    )
    assert load_hurtlex(path) == ["badword"]
    assert load_hurtlex(path, ["conservative", "inclusive"]) == ["badword", "mildword"]


def test_lexicon_scorer_matches_whole_words_and_phrases():
    scorer = LexiconScorer(["red apple", "pear"])
    assert scorer.count("A RED apple and a pear, another pear!") == 3
    assert scorer.count("pears and redapple") == 0
    with pytest.raises(ValueError):
        LexiconScorer(["!!!"])


def test_platform_balanced_weights_equalize_cells():
    platform = ["A"] * 8 + ["B"] * 2
    label = [1] * 6 + [0] * 2 + [1, 0]
    w = platform_balanced_weights(platform, label)
    totals = pd.DataFrame({"p": platform, "y": label, "w": w}).groupby(["p", "y"])["w"].sum()
    assert np.allclose(totals.to_numpy(), totals.iloc[0])
    assert w.mean() == pytest.approx(1.0)


@pytest.fixture
def toy():
    texts = ["they are wonderful neighbors"] * 20 + ["those people are vile and disgusting"] * 20
    df = pd.DataFrame(
        {
            "text": texts,
            "platform": ["A", "B"] * 20,
            "post_type": ["Post"] * 40,
        }
    )
    return df, np.array([0] * 20 + [1] * 20)


def test_models_share_interface_and_learn_toy_task(toy):
    df, y = toy
    assert np.allclose(TrivialModel().fit(df, y).score(df), 0.5)
    meta = MetadataModel().fit(df, y).score(df)
    assert np.allclose(meta, meta[0], atol=0.05)  # platform carries no signal here
    lex = LexiconModel(["vile"]).fit(df, y).score(df)
    assert (lex[y == 1] == 1).all() and (lex[y == 0] == 0).all()
    tfidf = TfidfLogReg(C=1.0, min_df=1).fit(df, y)
    s = tfidf.score(df)
    assert s[y == 1].min() > s[y == 0].max()
    assert len(tfidf.top_features(3)["positive"]) == 3

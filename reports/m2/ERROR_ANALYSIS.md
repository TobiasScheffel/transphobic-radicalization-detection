# M2 error analysis (manual)

**Model:** TF-IDF + LogReg, grouped random split, test set.
**Items reviewed:** the 25 non-transphobic items with the highest scores (false positives) and the 25 transphobic items with the lowest scores (false negatives). The candidates are produced by `make evaluate` (`data/analysis/m2_error_candidates.csv`, git-ignored because it contains post text).

**Method and limits.** One reviewer (the project's AI assistant) read each item and assigned one category. Categories are described in our own words; posts are not quoted. This is a qualitative check with a single annotator, so the counts are indicative, not measurements, and they are **not** reproduced by any `make` target.

## False positives (non-transphobic items scored as transphobic)

| Category | Count | Description |
|---|---|---|
| Neutral or supportive mention of trans topics | 8 | News headlines about trans athletes, a pageant winner or campus housing; pride hashtags; an educational explainer; supportive or condolence comments. The model reacts to topic words, not to hostility. Mostly Truth Social. |
| Off-topic text with shared vocabulary | 7 | Posts about religion in schools, political violence, the entertainment industry or TV schedules that share words such as "indoctrination" or political terms with transphobic posts. |
| Criticism of anti-trans actors (counter-speech) | 3 | Posts criticizing politicians or "TERFs" for anti-trans rhetoric. Quoting or naming the rhetoric pulls the score up. |
| Feminist or gender-theory discussion | 3 | Abstract discussion of gender roles or feminism without hostility towards trans people. |
| Plausibly transphobic, label questionable | 3 | Content that rejects trans people's inclusion or mocks "transgenderism" but is labeled not transphobic. Candidates for label review. |
| Hostile but target unclear | 1 | An insult in an argument where it is unclear who is targeted. |

## False negatives (transphobic items scored as not transphobic)

| Category | Count | Description |
|---|---|---|
| No visible anti-trans content in the item itself | 11 | Everyday posts from gender-critical Tumblr spaces (art, books, fandom, greetings) or unrelated political posts. The label likely reflects the source community or thread context, not the item's own text. |
| Implicit hostility or dog whistles | 7 | Rhetorical questions defending anti-trans public figures, calls to separate "LGB" from "TQ+", or mocking reactions to positive news about trans people, without explicit slurs. |
| Coded in-group vocabulary | 2 | Abbreviations used in gender-critical spaces to misgender trans people, which are rare in the training data. |
| Insults directed at a trans creator | 2 | YouTube comments mocking a creator's body or transition. |
| Detransition or medical-risk framing | 2 | Personal or "concern" narratives that frame transition care as harmful. |
| Explicit slur missed | 1 | A slur inside a community description; the token is too rare in training to carry weight (the curated lexicon matches it). |

## What this suggests for later milestones

- **Label granularity (M6).** 11 of 25 false negatives and 3 of 25 false positives look like label questions rather than model errors. Some TIDEs labels appear to describe the source community or conversation rather than the single item. This is a concrete target for confident learning and for re-annotating a small sample.
- **Topic vs. hostility (M3/M4).** Many false positives are about trans topics without being hostile. Models that read context (fine-tuned transformers, instruction-following classifiers with a written policy) should separate *mentioning* trans people from *attacking* them better than bag-of-n-grams.
- **Implicit and coded hate (M4/M5).** Dog whistles and in-group abbreviations need either context or explicit knowledge; a written policy with definitions (M4) and retrieval of similar labeled examples (M5) target exactly this.
- **Counter-speech.** Criticism of anti-trans rhetoric is flagged because it repeats that rhetoric. Over-enforcing on counter-speech is a known harm to the communities being protected.

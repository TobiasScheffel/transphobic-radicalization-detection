# Data

No data is committed to this repository. `scripts/download_data.py` (added in M1) downloads each dataset, pins the revision and verifies a SHA-256 checksum.

Only datasets published in 2025 or later are used (see decision D-004 in `docs/decisions.md`). Each entry states where every fact comes from. "Measured" means computed by us on the downloaded file; it will be reproduced by `make data` in M1.

---

## 1. TIDEs — primary dataset

| Field | Value | Source |
|---|---|---|
| Full name | Transphobia Identification in Digital Environments | Lameiro et al. (2025) |
| Content | Trans-related social media posts and comments, labeled *Transphobic* / *Not Transphobic* by trans and nonbinary annotators | Lameiro (n.d.); Lameiro et al. (2025) |
| Host | Hugging Face `falseiftrue/tides`, file `tides.csv` | dataset page |
| Revision | `9d0a12c277473ffd6648b38533cc97130ae899f7` (last modified 2025-07-19) | Hugging Face API |
| File size | 1,238,710 bytes | measured |
| SHA-256 | `4be9693e96633775e32f82cf361642a484d3c0e2ce1409b497117b23e78ab870` | measured |
| Rows × columns | 3,509 × 6 (`id`, `body`, `label`, `from`, `type`, `source`) | measured |
| Labels | Not Transphobic 2,010 (57.3%), Transphobic 1,499 (42.7%) | measured |
| Platforms | Truth Social 974, Reddit 932, Tumblr 876, YouTube 727 | measured |
| Post types | Post 2,170, Video Comment 727, Comment 612 | measured |
| Terms of use | "Feel free to use it for your own academic or non-academic projects." No formal license is stated, and redistribution is not addressed, so we do not redistribute. | Lameiro (n.d.) |

**Known issues (measured in M1; full numbers in [`reports/m1/REPORT.md`](../reports/m1/REPORT.md), reproduced by `make audit`).**
- **Label strongly depends on platform.** Share labeled transphobic: Truth Social 86.1% (839 / 974), Tumblr 53.2% (466 / 876), YouTube 18.6% (135 / 727), Reddit 6.3% (59 / 932). Without reading any text, a logistic regression on the platform alone reaches ROC-AUC 0.854 and PR-AUC 0.779 (grouped 5-fold CV; positive rate 0.427). Any text model must be compared against this, and in-distribution scores partly reflect platform recognition. This is why we use leave-one-platform-out evaluation and keep metadata out of the features.
- **Post type is mostly a platform proxy.** All 727 *Video Comment* items come from YouTube. Post type alone reaches ROC-AUC 0.723.
- **Community field reveals the label.** `from` holds the community or channel (e.g. subreddits and Tumblr tags); some names are tied to one side of the debate. Alone it reaches ROC-AUC 0.872 (Cramér's V 0.677), so it is never used as a feature. It has 5 missing values.
- **Text length carries little signal.** Length alone reaches ROC-AUC 0.543; medians are 31 words (transphobic) and 28 words (not transphobic).
- **Duplicates.** After normalization there are 21 exact duplicate pairs; with near-duplicates (character n-gram cosine ≥ 0.8) there are 59 clusters covering 161 items, mostly the same news headline reposted on Truth Social. No cluster spans two platforms.
- **Label noise is visible.** 8 of the 59 duplicate clusters contain items with different labels, i.e. (near-)identical texts were labeled differently.
- **Small dataset.** 3,509 items means wide confidence intervals, especially per platform.

---

## 2. Counter — graded radicalization track (optional, access on request)

| Field | Value | Source |
|---|---|---|
| Content | Pseudonymized posts from forums, Telegram, social media and other sources, in English, French and Arabic, covering far-right and jihadist ideologies | Riabi et al. (2025) |
| Annotations | Ordinal radicalization level, call for action, ideology and sub-ideologies, keywords, named entities | Riabi et al. (2025); column names verified on the public example files |
| Host | Inria GitLab `ariabi/counter-dataset-public` (examples only: 5 posts per language) | repository |
| Access | Full dataset via a request form, signed and emailed as a PDF to the maintainer | repository README |
| License | CC BY-NC-SA 4.0 | badge in the repository README (the badge image shows 3.0 but links to 4.0; Inria's 2024 activity report says CC BY 4.0 — we follow the README, the primary source, and use the stricter terms) |
| Size | Not verified yet | to measure after access |

**Use.** Only non-commercial, no redistribution, cite both papers listed in the README. The pipeline must run without this dataset.

---

## 3. HateDay — realistic-prevalence check (optional, gated)

| Field | Value | Source |
|---|---|---|
| Content | Random sample of tweets posted on 21 September 2022 in eight languages and four English-speaking countries; labels hateful / offensive / neutral, target group for hateful tweets | Tonneau et al. (2025) |
| Version 2 (Nov 2025) | 540K annotated tweets; adds violent vs non-violent hate; random sample (30K per language/country) plus an engagement-weighted sample (15K) | dataset card |
| Host | Hugging Face `manueltonneau/hateday` (gated) | dataset page |
| Terms | Access form (name, institution, country, email, intended use) and two confirmations: no sharing of the dataset, and no use that harms human subjects. No license is stated. | dataset page |
| Prevalence | Hate is about 0.7% of posts on average | Tonneau et al. (2025), via search summaries; to verify |

---

## 4. HurtLex — lexicon for the keyword baseline (M2)

| Field | Value | Source |
|---|---|---|
| Content | Multilingual lexicon of offensive, aggressive and hateful words in 17 categories; English v1.2 has 8,228 lemmas (3,360 at the *conservative* level, which we use) | repository README; measured |
| Host | GitHub `valeriobasile/hurtlex`, file `lexica/EN/1.2/hurtlex_EN.tsv` | repository |
| SHA-256 | `a734820a63c87994781d182692e6dc7ec262c402016971a7fa31946ced0d470c` | measured |
| License | CC BY-NC-SA 4.0 | repository README |
| Use | Downloaded at run time by `make data`, never committed; keyword baseline only | — |

HurtLex is from 2018. The "2025 or later" rule applies to labeled datasets, not to lexicons used as baselines. It is a general lexicon and is not specific to anti-trans language (its *OM* category covers homosexuality, not gender identity).

---

## 5. Multimodal candidates for M8 (status checked 2026-11-19, none in use yet)

| Dataset | Content | Year | Access | License / terms | Status |
|---|---|---|---|---|---|
| MARSHAL | 1,054 short videos labeled *Anti-LGBT+* (482) or *Non-anti-LGBT+* (572) | 2026 | Kaggle `salik03/marshal-anti-lgbt-content-detection-dataset`; one CSV (SHA-256 `e01e469b…18ff96`, checked by the owner's upload) | **MIT** (Kaggle license field, checked by the owner) | **Links only**: platform link and media URL per video (Reddit 788, YouTube 221, 9gag 28, other 17), a short caption (median 26 characters), flags for transcript/audio/music; transcripts and media are not included. Contains **usernames**, which we never use or commit. Not trans-specific (anti-LGBT+ in general) |
| LT-EDI 2026 meme task | Memes labeled homophobic / transphobic / non-anti-LGBT in English, Hindi, Chinese (560 / 141 English train / test) | 2026 | Codabench competition 11335 | Not found | **Owner to check** on Codabench, or ask the organizers |
| PrideMM | 5,063 LGBTQ+-related memes labeled for hate, target, stance and humor | 2024 | Google Drive link in the MemeCLIP repository | Repository is MIT-licensed; no separate license for the images | Older than 2025; usable only as an explicit exception |
| HateClipSeg | 435 YouTube/BitChute videos, 11,714 segments, 5 offensive categories with target labels | 2025 | GitHub (annotations and video IDs only; videos must be fetched from the platforms) | CC BY-NC-ND 4.0 per the paper; no LICENSE file in the repository | General hate, not trans-specific; fetching videos raises platform-terms questions |
| SynHate | 134K+ synthetic (deepfake) audio clips built from MuTox and ADIMA | 2025 | iab-rubric.org resources page (unreachable from the cloud environment) | Not found | Synthetic audio, not trans-specific |
| MuTox | Audio utterances with toxicity labels, 21 languages | 2024 | Meta `seamless_communication` repository | Code and model MIT per the repository; the paper page lists CC BY-SA 4.0 | Older than 2025; general toxicity |

None of them is both recent, trans-specific, clearly licensed and reachable from the project environment. For M8, MARSHAL supports a cheap **caption-only transfer test** (do text models trained on TIDEs work on short video captions about LGBT+ topics?). Full multimodal use would require downloading videos from Reddit and YouTube, which raises platform-terms and link-rot issues, so it is not planned. Kaggle cannot be reached from the cloud environment, so the MARSHAL CSV has to be provided manually and is verified by its checksum.

---

## Datasets considered and not used

| Dataset | Reason |
|---|---|
| EMSCAD / Real or Fake Job Postings (2017) | Original project idea; too old and not related to the new focus. |
| Measuring Hate Speech (UC Berkeley D-Lab, 2020) | Strong design (continuous severity, annotator-level labels) but older than 2025. |
| LT-EDI 2026 homophobia / transphobia memes | Recent, but image-based, small (560 / 141 English train / test memes), registration-based, and no license found. |
| Bluesky transphobia set on Hugging Face (2025) | 1,034 human posts, no license, no documentation of how labels were made, partly LLM-generated. |

---

## References

Lameiro, F. (n.d.). *TIDEs: Transphobia identification in digital environments*. Retrieved November 19, 2026, from https://francescalameiro.com/tides/

Lameiro, F., Dunagan, L., Card, D., Gilbert, E., & Haimson, O. (2025). TIDEs: A transgender and nonbinary community-labeled dataset and model for transphobia identification in digital environments. In *Proceedings of the 2025 ACM Conference on Fairness, Accountability, and Transparency (FAccT '25)*. ACM. https://doi.org/10.1145/3715275.3732095

HateClipSeg: A segment-level annotated dataset for fine-grained hate video detection. (2025). arXiv. https://arxiv.org/abs/2508.01712

MARSHAL: Multimodal analysis and recognition of social media hate against LGBTQ+. (2026). In *Intelligent Human Computer Interaction (IHCI 2025)*. Springer. https://doi.org/10.1007/978-3-032-26352-0_18

Ponnusamy, K. K., et al. (2026). Overview of the multimodal homophobia and transphobia meme classification shared task. In *Proceedings of the Sixth Workshop on Language Technology for Equality, Diversity, Inclusion*. Association for Computational Linguistics. https://aclanthology.org/2026.ltedi-1.13/

Shah, S. B., et al. (2024). MemeCLIP: Leveraging CLIP representations for multimodal meme classification. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*. Association for Computational Linguistics. https://aclanthology.org/2024.emnlp-main.959

Riabi, A., Mouilleron, V., Mahamdi, M., Antoun, W., & Seddah, D. (2025). Beyond dataset creation: Critical view of annotation variation and bias probing of a dataset for online radical content detection. In *Proceedings of the 31st International Conference on Computational Linguistics* (pp. 8640–8663). Association for Computational Linguistics. https://aclanthology.org/2025.coling-main.578/

Riabi, A., Mouilleron, V., Mahamdi, M., Antoun, W., & Seddah, D. (n.d.). *Counter DataSet Public* [Data set repository]. Inria GitLab. Retrieved November 19, 2026, from https://gitlab.inria.fr/ariabi/counter-dataset-public

Tonneau, M., et al. (2025). HateDay: Insights from a global hate speech dataset representative of a day on Twitter. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 2297–2321). Association for Computational Linguistics. https://aclanthology.org/2025.acl-long.115

Bassignana, E., Basile, V., & Patti, V. (2018). Hurtlex: A multilingual lexicon of words to hurt. In *Proceedings of the Fifth Italian Conference on Computational Linguistics (CLiC-it 2018)*.

Tonneau, M. (2025). *HateDay* [Data set]. Hugging Face. https://huggingface.co/datasets/manueltonneau/hateday

TIDEs [Data set]. (2025). Hugging Face. https://huggingface.co/datasets/falseiftrue/tides

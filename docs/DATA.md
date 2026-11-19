# Data

No data is committed to this repository. `scripts/download_data.py` (added in M1) downloads each dataset and verifies a SHA-256 checksum.

> **Status (M0):** The facts below come from web research and have **not** yet been checked against the downloaded files. M1 will replace them with counts, file sizes and checksums measured on the actual downloads.

## Primary dataset: EMSCAD / "Real / Fake Job Posting Prediction"

| Field | Value | Verification |
|---|---|---|
| Origin | Employment Scam Aegean Dataset (EMSCAD), University of the Aegean; job ads from the Workable platform, 2012–2014 (Vidros et al., 2017) | from paper references; paper not yet read in full |
| Distribution used | Kaggle mirror by Shivam Bansal (Bansal, n.d.) | — |
| License (Kaggle page) | CC0: Public Domain | reported by search results; to check on the page |
| Size | 17,880 rows × 18 columns; 866 labelled fraudulent | secondary sources only; to measure in M1 |
| File | `fake_job_postings.csv` | to measure size and SHA-256 in M1 |

**Known issues (to audit in M1).**
- The Kaggle CC0 label applies to a re-upload; the terms of the original EMSCAD release have not yet been checked.
- Several fields are often empty (e.g. salary, department). Missingness may correlate with the label and must be audited for leakage.
- Postings may contain duplicates and near-duplicates from the same company.

## Optional dataset: Measuring Hate Speech (label-noise milestone only)

| Field | Value | Verification |
|---|---|---|
| Publisher | UC Berkeley D-Lab, on Hugging Face | dataset card |
| License | CC BY 4.0 | dataset card metadata (via search results) |
| Size | 135,556 rows: 39,565 comments × annotators (7,912 annotators) | dataset card (via search results) |
| File | `measuring-hate-speech.parquet`, 14.1 MB | Hugging Face file page (via search results) |

Used only in M5 to study annotator disagreement. CC BY 4.0 requires attribution.

## References

Bansal, S. (n.d.). *Real / Fake Job Posting Prediction* [Data set]. Kaggle. https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

Kennedy, C. J., et al. (2020). arXiv:2009.10277 [Paper accompanying the Measuring Hate Speech dataset; full reference to be completed in M5]. https://arxiv.org/abs/2009.10277

UC Berkeley D-Lab. (n.d.). *measuring-hate-speech* [Data set]. Hugging Face. https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech

Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset. *Future Internet, 9*(1), 6. https://doi.org/10.3390/fi9010006

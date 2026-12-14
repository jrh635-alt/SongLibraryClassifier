# Canonical final evaluation

Use this specification for the final report, presentation, and any discussion
of headline performance. It is the evaluation rendered in
`presentation/index.html` on December 14, 2026.

## Task

Predict **exclusive library membership** (Jack-only or Sinclair-only) from a
recording's audio. This is not a prediction of whether an arbitrary listener
will enjoy a song. Shared recordings are excluded from classification.

## Frozen dataset and protocol

- Start with 1,914 recordings with MERT embeddings from matched iTunes
  previews; 10 are shared recordings.
- Exclude the 10 shared recordings, 65 exclusive recordings without complete
  Spotify feature vectors, and two additional recordings without Layer 6
  embeddings.
- The resulting matched evaluation set has **1,837 recordings**: 1,121
  Jack-only and 716 Sinclair-only.
- Fit separate standardized logistic-regression probes for Spotify and MERT
  features.
- Evaluate both probes using the same five shuffled folds, grouped by artist
  credit. This reduces artist leakage but does not ensure that every primary
  artist occurs in only one fold.
- Report metrics over the pooled held-out predictions. Balanced accuracy is
  the primary metric because the libraries differ in size.

## Headline representation comparison

| Representation | Balanced accuracy | ROC-AUC | Jack recall | Sinclair recall |
| --- | ---: | ---: | ---: | ---: |
| 12 Spotify audio features | 64.7% | 0.712 | 81.8% | 47.6% |
| Full-preview MERT Layer 6 | 88.0% | 0.948 | 90.1% | 85.9% |

The appropriate claim is that MERT is more discriminative for this specific
matched dataset and linear probe. Do not generalize this result to music
understanding or recommendation generally.

## MERT sensitivity analysis

| Representation setting | Balanced accuracy |
| --- | ---: |
| Layer 3, full preview | 86.2% |
| Layer 6, full preview | 88.0% |
| Layer 9, full preview | 87.2% |
| Layer 12, full preview | 85.9% |
| Layer 12, six 5-second clips | 83.6% |

Layer 6 is the selected representation for the main comparison and interactive
error analysis. The sensitivity analysis is exploratory; it was used to select
the reported layer and is not an independent confirmation set.

## Layer-6 to Layer-12 prediction transitions

On the same 1,837 held-out tracks: 1,483 remain correct, 108 remain incorrect,
142 change from correct to incorrect, and 104 change from incorrect to correct.

## Provenance and repository note

The above values are embedded as presentation data in `presentation/index.html`
(`evaluation-data` and `mert-variety-data`). The CSVs presently stored in
`analysis/logistic_results.csv` and `analysis/mert_comparison_results.csv` are
from later, broader 2,104-track and 2,102-track reruns. They are useful
exploratory artifacts but **must not be cited as final-paper results** unless
the paper, slides, and all derived figures are deliberately updated together.

For reproducible reporting, preserve this file and the presentation together
with the submitted report. A byte-for-byte rerun of this frozen 1,837-track
evaluation additionally requires the exact earlier embedding/preview snapshot
and fold assignments; those raw artifacts are not currently checked into this
repository.

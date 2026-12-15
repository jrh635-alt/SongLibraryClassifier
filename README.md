# Song Library Classifier

The [final report](report/final_report_draft.pdf) compares Spotify audio features with full-preview MERT Layer 6 embeddings on **1,837 matched recordings**. The two logistic regressions use the same five folds grouped by listed artist credit. MERT reaches **88.0% balanced accuracy and 0.948 ROC-AUC**, compared with **64.7% and 0.712** for Spotify. See the [canonical evaluation specification](analysis/CANONICAL_EVALUATION.md) for the dataset filters, metrics, and reproducibility limits.

## Catalog and broader embedding archive

- `jacksfulllibrary.csv` and `sinclairsfulllibrary.csv`: original library exports.
- `combined_music_library.csv`: recording-level catalog joined by exact ISRC and labeled `Jack`, `Sinclair`, or `Shared`.
- `embeddings/song_embeddings.npz`: archived final-layer MERT embeddings from the broader generation run. The archive contains `isrc` and a `(2183, 768)` float32 embedding matrix.
- `embeddings/song_embedding_manifest.csv`: row-level embedding status and iTunes match metadata for all 2,383 catalog records.

The combined catalog has 11 exact-ISRC shared recordings. Embeddings were created for 2,183 recordings; 200 could not be embedded because the public iTunes search did not yield a confident preview match. This current archive supports exploration and later reruns; it is not, by itself, the frozen input snapshot for the final paper evaluation.

## Regenerating the broader embedding archive

Create a Python environment, install the requirements, then run:

```bash
python generate_embeddings.py
```

The script reads `combined_music_library.csv`, searches the public iTunes Search API for a 30-second preview, decodes audio at 24 kHz, and mean-pools the final hidden states of [`m-a-p/MERT-v1-95M`](https://huggingface.co/m-a-p/MERT-v1-95M). It requires internet access to retrieve iTunes previews and download the pretrained MERT model on first run.

The generator creates resumable intermediate vectors and attempt logs inside `embeddings/` while it runs. Those files are ignored by Git; the archive and manifest record the outputs of that generation run.

## Exploratory D3 visualizations

All project visualizations are rendered with D3.js and are available as self-contained HTML files in `visuals/`:

- `music-embedding-pca.html` and `music-embedding-umap.html`: two-dimensional views of the embedding space.
- `pc-pair-explorer.html`: interactive selection of any two of the first 20 principal components.
- `pc-library-separation.html`: distributions and separation scores for the first 20 principal components.
- `taste-cluster-map.html`: interactive four-cluster UMAP views for each listener.

Regenerate the visualizations with:

```bash
python build_pca_visual.py
python build_pca_visual.py --umap
python build_pc_explorer.py
python build_pc_distributions.py
python build_taste_clusters.py
```

## Repository policy and reproducibility

No audio previews are stored in this repository. The source catalog IDs, embedding archive, manifest, and generation scripts are retained so the project can be inspected and its exploratory analyses can be reproduced. The canonical paper protocol, counts, folds, and headline metrics are preserved in [`analysis/CANONICAL_EVALUATION.md`](analysis/CANONICAL_EVALUATION.md). A byte-for-byte rerun of that 1,837-recording evaluation additionally requires the earlier Layer 6 embedding/preview snapshot and fold assignments, which are not currently checked in.

## Interactive explorer and GitHub Pages

`docs/` is a static GitHub Pages site built from the canonical 1,837-recording
UMAP map. It supports selecting any track to inspect its library membership,
Spotify descriptors, five nearest neighbors in the original MERT embedding
space, and an available iTunes preview. The per-track prediction panel is
explicitly labeled as a later 2,104-track exploratory rerun; it must not be
used to replace the canonical paper metrics.

Regenerate the static site after changing the source data with:

```sh
python tools/build_explorer_site.py
```

To publish, push the repository and set GitHub Pages to deploy from the
`main` branch's `/docs` folder. The site will then be served at the repository's
GitHub Pages URL and can be linked from the paper.

## Final analysis and presentation visuals

### Canonical final-report evaluation

The final report and presentation use the **1,837-track evaluation specified in
[`analysis/CANONICAL_EVALUATION.md`](analysis/CANONICAL_EVALUATION.md)**. This
is the analysis embedded in `presentation/index.html`: five shuffled folds
grouped by artist credit, identical folds for the Spotify and MERT logistic
regressions, and full-preview Layer 6 MERT as the headline representation.

Open the [final presentation](presentation/index.html) in a browser for the 1,837-track Layer 6 UMAP, nine Spotify feature overlays, and three held-out cases. The two-cluster summaries use final-layer MERT embeddings as a separate descriptive view.

### Broader exploratory reruns

The exact Layer 6 input snapshot and track-level fold assignments needed to reproduce the frozen predictions are not included in the repository. The CSVs described below were produced by later, broader reruns (2,104 tracks
for the baseline comparison and 2,102 for the sensitivity comparison). Keep
them as exploratory/reproducibility artifacts, but do not mix their metrics or
counts into the final report unless the slide deck and report are both updated.

- [Slide-ready PNGs](visuals/slides/) include the UMAP library map, evaluation diagram, baseline and sensitivity comparisons, an error case, and feature alignment.
- [Baseline metrics](analysis/logistic_results.csv) and [predictions](analysis/logistic_held_out_predictions.csv) compare Spotify audio features and final-layer MERT embeddings on the same 2,104 tracks across five primary-artist-held-out folds. These are later exploratory reruns, not the canonical final-report values.
- [MERT sensitivity metrics](analysis/mert_comparison_results.csv) and [predictions](analysis/mert_comparison_predictions.csv) compare layers 3, 6, 9, and 12, plus windows pooled at layer 12. All five variants use the same 2,102 tracks and the original fold assignments. Two previews were unavailable during this run.
- [Feature alignment](analysis/spotify_mert_feature_alignment.csv) measures Spearman correlation between Spotify energy or tempo and held-out MERT decision scores.

To rerun the broader exploratory analysis, install the project requirements plus pandas, SciPy, and Matplotlib. Run these commands from the repo root:

```sh
python analysis/rerun_logistic.py .
python compare_mert.py analysis/logistic_held_out_predictions.csv --cache embeddings/mert_variants
python analysis/plot_evaluation.py analysis/logistic_results.csv --format png
python analysis/plot_evaluation.py analysis/mert_comparison_results.csv --format png
python analysis/plot_feature_alignment.py
python analysis/build_umap_demo.py .
```

The MERT comparison retrieves the previews identified in the manifest and checkpoints the derived vectors. It can take several hours on CPU. Re-run the same command to resume. The demo builder generates a copy in `analysis/` and uses the D3 CDN by default. The committed copy under `visuals/` bundles D3.

## Class presentation

Open [presentation/index.html](presentation/index.html) in a browser to present the editable HTML deck. Use the arrow keys or the slide menu to navigate. The figures and interactive UMAP are rendered directly inside the standalone HTML file. Song previews stream from iTunes and require internet access. Open the `presentation/` folder in VS Code to edit the deck.

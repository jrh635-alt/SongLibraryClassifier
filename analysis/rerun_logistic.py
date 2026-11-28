"""Compare Spotify and MERT logistic regression on identical held-out artists."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "time_signature",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Path to the repository checkout")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    catalog = pd.read_csv(args.repo / "combined_music_library.csv")
    with np.load(args.repo / "embeddings/song_embeddings.npz") as archive:
        vectors = archive["embeddings"]
        index = pd.DataFrame({"isrc": archive["isrc"], "vector_row": np.arange(len(vectors))})

    matched = catalog.merge(index, on="isrc", validate="one_to_one")
    matched = matched.loc[matched.library_label.isin(["Jack", "Sinclair"])]
    matched = matched.dropna(subset=[*FEATURES, "artist_name"]).reset_index(drop=True)
    target = matched.library_label.eq("Jack").to_numpy(dtype=int)
    artists = matched.artist_name.str.split(",").str[0].str.strip().str.casefold()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(splitter.split(matched, target, groups=artists))
    predictions = matched[["isrc", "track_name", "artist_name", "library_label", *FEATURES]].copy()
    predictions["artist_group"] = artists
    for fold, (train, test) in enumerate(folds, start=1):
        assert set(artists.iloc[train]).isdisjoint(artists.iloc[test])
        predictions.loc[test, "fold"] = fold
    predictions["fold"] = predictions["fold"].astype(int)

    inputs = {
        "spotify": matched[FEATURES].to_numpy(),
        "mert": vectors[matched.vector_row.to_numpy()],
    }
    metrics = []
    for name, features in inputs.items():
        probabilities = np.full(len(target), np.nan)
        for train, test in folds:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            model.fit(features[train], target[train])
            probabilities[test] = model.predict_proba(features[test])[:, 1]
        assert np.isfinite(probabilities).all()
        labels = (probabilities > 0.5).astype(int)
        predictions[f"{name}_jack_probability"] = probabilities
        predictions[f"{name}_prediction"] = np.where(labels, "Jack", "Sinclair")
        metrics.append({
            "model": name, "songs": len(target),
            "accuracy": accuracy_score(target, labels),
            "balanced_accuracy": balanced_accuracy_score(target, labels),
            "roc_auc": roc_auc_score(target, probabilities),
        })

    args.output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(metrics)
    results.to_csv(args.output / "logistic_results.csv", index=False)
    predictions.to_csv(args.output / "logistic_held_out_predictions.csv", index=False)
    print(f"{len(target)} songs, {artists.nunique()} artist groups")
    print(matched.library_label.value_counts().to_string())
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

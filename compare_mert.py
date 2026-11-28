"""Compare MERT layers and preview pooling on the existing held-out folds."""
import argparse
from pathlib import Path
import subprocess
import time
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
LAYERS = (3, 6, 9, 12)
VARIANTS = [f"layer_{layer}" for layer in LAYERS] + ["six_windows"]


def collect(rows, cache, limit, device, cooldown=0, thermal_probe=None):
    import requests
    import torch
    from song_embedding import SAMPLE_RATE, download_preview, load_audio_from_bytes, load_model

    def check_temperature():
        if thermal_probe is not None:
            state = subprocess.check_output([thermal_probe], text=True, timeout=5).strip()
            if state != "0":
                raise SystemExit(f"Paused before the next track (thermal state {state}).")

    cache.mkdir(parents=True, exist_ok=True)
    check_temperature()
    extractor, model = load_model()
    model.to(device)
    manifest = pd.read_csv(ROOT / "embeddings/song_embedding_manifest.csv",
                           dtype={"itunes_track_id": str}).set_index("isrc")
    attempts = 0
    for isrc in rows.index:
        path = cache / f"{isrc}.npz"
        if path.exists():
            continue
        if limit is not None and attempts >= limit:
            break
        check_temperature()
        attempts += 1
        try:
            track_id = manifest.at[isrc, "itunes_track_id"]
            response = requests.get("https://itunes.apple.com/lookup",
                                    params={"id": track_id, "country": "US"}, timeout=20)
            response.raise_for_status()
            preview = next(row["previewUrl"] for row in response.json()["results"]
                           if str(row.get("trackId")) == track_id and row.get("previewUrl"))
            audio, _ = load_audio_from_bytes(download_preview(preview))
            samples = SAMPLE_RATE * 30
            if len(audio) < samples - SAMPLE_RATE // 2:
                raise ValueError(f"Preview is only {len(audio) / SAMPLE_RATE:.2f} seconds")
            # Pad sub-half-second codec or preview timing differences.
            audio = np.pad(audio[:samples], (0, max(0, samples - len(audio))))
            full = extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            windows = extractor(list(audio.reshape(6, -1)), sampling_rate=SAMPLE_RATE,
                                return_tensors="pt")
            with torch.inference_mode():
                states = model(**full.to(device), output_hidden_states=True).hidden_states
                vectors = {f"layer_{layer}": states[layer].mean(1)[0].cpu().numpy()
                           for layer in LAYERS[:-1]}
                vectors["layer_12"] = states[-1].mean(1)[0].cpu().numpy()
                del states
                hidden = model(**windows.to(device)).last_hidden_state
                vectors["six_windows"] = hidden.mean(dim=(0, 1)).cpu().numpy()
            if not all(np.isfinite(value).all() for value in vectors.values()):
                raise ValueError("Non-finite embedding")
            with NamedTemporaryFile(dir=cache, prefix=f".{isrc}-", delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    np.savez_compressed(handle, **vectors)
                    handle.flush()
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            print(f"{isrc}: saved ({attempts} attempted)", flush=True)
        except (requests.RequestException, StopIteration, ValueError, OSError) as exc:
            with (cache / "preview_failures.tsv").open("a") as report:
                print(isrc, type(exc).__name__, str(exc), sep="\t", file=report)
            print(f"{isrc}: skipped ({type(exc).__name__})", flush=True)
        if cooldown:
            time.sleep(cooldown)


def evaluate(rows, cache, output):
    matched = rows.loc[[isrc for isrc in rows.index if (cache / f"{isrc}.npz").exists()]]
    if matched.empty:
        print("No comparison embeddings available.")
        return
    folds = matched.fold.to_numpy()
    target = matched.library_label.eq("Jack").to_numpy()
    expected_folds = sorted(rows.fold.unique())
    if any(len(np.unique(target[folds == fold])) < 2 for fold in expected_folds):
        print(f"{len(matched)} tracks cached. Each original fold needs both labels before scoring.")
        return
    representations = {name: [] for name in VARIANTS}
    for isrc in matched.index:
        with np.load(cache / f"{isrc}.npz") as archive:
            for name in representations:
                representations[name].append(archive[name])
    for fold in expected_folds:
        train = matched.loc[matched.fold.ne(fold), "artist_group"]
        test = matched.loc[matched.fold.eq(fold), "artist_group"]
        if not set(train).isdisjoint(test):
            raise ValueError(f"Artist leakage in fold {fold}")
    results = []
    predictions = matched[["library_label", "fold"]].copy()
    for name, vectors in representations.items():
        features = np.stack(vectors)
        probability = np.empty(len(matched))
        for fold in expected_folds:
            test = folds == fold
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            model.fit(features[~test], target[~test])
            probability[test] = model.predict_proba(features[test])[:, 1]
        predicted = probability > 0.5
        predictions[f"{name}_jack_probability"] = probability
        results.append(dict(representation=name, songs=len(matched),
                            accuracy=accuracy_score(target, predicted),
                            balanced_accuracy=balanced_accuracy_score(target, predicted),
                            roc_auc=roc_auc_score(target, probability)))
    path = output / "mert_comparison_results.csv"
    results = pd.DataFrame(results)
    results.to_csv(path, index=False)
    predictions.to_csv(output / "mert_comparison_predictions.csv")
    print(f"Paired coverage: {len(matched):,}/{len(rows):,} tracks")
    print(results.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Maximum new preview attempts this run")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--cooldown", type=float, default=0, help="Idle seconds between tracks")
    parser.add_argument("--thermal-probe", type=Path, help="Executable that prints 0 when thermals are nominal")
    args = parser.parse_args()
    if args.cooldown < 0:
        parser.error("--cooldown must be nonnegative")
    rows = pd.read_csv(args.predictions).set_index("isrc", verify_integrity=True)
    if not args.evaluate_only:
        collect(rows, args.cache, args.limit, args.device, args.cooldown, args.thermal_probe)
    evaluate(rows, args.cache, args.predictions.parent)


if __name__ == "__main__":
    main()

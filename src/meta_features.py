"""Compute dataset meta-features and landmarkers from the training split only,
for the same splits as run_experiments.py, and record what computing them costs.

Output: results/meta_features.csv (one row per dataset and seed)
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from codecarbon import OfflineEmissionsTracker
from scipy.stats import entropy
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from run_experiments import RESULTS, TEST_SIZE, load_dataset, preprocessor

warnings.filterwarnings("ignore")

MAX_CORR_FEATURES = 50


def simple_features(X, y, categorical, prep):
    n_rows, n_features = X.shape
    n_cat = int(sum(categorical))
    counts = y.value_counts()
    numeric = X.loc[:, [not c for c in categorical]]
    if numeric.shape[1] > 1:
        corr = numeric.iloc[:, :MAX_CORR_FEATURES].corr().abs().to_numpy()
        mean_abs_corr = np.nanmean(corr[np.triu_indices_from(corr, k=1)])
    else:
        mean_abs_corr = 0.0
    return {
        "n_rows": n_rows,
        "log_rows": np.log10(n_rows),
        "n_features": n_features,
        "n_encoded_features": prep.fit_transform(X).shape[1],
        "cat_share": n_cat / n_features,
        "n_classes": len(counts),
        "imbalance_ratio": counts.min() / counts.max(),
        "class_entropy": entropy(counts) / np.log(len(counts)),
        "missing_share": float(X.isna().to_numpy().mean()),
        "mean_abs_corr": float(np.nan_to_num(mean_abs_corr)),
        "features_per_row": n_features / n_rows,
    }


def landmarkers(X, y, categorical, seed):
    """Cross-validated accuracy of two very cheap models on the training split."""
    scores = {}
    for name, model in [("lm_stump", DecisionTreeClassifier(max_depth=1, random_state=seed)),
                        ("lm_naive_bayes", GaussianNB())]:
        pipe = Pipeline([("prep", preprocessor(X, categorical)), ("model", model)])
        if name == "lm_naive_bayes":
            # GaussianNB needs a dense matrix
            pipe.steps[0][1].sparse_threshold = 0
        scores[name] = cross_val_score(pipe, X, y, cv=3, scoring="accuracy").mean()
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    datasets = pd.read_csv(RESULTS / "datasets.csv")
    tracker = OfflineEmissionsTracker(country_iso_code="TUR", save_to_file=False,
                                      log_level="error", measure_power_secs=1)
    tracker.start()
    rows = []
    for _, ds in datasets.iterrows():
        X, y, categorical = load_dataset(ds["tid"])
        for seed in args.seeds:
            X_tr, _, y_tr, _ = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)
            # Simple features and landmarkers are timed separately, so that a
            # meta-model that uses only the simple features is charged only for them.
            costs = {}
            feats = {}
            for part, compute in [
                ("simple", lambda: simple_features(X_tr, y_tr, categorical,
                                                   preprocessor(X_tr, categorical))),
                ("lm", lambda: landmarkers(X_tr, y_tr, categorical, seed)),
            ]:
                tracker.start_task(f"meta-{part}-{ds['tid']}-{seed}")
                cpu0, wall0 = time.process_time(), time.perf_counter()
                feats.update(compute())
                costs[f"{part}_wall_s"] = time.perf_counter() - wall0
                costs[f"{part}_cpu_s"] = time.process_time() - cpu0
                costs[f"{part}_energy_kwh"] = tracker.stop_task().energy_consumed
            rows.append({"tid": ds["tid"], "name": ds["name"], "seed": seed, **feats, **costs})
        print(f"{ds['name'][:30]:30s} done", flush=True)
    tracker.stop()
    out = RESULTS / "meta_features.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

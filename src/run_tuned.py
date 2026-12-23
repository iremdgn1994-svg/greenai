"""Sensitivity experiment: the same four candidates, each with an equal, small
tuning budget (3 configurations).

For every (dataset, model, seed) the configuration is chosen on a validation
split taken from the training split only, then refitted on the whole training
split. The measured time and energy cover the whole search plus the refit.
The test split is used once, for the final accuracy.

Output: results/runs_tuned.csv (appended; an interrupted run resumes).
"""
import time
import warnings

# run_experiments is imported first: it pins every library to one thread.
from run_experiments import (MODELS, RESULTS, TEST_SIZE, append_row, done_keys,
                             load_dataset, make_model, preprocessor)

import pandas as pd
from codecarbon import OfflineEmissionsTracker
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

SEEDS = [0, 1, 2, 3, 4]
VALIDATION_SIZE = 0.25
GRIDS = {
    "logreg": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "random_forest": [{"min_samples_leaf": 1}, {"min_samples_leaf": 3}, {"min_samples_leaf": 10}],
    "gradient_boosting": [{"num_leaves": 7}, {"num_leaves": 15}, {"num_leaves": 31}],
    "mlp": [{"hidden_layer_sizes": (32,)}, {"hidden_layer_sizes": (64,)},
            {"hidden_layer_sizes": (128,)}],
}


def tune_and_fit(name, seed, X, y, categorical):
    try:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=VALIDATION_SIZE, random_state=seed, stratify=y)
    except ValueError:  # a class with a single training example
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=VALIDATION_SIZE, random_state=seed)

    def pipeline(params):
        model = make_model(name, seed).set_params(**params)
        return Pipeline([("prep", preprocessor(X, categorical)), ("model", model)])

    scores = [accuracy_score(y_val, pipeline(p).fit(X_fit, y_fit).predict(X_val))
              for p in GRIDS[name]]
    best = GRIDS[name][scores.index(max(scores))]
    return pipeline(best).fit(X, y), best


def main():
    datasets = pd.read_csv(RESULTS / "datasets.csv")
    out = RESULTS / "runs_tuned.csv"
    done = done_keys(out)
    tracker = OfflineEmissionsTracker(country_iso_code="TUR", save_to_file=False,
                                      log_level="error", measure_power_secs=1)
    tracker.start()
    started = time.time()
    for _, ds in datasets.iterrows():
        X, y, categorical = load_dataset(ds["tid"])
        for seed in SEEDS:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)
            for name in MODELS:
                if (ds["tid"], name, seed) in done:
                    continue
                tracker.start_task(f"{ds['tid']}-{name}-{seed}")
                wall0 = time.perf_counter()
                pipe, best = tune_and_fit(name, seed, X_tr, y_tr, categorical)
                wall_s = time.perf_counter() - wall0
                emissions = tracker.stop_task()
                pred = pipe.predict(X_te)
                append_row(out, {
                    "tid": ds["tid"], "name": ds["name"], "model": name, "seed": seed,
                    "accuracy": accuracy_score(y_te, pred),
                    "macro_f1": f1_score(y_te, pred, average="macro"),
                    "train_wall_s": wall_s,
                    "energy_kwh": emissions.energy_consumed,
                    "chosen_params": str(best),
                })
        print(f"done {ds['name']} ({(time.time() - started) / 60:.1f} min)", flush=True)
    tracker.stop()
    print(f"Finished in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()

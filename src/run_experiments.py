"""Train every candidate model on every selected dataset and record
accuracy, training time, CPU time and estimated training energy.

Usage:
    python src/run_experiments.py --pilot            # 10 pilot datasets, 1 seed
    python src/run_experiments.py --seeds 0 1 2      # all datasets

Each run is appended to results/runs.csv as soon as it finishes, so an
interrupted experiment resumes where it stopped.
"""
import os

# One thread for every model, so that cost differences come from the
# models and not from how many cores each library happens to use.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from codecarbon import OfflineEmissionsTracker
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
openml.config.set_root_cache_directory(str(ROOT / "data" / "openml_cache"))

TEST_SIZE = 0.25


def make_model(name, seed):
    """Fixed configurations: the same small budget for every candidate."""
    if name == "logreg":
        return LogisticRegression(max_iter=1000)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed)
    if name == "gradient_boosting":
        return LGBMClassifier(n_estimators=200, n_jobs=1, random_state=seed, verbose=-1)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64,), max_iter=300,
                             early_stopping=True, random_state=seed)
    raise ValueError(name)


MODELS = ["logreg", "random_forest", "gradient_boosting", "mlp"]


def load_dataset(tid):
    task = openml.tasks.get_task(int(tid), download_splits=False)
    dataset = task.get_dataset()
    X, y, categorical, _ = dataset.get_data(target=task.target_name, dataset_format="dataframe")
    return X, y.astype(str), categorical


def preprocessor(X, categorical):
    cat_cols = [c for c, is_cat in zip(X.columns, categorical) if is_cat]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


def done_keys(path):
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(zip(df["tid"], df["model"], df["seed"]))


def append_row(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="only the 10 pilot datasets, seed 0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default="runs.csv")
    args = parser.parse_args()

    datasets = pd.read_csv(RESULTS / "datasets.csv")
    seeds = args.seeds
    if args.pilot:
        datasets = datasets[datasets["pilot"]]
        seeds = [0]

    out = RESULTS / args.out
    failures = RESULTS / "failures.csv"
    done = done_keys(out)

    tracker = OfflineEmissionsTracker(country_iso_code="TUR", save_to_file=False,
                                      log_level="error", measure_power_secs=1)
    tracker.start()
    started = time.time()

    for _, ds in datasets.iterrows():
        try:
            X, y, categorical = load_dataset(ds["tid"])
        except Exception:
            append_row(failures, {"tid": ds["tid"], "model": "load", "seed": -1,
                                  "error": traceback.format_exc(limit=1)})
            continue

        for seed in seeds:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)
            for name in MODELS:
                if (ds["tid"], name, seed) in done:
                    continue
                pipe = Pipeline([("prep", preprocessor(X, categorical)),
                                 ("model", make_model(name, seed))])
                try:
                    tracker.start_task(f"{ds['tid']}-{name}-{seed}")
                    cpu0, wall0 = time.process_time(), time.perf_counter()
                    pipe.fit(X_tr, y_tr)
                    cpu_s, wall_s = time.process_time() - cpu0, time.perf_counter() - wall0
                    emissions = tracker.stop_task()
                    pred = pipe.predict(X_te)
                except Exception:
                    try:
                        tracker.stop_task()
                    except Exception:
                        pass
                    append_row(failures, {"tid": ds["tid"], "model": name, "seed": seed,
                                          "error": traceback.format_exc(limit=1)})
                    continue

                row = {
                    "tid": ds["tid"], "name": ds["name"], "model": name, "seed": seed,
                    "accuracy": accuracy_score(y_te, pred),
                    "macro_f1": f1_score(y_te, pred, average="macro"),
                    "train_wall_s": wall_s, "train_cpu_s": cpu_s,
                    "energy_kwh": emissions.energy_consumed,
                    "n_train": len(X_tr), "n_test": len(X_te),
                }
                append_row(out, row)
                print(f"{ds['name'][:28]:28s} {name:18s} seed={seed} "
                      f"acc={row['accuracy']:.3f} time={wall_s:6.2f}s "
                      f"energy={row['energy_kwh'] * 3.6e6:8.1f} J", flush=True)

    tracker.stop()
    print(f"Finished in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()

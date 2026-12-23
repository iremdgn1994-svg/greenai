"""Select the datasets for the study from the OpenML-CC18 suite.

The filters are fixed here, before any model is run, so that the dataset
choice cannot be tuned to the results. Output: results/datasets.csv
"""
from pathlib import Path

import openml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
openml.config.set_root_cache_directory(str(ROOT / "data" / "openml_cache"))

SUITE_ID = 99            # OpenML-CC18
MAX_INSTANCES = 20_000   # keeps every training run short on a laptop
MAX_FEATURES = 200       # including the target column
MAX_CLASSES = 30
N_DATASETS = 30
N_EXTRA = 10             # added after the pilot showed runs are fast (40 in total)
N_PILOT = 10
SEED = 42


def main():
    suite = openml.study.get_suite(SUITE_ID)
    tasks = openml.tasks.list_tasks(task_id=suite.tasks, output_format="dataframe")
    print(f"OpenML-CC18: {len(tasks)} tasks")

    keep = tasks[
        (tasks["NumberOfInstances"] <= MAX_INSTANCES)
        & (tasks["NumberOfFeatures"] <= MAX_FEATURES)
        & (tasks["NumberOfClasses"] <= MAX_CLASSES)
    ].copy()
    print(f"After filters: {len(keep)} tasks")

    chosen = keep.sample(n=min(N_DATASETS, len(keep)), random_state=SEED)
    chosen["pilot"] = False
    chosen.loc[chosen.sample(n=N_PILOT, random_state=SEED).index, "pilot"] = True
    # The first 30 and the pilot stay exactly as before; the extra datasets
    # come from the filtered tasks that were not chosen.
    extra = keep.drop(chosen.index).sample(n=N_EXTRA, random_state=SEED)
    extra["pilot"] = False
    chosen = pd.concat([chosen, extra])

    cols = ["tid", "did", "name", "NumberOfInstances", "NumberOfFeatures",
            "NumberOfClasses", "NumberOfMissingValues", "NumberOfSymbolicFeatures", "pilot"]
    chosen = chosen[cols].sort_values("NumberOfInstances").reset_index(drop=True)
    out = ROOT / "results" / "datasets.csv"
    chosen.to_csv(out, index=False)
    print(chosen.to_string(index=False))
    print(f"Saved {len(chosen)} datasets ({int(chosen['pilot'].sum())} pilot) to {out}")


if __name__ == "__main__":
    main()

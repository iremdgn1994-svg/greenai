"""Train the meta-model and evaluate the learned selection rule.

Validation is leave-one-group-out: the three mfeat-* datasets describe the same
handwritten digits with different features, so they are one group and are held
out together. Every other dataset is its own group. Hyperparameters are tuned by
an inner GroupKFold on the remaining groups only.

Three runs are written to results/:
  *.csv        grouped validation, fixed model settings (main results)
  *_lodo.csv   leave-one-dataset-out validation (no grouping)
  *_tuned.csv  grouped validation, candidates with an equal tuning budget
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_experiments import MODELS, RESULTS

warnings.filterwarnings("ignore")

TOLERANCES_PP = [0.5, 1, 2, 5]
J_PER_KWH = 3.6e6
SIMPLE_FEATURES = ["log_rows", "n_features", "n_encoded_features", "cat_share", "n_classes",
                   "imbalance_ratio", "class_entropy", "missing_share", "mean_abs_corr",
                   "features_per_row"]
LANDMARKERS = ["lm_stump", "lm_naive_bayes"]
FEATURE_SETS = {"simple": SIMPLE_FEATURES, "full": SIMPLE_FEATURES + LANDMARKERS}
META_MODELS = {
    "ridge": (make_pipeline(StandardScaler(), Ridge()),
              {"ridge__alpha": [0.1, 1, 10, 100]}),
    "random_forest": (RandomForestRegressor(n_estimators=300, random_state=0),
                      {"min_samples_leaf": [1, 3, 5]}),
    # Ridge is linear: without model x feature terms it ranks the candidates
    # identically on every dataset. This variant adds those terms.
    "ridge_interactions": (make_pipeline(StandardScaler(), Ridge()),
                           {"ridge__alpha": [0.1, 1, 10, 100]}),
}


def load_tables(runs_file="runs.csv"):
    runs = pd.read_csv(RESULTS / runs_file)
    runs["energy_j"] = runs["energy_kwh"] * J_PER_KWH
    # Average the seeds: one row per (dataset, candidate model).
    perf = (runs.groupby(["tid", "name", "model"])
            .agg(accuracy=("accuracy", "mean"), energy_j=("energy_j", "mean"),
                 train_s=("train_wall_s", "mean"))
            .reset_index())
    perf["accuracy_pp"] = perf["accuracy"] * 100
    # Relative accuracy: what the rule needs is how candidates compare on the
    # same dataset, so the dataset's mean level is removed from the target.
    perf["rel_acc_pp"] = perf["accuracy_pp"] - perf.groupby("tid")["accuracy_pp"].transform("mean")
    perf["log_energy"] = np.log10(perf["energy_j"])

    meta = pd.read_csv(RESULTS / "meta_features.csv")
    meta["simple_cost_j"] = meta["simple_energy_kwh"] * J_PER_KWH
    meta["full_cost_j"] = (meta["simple_energy_kwh"] + meta["lm_energy_kwh"]) * J_PER_KWH
    meta["simple_cost_s"] = meta["simple_wall_s"]
    meta["full_cost_s"] = meta["simple_wall_s"] + meta["lm_wall_s"]
    meta = meta.drop(columns=["name", "seed"]).groupby("tid").mean().reset_index()

    data = perf.merge(meta, on="tid")
    for m in MODELS:
        data[f"is_{m}"] = (data["model"] == m).astype(int)
    for f in SIMPLE_FEATURES + LANDMARKERS:
        for m in MODELS:
            data[f"{f}__{m}"] = data[f] * data[f"is_{m}"]
    data["group"] = np.where(data["name"].str.startswith("mfeat-"), "mfeat",
                             data["tid"].astype(str))
    data["single"] = data["tid"].astype(str)
    return data


def fit_tuned(estimator, grid, X, y, groups):
    search = GridSearchCV(estimator, grid, cv=GroupKFold(n_splits=5),
                          scoring="neg_mean_absolute_error")
    search.fit(X, y, groups=groups)
    return search.best_estimator_


def lodo_predictions(data, group_col):
    """Held-out predictions for every meta-model and feature set."""
    model_cols = [f"is_{m}" for m in MODELS]
    out = []
    for held_out in data[group_col].unique():
        train, test = data[data[group_col] != held_out], data[data[group_col] == held_out]
        for fs_name, feats in FEATURE_SETS.items():
            for mm_name, (est, grid) in META_MODELS.items():
                cols = feats + model_cols
                if mm_name == "ridge_interactions":
                    cols = cols + [f"{f}__{m}" for f in feats for m in MODELS]
                pred = test[["tid", "name", "model"]].copy()
                pred["feature_set"], pred["meta_model"] = fs_name, mm_name
                for target in ["rel_acc_pp", "log_energy"]:
                    fitted = fit_tuned(est, grid, train[cols], train[target], train[group_col])
                    pred[f"pred_{target}"] = fitted.predict(test[cols])
                out.append(pred)
        print(f"held out {held_out}", flush=True)
    return pd.concat(out, ignore_index=True)


def model_mean_errors(data, group_col):
    """Reference for RQ1: ignore the dataset and predict each model's mean."""
    errs = []
    for held_out in data[group_col].unique():
        train, test = data[data[group_col] != held_out], data[data[group_col] == held_out]
        means = train.groupby("model")[["rel_acc_pp", "log_energy"]].mean()
        errs.append(np.abs(test[["rel_acc_pp", "log_energy"]].to_numpy()
                           - means.loc[test["model"]].to_numpy()))
    return np.concatenate(errs).mean(axis=0)


def cheapest_within(acc, energy, tol):
    """Index of the cheapest candidate within tol of the best accuracy."""
    ok = acc >= acc.max() - tol
    return energy.where(ok).idxmin()


def evaluate(data, preds, group_col):
    rows = []
    tids = data["tid"].unique()
    for tol in TOLERANCES_PP:
        for tid in tids:
            ds = data[data["tid"] == tid].set_index("model")
            train = data[data[group_col] != ds[group_col].iloc[0]]
            best_acc = ds["accuracy_pp"].max()
            gb_energy, gb_time = ds.loc["gradient_boosting", ["energy_j", "train_s"]]

            def record(rule, chosen, extra_j=0.0, extra_s=0.0):
                acc = ds.loc[chosen, "accuracy_pp"]
                rows.append({
                    "tolerance_pp": tol, "tid": tid, "group": ds["group"].iloc[0], "name": ds["name"].iloc[0], "rule": rule,
                    "chosen": chosen, "loss_pp": best_acc - acc, "met": best_acc - acc <= tol,
                    "energy_j": ds.loc[chosen, "energy_j"] + extra_j,
                    "time_s": ds.loc[chosen, "train_s"] + extra_s,
                    "gb_energy_j": gb_energy, "gb_time_s": gb_time,
                })

            # Learned rules: every meta-model and feature set.
            p = preds[preds["tid"] == tid]
            for (fs, mm), g in p.groupby(["feature_set", "meta_model"]):
                g = g.set_index("model")
                chosen = cheapest_within(g["pred_rel_acc_pp"], g["pred_log_energy"], tol)
                record(f"meta:{mm}:{fs}", chosen,
                       extra_j=ds[f"{fs}_cost_j"].iloc[0], extra_s=ds[f"{fs}_cost_s"].iloc[0])

            # Baselines.
            record("always_gradient_boosting", "gradient_boosting")
            record("always_cheapest(logreg)", "logreg")
            mean_loss = (train.assign(loss=train.groupby("tid")["accuracy_pp"].transform("max")
                                      - train["accuracy_pp"])
                         .groupby("model")["loss"].mean())
            record("best_fixed_on_train", mean_loss.idxmin())
            record("size_rule", size_rule(train, ds, tol))
            for m in MODELS:  # random choice = average over the candidates
                record("random", m)
            record("oracle", cheapest_within(ds["accuracy_pp"], ds["energy_j"], tol))
    return pd.DataFrame(rows)


def size_rule(train, ds, tol):
    """logreg below a row threshold, gradient boosting above it. The threshold
    is the one that meets the tolerance most often on the training datasets,
    cheapest first among ties."""
    best, best_key = None, None
    for t in sorted(train["n_rows"].unique()) + [np.inf]:
        met, energy = [], 0.0
        for _, g in train.groupby("tid"):
            g = g.set_index("model")
            m = "logreg" if g["n_rows"].iloc[0] < t else "gradient_boosting"
            met.append(g["accuracy_pp"].max() - g.loc[m, "accuracy_pp"] <= tol)
            energy += g.loc[m, "energy_j"]
        key = (np.mean(met), -energy)
        if best_key is None or key > best_key:
            best, best_key = t, key
    return "logreg" if ds["n_rows"].iloc[0] < best else "gradient_boosting"


def summarize(sel):
    def agg(g):
        return pd.Series({
            "tolerance_met_%": 100 * g["met"].mean(),
            "mean_loss_pp": g["loss_pp"].mean(),
            "max_loss_pp": g["loss_pp"].max(),
            "energy_saved_vs_gb_%": 100 * (1 - g["energy_j"].sum() / g["gb_energy_j"].sum()),
            "time_saved_vs_gb_%": 100 * (1 - g["time_s"].sum() / g["gb_time_s"].sum()),
        })
    return sel.groupby(["tolerance_pp", "rule"]).apply(agg).reset_index()


def meta_model_errors(data, preds):
    m = preds.merge(data[["tid", "model", "rel_acc_pp", "log_energy"]], on=["tid", "model"])
    return (m.assign(acc_err=(m["pred_rel_acc_pp"] - m["rel_acc_pp"]).abs(),
                     energy_err=(m["pred_log_energy"] - m["log_energy"]).abs())
            .groupby(["meta_model", "feature_set"])[["acc_err", "energy_err"]].mean()
            .rename(columns={"acc_err": "MAE_rel_acc_pp", "energy_err": "MAE_log10_energy"}))


def run(label, runs_file, group_col):
    suffix = f"_{label}" if label else ""
    data = load_tables(runs_file)
    preds = lodo_predictions(data, group_col)
    preds.to_csv(RESULTS / f"meta_predictions{suffix}.csv", index=False)

    errors = meta_model_errors(data, preds)
    acc, energy = model_mean_errors(data, group_col)
    errors.loc[("model_mean", "none"), :] = [acc, energy]
    errors.to_csv(RESULTS / f"meta_model_errors{suffix}.csv")
    print(errors.round(3).to_string())

    sel = evaluate(data, preds, group_col)
    sel.to_csv(RESULTS / f"selection{suffix}.csv", index=False)
    summary = summarize(sel)
    summary.to_csv(RESULTS / f"summary{suffix}.csv", index=False)
    print(summary[summary["tolerance_pp"] == 1].round(2).to_string(index=False))


def main():
    run("", "runs.csv", "group")
    run("lodo", "runs.csv", "single")
    run("tuned", "runs_tuned.csv", "group")


if __name__ == "__main__":
    main()

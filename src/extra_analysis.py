"""Robustness and error analysis.

Outputs: results/contributions.csv, sensitivity.csv, macro_f1.csv, missed.csv
"""
import numpy as np
import pandas as pd

from run_experiments import RESULTS

RULE = "meta:random_forest:simple"
RULES = [RULE, "size_rule", "always_gradient_boosting"]


def saved(g):
    return 100 * (1 - g["energy_j"].sum() / g["gb_energy_j"].sum())


def main():
    sel = pd.read_csv(RESULTS / "selection.csv")
    runs = pd.read_csv(RESULTS / "runs.csv")
    at1 = sel[sel["tolerance_pp"] == 1]

    # How much of the saving each dataset is responsible for.
    g = at1[at1["rule"] == RULE].copy()
    total = (g["gb_energy_j"] - g["energy_j"]).sum()
    g["saving_j"] = g["gb_energy_j"] - g["energy_j"]
    g["share_%"] = 100 * g["saving_j"] / total
    g = g.sort_values("saving_j", ascending=False)
    g[["name", "chosen", "loss_pp", "met", "saving_j", "share_%"]].to_csv(
        RESULTS / "contributions.csv", index=False)

    # The same results with influential datasets removed (no retraining).
    cases = {"all": [], "without_top2": list(g["name"].iloc[:2]),
             "without_mfeat": sorted(n for n in at1["name"].unique() if n.startswith("mfeat-"))}
    rows = []
    for tol, st in sel.groupby("tolerance_pp"):
        for case, names in cases.items():
            for rule in RULES:
                part = st[(st["rule"] == rule) & ~st["name"].isin(names)]
                rows.append({"tolerance_pp": tol, "case": case, "rule": rule,
                             "removed": "; ".join(names), "n": len(part),
                             "tolerance_met_%": 100 * part["met"].mean(),
                             "energy_saved_%": saved(part)})
    pd.DataFrame(rows).to_csv(RESULTS / "sensitivity.csv", index=False)

    # Macro-F1: per candidate, and for the models that each rule chose.
    f1 = runs.groupby(["tid", "model"])["macro_f1"].mean() * 100
    loss = (f1.groupby("tid").transform("max") - f1).rename("f1_loss_pp").reset_index()
    rows = [{"tolerance_pp": 0, "rule": m, "mean_f1": f1.xs(m, level="model").mean(),
             "mean_f1_loss_pp": loss[loss["model"] == m]["f1_loss_pp"].mean()}
            for m in f1.index.get_level_values("model").unique()]
    m = sel[sel["rule"].isin(RULES)].merge(loss, left_on=["tid", "chosen"],
                                           right_on=["tid", "model"])
    for (tol, rule), part in m.groupby(["tolerance_pp", "rule"]):
        rows.append({"tolerance_pp": tol, "rule": rule, "mean_f1": np.nan,
                     "mean_f1_loss_pp": part["f1_loss_pp"].mean()})
    pd.DataFrame(rows).to_csv(RESULTS / "macro_f1.csv", index=False)

    # Error analysis: where the learned rule missed the 1 pp tolerance.
    acc = runs.groupby(["tid", "model"])["accuracy"].mean()
    miss = at1[(at1["rule"] == RULE) & ~at1["met"].astype(bool)].copy()
    miss["best"] = [acc.loc[t].idxmax() for t in miss["tid"]]
    miss.sort_values("loss_pp", ascending=False)[["name", "chosen", "best", "loss_pp"]].to_csv(
        RESULTS / "missed.csv", index=False)


if __name__ == "__main__":
    main()

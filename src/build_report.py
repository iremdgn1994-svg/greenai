"""Build the final report (report/report.html) from the result tables, so that
every number in a table comes straight from the CSV files.
The PDF is printed from the HTML with headless Chrome (see README)."""
import pandas as pd

import tables_v2
from code_appendix import code_appendix
from run_experiments import RESULTS, ROOT

REPORT = ROOT / "report"
RULE_NAMES = {
    "meta:random_forest:simple": "Meta-model (RF, simple features)",
    "meta:random_forest:full": "Meta-model (RF, + landmarkers)",
    "size_rule": "Dataset-size rule",
    "always_gradient_boosting": "Always gradient boosting",
    "always_cheapest(logreg)": "Always logistic regression",
    "random": "Random choice",
    "oracle": "Oracle (upper bound)",
}
MODEL_NAMES = {"logreg": "Logistic regression", "random_forest": "Random forest",
               "gradient_boosting": "Gradient boosting (LightGBM)", "mlp": "MLP"}


def html_table(df, cls=""):
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    return f'<table class="{cls}"><tr>{head}</tr>{body}</table>'


def candidate_table():
    r = pd.read_csv(RESULTS / "runs.csv")
    r["energy_j"] = r["energy_kwh"] * 3.6e6
    per = r.groupby(["tid", "model"]).agg(acc=("accuracy", "mean"), e=("energy_j", "mean"),
                                          t=("train_wall_s", "mean")).reset_index()
    per["loss"] = (per.groupby("tid")["acc"].transform("max") - per["acc"]) * 100
    s = per.groupby("model").agg(loss=("loss", "mean"), e=("e", "median"), t=("t", "median"),
                                 best=("loss", lambda x: int((x == 0).sum())),
                                 w1=("loss", lambda x: int((x <= 1).sum())))
    s = s.loc[["logreg", "random_forest", "gradient_boosting", "mlp"]]
    return html_table(pd.DataFrame({
        "Model": [MODEL_NAMES[m] for m in s.index],
        "Mean loss vs best (pp)": s["loss"].map("{:.2f}".format),
        "Median energy (J)": s["e"].map("{:.2f}".format),
        "Median training time (s)": s["t"].map("{:.3f}".format),
        "Best on (of 40)": s["best"],
        "Within 1 pp (of 40)": s["w1"],
    }))


def error_table():
    e = pd.read_csv(RESULTS / "meta_model_errors.csv")
    e["meta_model"] = e["meta_model"].map({"ridge": "Ridge", "random_forest": "Random forest",
                                         "ridge_interactions": "Ridge + interactions",
                                         "model_mean": "Reference: model average"})
    e["feature_set"] = e["feature_set"].map({"simple": "Simple (10)", "full": "Simple + landmarkers (12)", "none": "none"})
    return html_table(pd.DataFrame({
        "Meta-model": e["meta_model"], "Features": e["feature_set"],
        "MAE relative accuracy (pp)": e["MAE_rel_acc_pp"].map("{:.2f}".format),
        "MAE log10 energy": e["MAE_log10_energy"].map("{:.3f}".format),
    }))


def results_table():
    b = pd.read_csv(RESULTS / "bootstrap.csv")
    s = pd.read_csv(RESULTS / "summary.csv")
    b = b[b["rule"].isin(RULE_NAMES)].merge(
        s[["tolerance_pp", "rule", "mean_loss_pp"]], on=["tolerance_pp", "rule"])
    b["order"] = b["rule"].map(list(RULE_NAMES).index)
    b = b.sort_values(["tolerance_pp", "order"])
    return html_table(pd.DataFrame({
        "Tolerance": b["tolerance_pp"].map("{:g} pp".format),
        "Rule": b["rule"].map(RULE_NAMES),
        "Within tolerance (%)": [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in
                                 zip(b["tolerance_met_%"], b["met_ci_low"], b["met_ci_high"])],
        "Mean loss (pp)": b["mean_loss_pp"].map("{:.2f}".format),
        "Energy saved vs always GB (%)": [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in
                                          zip(b["energy_saved_%"], b["saved_ci_low"], b["saved_ci_high"])],
    }), cls="results")


def diff_table():
    b = pd.read_csv(RESULTS / "bootstrap.csv")
    d = b[b["rule"].str.startswith("diff")].copy()
    d["Comparison"] = d["rule"].map({
        "diff: meta RF simple - always_gradient_boosting": "Meta-model minus always GB",
        "diff: meta RF simple - size_rule": "Meta-model minus size rule"})
    return html_table(pd.DataFrame({
        "Tolerance": d["tolerance_pp"].map("{:g} pp".format),
        "Comparison": d["Comparison"],
        "Difference in datasets within tolerance (pp)": [
            f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in
            zip(d["tolerance_met_%"], d["met_ci_low"], d["met_ci_high"])],
        "Difference in energy saved (pp)": [
            f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in
            zip(d["energy_saved_%"], d["saved_ci_low"], d["saved_ci_high"])],
    }))


def dataset_table():
    d = pd.read_csv(RESULTS / "datasets.csv").sort_values("NumberOfInstances")
    return html_table(pd.DataFrame({
        "Dataset": d["name"], "OpenML task": d["tid"], "Rows": d["NumberOfInstances"],
        "Features": d["NumberOfFeatures"], "Classes": d["NumberOfClasses"],
    }), cls="small")


def main():
    REPORT.mkdir(exist_ok=True)
    template = (ROOT / "src" / "report_template.html").read_text(encoding="utf-8")
    html = (template
            .replace("{{CANDIDATES}}", candidate_table())
            .replace("{{ERRORS}}", error_table())
            .replace("{{RESULTS}}", results_table())
            .replace("{{DIFFS}}", diff_table())
            .replace("{{DATASETS}}", dataset_table())
            .replace("{{FIG}}", "../figures")
            .replace("{{CODE}}", code_appendix(
                "Appendix B: Code",
                "The scripts that produce the results, in the order they are run.")))
    html = tables_v2.fill(html, "en")
    (REPORT / "report.html").write_text(html, encoding="utf-8")
    print("Wrote", REPORT / "report.html")


if __name__ == "__main__":
    main()

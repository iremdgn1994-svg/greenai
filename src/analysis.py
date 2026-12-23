"""Bootstrap confidence intervals and the report figures.

Reads results/selection.csv and results/runs.csv written by the earlier steps.
Outputs: results/bootstrap.csv, figures/*.png
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_experiments import RESULTS, ROOT

FIGURES = ROOT / "figures"
N_BOOT = 2000
SEED = 0

MAIN_RULES = {
    "meta:random_forest:simple": "Meta-model (RF, simple features)",
    "meta:random_forest:full": "Meta-model (RF, with landmarkers)",
    "size_rule": "Dataset-size rule",
    "always_gradient_boosting": "Always gradient boosting",
    "always_cheapest(logreg)": "Always logistic regression",
    "oracle": "Oracle (upper bound)",
    "random": "Random choice",
}
MODEL_LABELS = {"logreg": "Logistic regression", "random_forest": "Random forest",
                "gradient_boosting": "Gradient boosting", "mlp": "MLP"}

# Reference palette (light mode): one highlight hue, one contrast hue, neutrals.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 9,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
})


def rule_metrics(g):
    return (100 * g["met"].mean(),
            100 * (1 - g["energy_j"].sum() / g["gb_energy_j"].sum()))


def bootstrap(sel):
    """Resample dataset groups (not runs) with replacement; 95% percentile
    intervals. The three mfeat datasets are drawn together."""
    rng = np.random.default_rng(SEED)
    pairs = sel[["group", "tid"]].drop_duplicates()
    groups = [g["tid"].to_numpy() for _, g in pairs.groupby("group", sort=False)]
    rows = []
    for tol, st in sel.groupby("tolerance_pp"):
        by_rule = {r: g.set_index("tid") for r, g in st.groupby("rule") if r in MAIN_RULES}
        samples = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
                   for _ in range(N_BOOT)]
        stats = {}
        for rule, g in by_rule.items():
            met, saved = rule_metrics(g)
            boot = np.array([rule_metrics(g.loc[s]) for s in samples])
            stats[rule] = boot
            rows.append({"tolerance_pp": tol, "rule": rule, "tolerance_met_%": met,
                         "met_ci_low": np.percentile(boot[:, 0], 2.5),
                         "met_ci_high": np.percentile(boot[:, 0], 97.5),
                         "energy_saved_%": saved,
                         "saved_ci_low": np.percentile(boot[:, 1], 2.5),
                         "saved_ci_high": np.percentile(boot[:, 1], 97.5)})
        # Paired differences: the learned rule minus each simple alternative.
        ref = stats["meta:random_forest:simple"]
        for other in ["always_gradient_boosting", "size_rule"]:
            diff = ref - stats[other]
            rows.append({"tolerance_pp": tol, "rule": f"diff: meta RF simple - {other}",
                         "tolerance_met_%": np.mean(diff[:, 0]),
                         "met_ci_low": np.percentile(diff[:, 0], 2.5),
                         "met_ci_high": np.percentile(diff[:, 0], 97.5),
                         "energy_saved_%": np.mean(diff[:, 1]),
                         "saved_ci_low": np.percentile(diff[:, 1], 2.5),
                         "saved_ci_high": np.percentile(diff[:, 1], 97.5)})
    return pd.DataFrame(rows)


def fig_candidates(runs):
    """Accuracy loss vs training energy of the four candidate models."""
    runs = runs.assign(energy_j=runs["energy_kwh"] * 3.6e6)
    per = runs.groupby(["tid", "model"]).agg(acc=("accuracy", "mean"),
                                             energy=("energy_j", "mean")).reset_index()
    per["loss"] = (per.groupby("tid")["acc"].transform("max") - per["acc"]) * 100
    s = per.groupby("model").agg(loss=("loss", "mean"), energy=("energy", "median"),
                                 q1=("energy", lambda x: x.quantile(0.25)),
                                 q3=("energy", lambda x: x.quantile(0.75)))
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    label_pos = {"logreg": (0, 7, "center"), "mlp": (0, 7, "center"),
                 "random_forest": (6, 6, "left"), "gradient_boosting": (-6, -12, "right")}
    for m, r in s.iterrows():
        ax.plot([r.q1, r.q3], [r.loss, r.loss], color=INK_2, lw=1.2, solid_capstyle="round")
        ax.scatter(r.energy, r.loss, s=36, color=BLUE, zorder=3,
                   edgecolor="white", linewidth=1.5)
        dx, dy, ha = label_pos[m]
        ax.annotate(MODEL_LABELS[m], (r.energy, r.loss), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Training energy per run (J, median; bar = IQR)")
    ax.set_ylabel("Mean accuracy loss vs best (pp)")
    ax.set_ylim(0, s["loss"].max() * 1.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_candidates.png", dpi=220)
    plt.close(fig)


def fig_tradeoff(boot, tol=1.0):
    """Tolerance met vs energy saved for every rule, at the main tolerance.
    Bars are 95% bootstrap intervals over datasets."""
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    labels = {"meta:random_forest:simple": ("Meta-model (simple)", 62, -14, "left"),
              "meta:random_forest:full": ("Meta-model (+landmarkers)", 70, 5, "left"),
              "size_rule": ("Size rule", -8, 6, "right"),
              "always_gradient_boosting": ("Always GB", -8, -12, "right"),
              "always_cheapest(logreg)": ("Always LR", -8, 6, "right"),
              "oracle": ("Oracle", 8, 6, "left")}
    b = boot[(boot["tolerance_pp"] == tol) & boot["rule"].isin(MAIN_RULES)
             & (boot["rule"] != "random")]
    for _, r in b.iterrows():
        color = BLUE if r.rule.startswith("meta") else ORANGE if r.rule == "oracle" else INK_2
        hollow = r.rule == "meta:random_forest:full"
        ax.errorbar(r["energy_saved_%"], r["tolerance_met_%"],
                    xerr=[[r["energy_saved_%"] - r.saved_ci_low], [r.saved_ci_high - r["energy_saved_%"]]],
                    yerr=[[r["tolerance_met_%"] - r.met_ci_low], [r.met_ci_high - r["tolerance_met_%"]]],
                    fmt="o", ms=6, color=color, ecolor=color, elinewidth=0.7, alpha=0.9,
                    markerfacecolor="white" if hollow else color,
                    markeredgecolor=color if hollow else "white", markeredgewidth=1.2, zorder=3)
        text, dx, dy, ha = labels[r.rule]
        ax.annotate(text, (r["energy_saved_%"], r["tolerance_met_%"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.5, color=INK, ha=ha,
                    arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.5)
                    if r.rule.startswith("meta") else None)
    ax.set_xlim(-20, 105)
    ax.set_ylim(30, 104)
    ax.set_xlabel("Energy saved vs always gradient boosting (%)")
    ax.set_ylabel(f"Datasets within {tol:g} pp of best (%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_tradeoff.png", dpi=220)
    plt.close(fig)


def fig_tolerance(boot):
    """Energy saved as the tolerance grows: learned rule, size rule, oracle."""
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    lines = [("oracle", "Oracle", ORANGE, "-", 3),
             ("meta:random_forest:simple", "Meta-model", BLUE, "-", -3),
             ("size_rule", "Size rule", INK_2, "--", 0)]
    for rule, label, color, ls, dy in lines:
        b = boot[boot["rule"] == rule].sort_values("tolerance_pp")
        ax.plot(b["tolerance_pp"], b["energy_saved_%"], ls, color=color, lw=2, marker="o", ms=4)
        ax.annotate(label, (b["tolerance_pp"].iloc[-1], b["energy_saved_%"].iloc[-1]),
                    xytext=(7, dy), textcoords="offset points", ha="left", va="center",
                    fontsize=7.5, color=INK)
    ax.set_xlim(0.2, 6.9)
    ax.set_xticks([0.5, 1, 2, 5])
    ax.set_xlabel("Accuracy tolerance (percentage points)")
    ax.set_ylabel("Energy saved vs always GB (%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_tolerance.png", dpi=220)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    for label in ["lodo", "tuned"]:
        if not (RESULTS / f"selection_{label}.csv").exists():
            continue
        other = pd.read_csv(RESULTS / f"selection_{label}.csv")
        bootstrap(other).to_csv(RESULTS / f"bootstrap_{label}.csv", index=False)
    sel = pd.read_csv(RESULTS / "selection.csv")
    boot = bootstrap(sel)
    boot.to_csv(RESULTS / "bootstrap.csv", index=False)
    pd.set_option("display.width", 200)
    print(boot.round(1).to_string(index=False))
    fig_candidates(pd.read_csv(RESULTS / "runs.csv"))
    fig_tradeoff(boot)
    fig_tolerance(boot)
    print("Figures saved to", FIGURES)


if __name__ == "__main__":
    main()

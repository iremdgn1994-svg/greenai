"""Additional report tables (both languages)."""
import pandas as pd

from run_experiments import RESULTS

MODELS = {"logreg": ("Logistic regression", "Lojistik regresyon"),
          "random_forest": ("Random forest", "Random forest"),
          "gradient_boosting": ("Gradient boosting", "Gradient boosting"),
          "mlp": ("MLP", "MLP")}


def num(x, lang, d=1):
    s = f"{x:.{d}f}"
    return s if lang == "en" else s.replace(".", ",")


def table(head, rows):
    return ("<table class='small'><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
            + "</table>")


def sensitivity(lang):
    i = lang == "tr"
    s = pd.read_csv(RESULTS / "sensitivity.csv")
    s = s[s["tolerance_pp"] == 1].set_index(["case", "rule"])
    cases = {"all": ("All 40 datasets", "40 veri setinin tümü"),
             "without_top2": ("Without the two largest contributors", "En büyük iki katkı çıkarılınca"),
             "without_mfeat": ("Without the three mfeat sets", "Üç mfeat seti çıkarılınca")}
    rows = []
    for c, label in cases.items():
        m, z = s.loc[(c, "meta:random_forest:simple")], s.loc[(c, "size_rule")]
        rows.append([label[i], int(m["n"]), num(m["tolerance_met_%"], lang), num(m["energy_saved_%"], lang),
                     num(z["tolerance_met_%"], lang), num(z["energy_saved_%"], lang)])
    head = (["Datasets", "n", "Meta: within (%)", "Meta: saved (%)", "Size rule: within (%)", "Size rule: saved (%)"],
            ["Veri setleri", "n", "Meta: tolerans içinde (%)", "Meta: tasarruf (%)",
             "Boyut kuralı: tolerans içinde (%)", "Boyut kuralı: tasarruf (%)"])
    return table(head[i], rows)


def protocols(lang):
    i = lang == "tr"
    runs = [("_lodo", ("One dataset out (not grouped), fixed settings",
                       "Tek tek dışarıda bırakma (grupsuz), sabit ayar")),
            ("", ("Main: grouped, fixed settings", "Ana: grup bazlı, sabit ayar")),
            ("_tuned", ("Grouped, equal tuning budget", "Grup bazlı, eşit ayarlama bütçesi"))]
    rules = {"meta:random_forest:simple": ("Meta-model", "Meta-model"),
             "size_rule": ("Size rule", "Boyut kuralı"),
             "always_gradient_boosting": ("Always GB", "Her zaman GB")}
    rows = []
    for suffix, label in runs:
        path = RESULTS / f"bootstrap{suffix}.csv"
        if not path.exists():
            continue
        b = pd.read_csv(path)
        s = pd.read_csv(RESULTS / f"summary{suffix}.csv")
        for rule, name in rules.items():
            r = b[(b["tolerance_pp"] == 1) & (b["rule"] == rule)].iloc[0]
            loss = s[(s["tolerance_pp"] == 1) & (s["rule"] == rule)]["mean_loss_pp"].iloc[0]
            sep = ", " if lang == "en" else "; "
            rows.append([label[i], name[i], num(r["tolerance_met_%"], lang), num(loss, lang, 2),
                         f"{num(r['energy_saved_%'], lang)} [{num(r['saved_ci_low'], lang)}{sep}"
                         f"{num(r['saved_ci_high'], lang)}]"])
    head = (["Setting", "Rule", "Within 1 pp (%)", "Mean loss (pp)", "Energy saved vs GB (%)"],
            ["Düzen", "Kural", "1 puan içinde (%)", "Ort. kayıp (puan)", "GB'ye göre tasarruf (%)"])
    return table(head[i], rows)


def macro_f1(lang):
    i = lang == "tr"
    f = pd.read_csv(RESULTS / "macro_f1.csv")
    f = f[f["tolerance_pp"] == 0]
    rows = [[MODELS[r.rule][i], num(r.mean_f1, lang), num(r.mean_f1_loss_pp, lang, 2)]
            for r in f.itertuples()]
    head = (["Model", "Mean macro-F1 (%)", "Mean macro-F1 loss vs best (pp)"],
            ["Model", "Ortalama macro-F1 (%)", "En iyiye göre macro-F1 kaybı (puan)"])
    return table(head[i], rows)


def missed(lang):
    i = lang == "tr"
    m = pd.read_csv(RESULTS / "missed.csv")
    rows = [[r.name, MODELS[r.chosen][i], MODELS[r.best][i], num(r.loss_pp, lang, 2)]
            for r in m.itertuples(index=False)]
    head = (["Dataset", "Chosen", "Best", "Loss (pp)"],
            ["Veri seti", "Seçilen", "En iyi", "Kayıp (puan)"])
    return table(head[i], rows)


def fill(html, lang):
    for key, fn in [("SENSITIVITY", sensitivity), ("PROTOCOLS", protocols),
                    ("MACROF1", macro_f1), ("MISSED", missed)]:
        html = html.replace("{{%s}}" % key, fn(lang))
    return html

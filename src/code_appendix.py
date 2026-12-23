"""HTML for the code appendix of the reports: the experiment scripts, in run order."""
from html import escape

from run_experiments import ROOT

FILES = ["select_datasets.py", "run_experiments.py", "meta_features.py",
         "evaluate.py", "analysis.py", "extra_analysis.py", "run_tuned.py"]
STYLE = ("font-family:Menlo,monospace; font-size:7.2pt; line-height:1.3; "
         "white-space:pre-wrap; overflow-wrap:anywhere; text-align:left")


def code_appendix(title, intro):
    parts = [f'<h2 class="appendix">{title}</h2>', f"<p>{intro}</p>"]
    for name in FILES:
        code = (ROOT / "src" / name).read_text(encoding="utf-8")
        parts.append(f'<h3>src/{name}</h3>\n<pre style="{STYLE}">{escape(code)}</pre>')
    return "\n".join(parts)

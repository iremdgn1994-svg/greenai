# Green AI: Predicting the Cheapest Sufficient Model from Dataset Characteristics

Machine Learning course project, Makbule İrem Doğan (64230008).

A meta-model predicts, from simple characteristics of a tabular dataset, the
accuracy and training energy of four candidate models (logistic regression,
random forest, LightGBM, MLP), and picks the cheapest candidate within an
accuracy tolerance of the best one. Evaluated with leave-one-dataset-out
cross-validation on 40 OpenML-CC18 datasets. The final report is
`report/Green_AI_Final_Report_Dogan.pdf`.

## Setup

```bash
conda create -n greenai python=3.12 -y
conda activate greenai
pip install -r requirements.txt
conda install -c conda-forge llvm-openmp -y   # macOS: LightGBM needs OpenMP
```

## Reproduce

Run from this folder, in order:

| Step | Command | Output |
|---|---|---|
| 1. Select datasets (filters fixed in advance) | `python src/select_datasets.py` | `results/datasets.csv` |
| 2. Pilot (10 datasets, 1 seed) | `python src/run_experiments.py --pilot --out pilot_runs.csv` | `results/pilot_runs.csv` |
| 3. Full experiment (40 datasets × 4 models × 5 seeds) | `python src/run_experiments.py --seeds 0 1 2 3 4` | `results/runs.csv` |
| 4. Meta-features (training splits only) | `python src/meta_features.py` | `results/meta_features.csv` |
| 5. Meta-model and selection evaluation | `python src/evaluate.py` | `results/summary.csv`, `selection.csv`, `meta_predictions.csv`, `meta_model_errors.csv` |
| 6. Bootstrap intervals and figures | `python src/analysis.py` | `results/bootstrap.csv`, `figures/*.png` |
| 6b. Robustness, macro-F1, errors | `python src/extra_analysis.py` | `results/` |
| 6c. Tuning sensitivity (run before step 5) | `python src/run_tuned.py` | `results/runs_tuned.csv` |
| 7. Report | `python src/build_report.py`, then print `report/report.html` to PDF | `report/` |

The PDF was printed with headless Chrome:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer --allow-file-access-from-files --print-to-pdf="$PWD/report/Green_AI_Final_Report_Dogan.pdf" "file://$PWD/report/report.html"
```

The OpenML downloads are cached in `data/openml_cache/`. Steps 3 and 4 take
about 5 and 1 minutes on an Apple M5 laptop.

## Notes

- All models run single-threaded (`run_experiments.py` sets the thread
  variables) so that costs are comparable.
- Energy comes from CodeCarbon. On a Mac without a hardware power counter it
  runs in `cpu_load` mode, which estimates energy from the system load and
  time, so the values are estimates that track training time. CodeCarbon reads
  the load of the whole machine: keep the computer otherwise idle while
  steps 3 and 4 run.
- Results depend on the machine; the numbers in the report come from the
  CSV files in `results/`.

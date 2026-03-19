# Early Warning System for Economic Stress (Australia)

This project builds an interpretable **Behavioral Stress Index (BSI)** from Australian Google search interest (monthly) and tests whether it adds **early-warning** value for labour-market stress beyond slower-moving official indicators.

---

## What this project does

1. **Data**  
   Combines ABS-style macro series (unemployment, participation, CPI/WPI, credit aggregates, approvals) with **Google Trends** behavioural terms (e.g. hardship, Centrelink, BNPL, food bank). The merged panel is monthly; see [`data/README.md`](data/README.md).

2. **Behavioural Stress Index (BSI)**  
   Two transparent variants are computed in code:
   - **PCA BSI** — first principal component over time-safe selected search series (fit only on an early slice of the sample).
   - **Weighted BSI** — weights aligned with unemployment *levels* on the same early slice.

3. **Evaluation (what “early warning” means here)**  
   - **Stress events**: large forward increases in the unemployment rate over a fixed horizon (default 5 months).  
   - **BSI as a warning rule**: high-BSI months vs upcoming stress events (ROC/PR, recall within a lookback window, precision@k, lead times).  
   - **Walk-forward models**: ridge regression on behavioural terms and baselines for *changes* in unemployment; optional walk-forward logistic regression for **stress-event classification**.  
   - **Level forecasting** (from saved walk-forward artefacts): compares behavioural-only ridge, ridge + lagged unemployment, BSI-based models, and simple persistence.

Outputs from the main pipeline land under `reports/` (tables and figures are gitignored as generated artefacts—run the scripts below to recreate them).

---

## Main findings (summary)

These are the headline results encoded in this repository; exact numbers can shift slightly with dependency versions and the merged CSV.

### 1. Behavioural terms track stress and macro dynamics

Exploratory analysis (run `python scripts/run_eda.py`) shows, among other patterns:

- Search series such as **inflation**, **rent increase**, and hardship-related terms correlate strongly with CPI and housing credit aggregates.  
- Around the COVID shock, terms like **jobseeker** and **job loss** spike sharply relative to pre-crisis baselines.

### 2. Unemployment *levels* are hard to beat with search alone

Walk-forward **level** forecasts (see `data/walkforward_forecasts.csv` and rolling plots from `scripts/run_evaluate.py`) show that a **persistence** forecast (next value ≈ last value) and **ridge with lagged unemployment** typically achieve the strongest correlation and lowest RMSE out-of-sample. Pure behavioural ridges still show meaningful correlation with future unemployment, but **BSI is not framed as a replacement for the unemployment series for smooth level tracking**.

### 3. BSI is more informative for *events* and *turning points* than for RMSE on levels

- The **PCA / weighted BSI** series are most useful when paired with **event-based** metrics (stress episodes, lead time, precision in top-k months) rather than only correlation or RMSE against the level.  
- A **walk-forward logistic regression** on a fixed set of behavioural columns, predicting forward stress events (large unemployment increases), reaches **ROC AUC ≈ 0.71** on the current merged dataset (`python scripts/reproduce_stress_classifier_auc.py`).  
- The **simple BSI threshold warning** evaluated in `scripts/run_evaluate.py` produces metrics such as (example run): ROC AUC ≈ **0.60**, PR AUC ≈ **0.19**, event recall (6-month lookback) ≈ **0.14**, precision@12 ≈ **0.08**, median lead time ≈ **8** months—saved to `reports/tables/early_warning_metrics.csv` when you run the pipeline.

### 4. Top behavioural drivers (illustrative)

Time-safe correlation screening surfaces terms such as **Centrelink**, **Afterpay**, **financial hardship**, **JobSeeker**, **food bank**, and **mortgage stress** as among the strongest movers aligned with unemployment and stress windows—consistent with the BSI contribution tables written by `scripts/run_bsi.py`.

---

## Repository layout

| Path | Role |
|------|------|
| `src/ews/` | Library: data load, BSI, labels, walk-forward helpers, evaluation, plots |
| `scripts/run_bsi.py` | Build BSI columns and save `data/data_with_bsi.csv` + contribution tables |
| `scripts/run_evaluate.py` | Event metrics, figures (`reports/figures/`) |
| `scripts/reproduce_stress_classifier_auc.py` | Walk-forward stress-classifier ROC AUC (headline behavioural classifier) |
| `scripts/merge_datasets.py` | Rebuild `merged_economic_behavioral_data.csv` from economic + Trends CSVs |
| `scripts/run_eda.py` | Exploratory analysis (`eda/eda.py`) |
| `eda/eda.py` | Standalone EDA script (writes under `eda/plots/`, `eda/csv/`) |

---

## Data policy (hybrid)

- The repo ships **derived, cleaned** tables under `data/` so the pipeline runs without scraping.  
- Raw Google Trends downloads (`data/google_trends/*.csv`) are **not** tracked by default (see `.gitignore`).  
- To rebuild the merged file after placing `google_trends_combined.csv`, run `python scripts/merge_datasets.py`.

---

## Quickstart (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/run_bsi.py
python scripts/run_evaluate.py
```

Optional:

```powershell
python scripts/reproduce_stress_classifier_auc.py
python scripts/run_eda.py
```

Regenerated outputs:

- Tables: `reports/tables/`  
- Figures: `reports/figures/`

Example figure names: `bsi_vs_unemployment.png`, `bsi_contributions_heatmap.png`, `event_leadtime_hist.png`, `classifier_pr_curve.png`, `rolling_stability.png`.

---

## Limitations

- Google Trends indices are **normalized** and can shift with Google’s sampling and geography.  
- **Structural breaks** (e.g. COVID) dominate short monthly samples; results should be interpreted as **case-study / proof-of-method**, not a trading or policy rule.  
- “Early warning” should be assessed with **event and lead-time** metrics, not level RMSE alone.

---

## License

See [`LICENSE`](LICENSE).

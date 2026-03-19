# Data (hybrid policy)

This repository uses a **hybrid** data approach:

## Included in git

- `merged_economic_behavioral_data.csv`: derived monthly merged table used by the pipeline
- `data_with_bsi.csv`: derived table with BSI columns and labels
- `merged_data_metadata.txt`: summary metadata
- `walkforward_forecasts.csv`: derived walk-forward outputs (if present)

## Not included by default

- Raw Google Trends downloads under `data/google_trends/*.csv` (large / re-creatable)
- Any raw ABS source extracts

To rebuild the merged monthly table after you have `data/combined_indicators_complete.csv` and `data/google_trends/google_trends_combined.csv`, run from the project root:

```bash
python scripts/merge_datasets.py
```

To collect raw Google Trends files, use `data/google_trends.py` (may require waiting due to rate limits).


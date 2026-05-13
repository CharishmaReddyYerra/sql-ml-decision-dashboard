# SQL-to-ML Decision Dashboard

Convert raw relational data into a modeled, tested, dashboard-ready analytics product.

## Why This Project Exists

Strong data science work often starts before modeling: extraction, feature definitions, data quality checks, and decision thresholds. This project turns a CSV into a SQLite-backed analytics pipeline, trains a baseline decision model, and reports stakeholder-ready metrics.

## Demo

- Static report: `docs/index.html`
- Metrics artifact: `artifacts/report_metrics.json`
- SQLite database artifact: `artifacts/titanic_decision.db`
- Next app target: Streamlit threshold and cohort dashboard

## Dataset

The report uses the public Titanic dataset from the seaborn-data repository. The outcome is passenger survival, and features include ticket class, sex, age, family size, fare, and embarkation.

## Method

- Load public CSV into SQLite.
- Run SQL cohort and data-quality checks.
- Train a dependency-free logistic baseline on engineered features.
- Evaluate calibration, Brier score, and threshold confusion counts.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_report.py
pytest
```

## Limitations

Titanic is a demonstration dataset, not a modern operational decision system. The value of this repo is the SQL-to-ML product pattern: validated inputs, transparent features, tested metrics, and threshold-aware reporting.


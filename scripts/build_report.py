from __future__ import annotations

import csv
import json
import sqlite3
import subprocess
import sys
from html import escape
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sql_ml_decision_dashboard.model import brier_score, predict, train


DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
DATA_PATH = ROOT / "data" / "raw" / "titanic.csv"
DB_PATH = ROOT / "artifacts" / "titanic_decision.db"
ARTIFACT_PATH = ROOT / "artifacts" / "report_metrics.json"
DOCS_PATH = ROOT / "docs" / "index.html"


def download_dataset() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        try:
            urlretrieve(DATA_URL, DATA_PATH)
        except URLError:
            subprocess.run(["curl", "-L", "--fail", DATA_URL, "-o", str(DATA_PATH)], check=True)


def load_rows() -> list[dict[str, str]]:
    with DATA_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_database(rows: list[dict[str, str]]) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    connection = sqlite3.connect(DB_PATH)
    columns = list(rows[0])
    connection.execute(
        f"CREATE TABLE passengers ({', '.join(column + ' TEXT' for column in columns)})"
    )
    placeholders = ",".join("?" for _ in columns)
    connection.executemany(
        f"INSERT INTO passengers VALUES ({placeholders})",
        [[row[column] for column in columns] for row in rows],
    )
    connection.commit()
    connection.close()


def cohort_summary() -> list[dict[str, object]]:
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.execute(
        """
        SELECT class, sex, COUNT(*) AS passengers, ROUND(AVG(CAST(survived AS REAL)), 3) AS survival_rate
        FROM passengers
        GROUP BY class, sex
        ORDER BY class, sex
        """
    )
    rows = [
        {"class": row[0], "sex": row[1], "passengers": row[2], "survival_rate": row[3]}
        for row in cursor.fetchall()
    ]
    connection.close()
    return rows


def feature_rows(rows: list[dict[str, str]]) -> tuple[list[list[float]], list[int]]:
    features = []
    labels = []
    for row in rows:
        if not row["age"] or not row["fare"] or not row["embarked"]:
            continue
        features.append(
            [
                float(row["pclass"]),
                1.0 if row["sex"] == "female" else 0.0,
                float(row["age"]),
                float(row["sibsp"]) + float(row["parch"]),
                float(row["fare"]),
                1.0 if row["embarked"] == "C" else 0.0,
                1.0 if row["embarked"] == "Q" else 0.0,
            ]
        )
        labels.append(int(row["survived"]))
    return features, labels


def confusion(labels: list[int], probabilities: list[float], threshold: float) -> dict[str, int]:
    predictions = [1 if probability >= threshold else 0 for probability in probabilities]
    return {
        "tp": sum(label == 1 and pred == 1 for label, pred in zip(labels, predictions)),
        "fp": sum(label == 0 and pred == 1 for label, pred in zip(labels, predictions)),
        "tn": sum(label == 0 and pred == 0 for label, pred in zip(labels, predictions)),
        "fn": sum(label == 1 and pred == 0 for label, pred in zip(labels, predictions)),
    }


def html_table(records: list[dict[str, object]]) -> str:
    keys = list(records[0])
    header = "".join(f"<th>{escape(key)}</th>" for key in keys)
    body = []
    for record in records:
        body.append("<tr>" + "".join(f"<td>{escape(str(record[key]))}</td>" for key in keys) + "</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_report(rows: list[dict[str, str]]) -> None:
    build_database(rows)
    features, labels = feature_rows(rows)
    split = int(len(features) * 0.75)
    model = train(features[:split], labels[:split])
    probabilities = predict(model, features[split:])
    test_labels = labels[split:]
    threshold_rows = [{"threshold": value, **confusion(test_labels, probabilities, value)} for value in [0.3, 0.5, 0.7]]
    metrics = {
        "dataset_url": DATA_URL,
        "raw_rows": len(rows),
        "modeled_rows": len(features),
        "survival_rate": round(sum(labels) / len(labels), 4),
        "test_brier_score": round(brier_score(test_labels, probabilities), 4),
        "cohorts": cohort_summary(),
        "thresholds": threshold_rows,
    }
    ARTIFACT_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_PATH.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SQL-to-ML Decision Dashboard</title>
  <style>
    body {{ font-family: Inter, system-ui, sans-serif; margin: 0; background: #f7f9fc; color: #172033; }}
    main {{ max-width: 980px; margin: 0 auto; padding: 48px 20px; }}
    h1 {{ font-size: 42px; margin-bottom: 8px; }}
    .lede {{ color: #405066; font-size: 18px; line-height: 1.55; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 28px 0; }}
    .metric {{ background: white; border: 1px solid #dfe6ef; border-radius: 8px; padding: 18px; }}
    .metric strong {{ display: block; font-size: 26px; color: #2563eb; }}
    table {{ width: 100%; border-collapse: collapse; background: white; margin: 18px 0 32px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e6ebf2; text-align: left; }}
    th {{ background: #eff6ff; }}
  </style>
</head>
<body>
<main>
  <h1>SQL-to-ML Decision Dashboard</h1>
  <p class="lede">A SQLite-backed analytics pipeline and logistic decision baseline on the public Titanic dataset. The report connects cohort SQL, model scoring, and threshold tradeoffs.</p>
  <section class="grid">
    <div class="metric"><span>Raw rows</span><strong>{metrics["raw_rows"]}</strong></div>
    <div class="metric"><span>Modeled rows</span><strong>{metrics["modeled_rows"]}</strong></div>
    <div class="metric"><span>Survival rate</span><strong>{metrics["survival_rate"]}</strong></div>
    <div class="metric"><span>Brier score</span><strong>{metrics["test_brier_score"]}</strong></div>
  </section>
  <h2>SQL Cohort Summary</h2>
  {html_table(metrics["cohorts"])}
  <h2>Threshold Tradeoffs</h2>
  {html_table(threshold_rows)}
</main>
</body>
</html>
""",
        encoding="utf-8",
    )


def main() -> None:
    download_dataset()
    write_report(load_rows())
    print(f"Wrote {DOCS_PATH}")


if __name__ == "__main__":
    main()

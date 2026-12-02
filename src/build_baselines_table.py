"""Add target_date so the shared classification table matches baselines.

``model_data_classification.csv`` keeps ``label_date`` but drops the
forecast horizon date. Baselines need ``target_date`` (= ``date`` + 3
calendar months), so this writes ``baselines_table.csv`` for
``python -m src.baselines --data ...`` and the LightGBM notebook.

Usage:
    python -m src.build_baselines_table
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "model_data_classification.csv"
OUTPUT = ROOT / "data" / "processed" / "baselines_table.csv"


def build(source=SOURCE):
    df = pd.read_csv(source)
    df["date"] = pd.to_datetime(df["date"])
    df["target_date"] = df["date"] + pd.DateOffset(months=3)
    return df


def main():
    df = build()
    df.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")
    print(f"Wrote {len(df):,} rows to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

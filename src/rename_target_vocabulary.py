"""Rename el_nino/la_nina labels to warming/cooling.

Preprocessing still emits el_nino/la_nina/neutral. Baselines and
evaluation use warming/cooling/neutral. This remaps ``current_class`` and
``target_class`` in the two processed tables; thresholds and horizons are
unchanged. Re-run after regenerating those CSVs until preprocessing emits
the agreed names itself.

Usage:
    python -m src.rename_target_vocabulary
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RENAME = {
    "el_nino": "warming",
    "la_nina": "cooling",
    "neutral": "neutral",
}

TARGETS = [
    ROOT / "data" / "processed" / "model_data_classification.csv",
    ROOT / "data" / "processed" / "model_data_monthly.csv",
]

CLASS_COLUMNS = ["current_class", "target_class"]


def rename_file(path: Path) -> None:
    df = pd.read_csv(path)
    changed = False
    for column in CLASS_COLUMNS:
        if column not in df.columns:
            continue
        unknown = set(df[column].dropna().unique()) - set(RENAME)
        if unknown:
            raise ValueError(f"{path.name}:{column} has unmapped values: {unknown}")
        df[column] = df[column].map(RENAME).where(df[column].notna(), df[column])
        changed = True
    if changed:
        df.to_csv(path, index=False)
        print(f"Renamed classes in {path.relative_to(ROOT)}")
    else:
        print(f"No class columns found in {path.relative_to(ROOT)}; skipped")


def main() -> None:
    for path in TARGETS:
        if path.exists():
            rename_file(path)
        else:
            print(f"Skipping missing file: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

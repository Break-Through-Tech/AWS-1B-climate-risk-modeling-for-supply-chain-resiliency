"""Score the saved LightGBM model with the shared baselines scorer.

Uses ``src.baselines.score`` on ``baselines_table.csv`` so LightGBM is
compared to majority/persistence/logistic on the same rows and splits.

Usage:
    python -m src.lightgbm_scores
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baselines import CLASSES, feature_columns, score

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "lightgbm_classifier.txt"
DATA_PATH = ROOT / "data" / "processed" / "baselines_table.csv"
OUT_DIR = ROOT / "reports" / "lightgbm"
BASELINES_LEADERBOARD = ROOT / "reports" / "baselines" / "leaderboard.csv"

# Match baselines features, but drop columns that let trees memorize
# training years (see notebook cell 1).
LIGHTGBM_EXCLUDE = {"year", "day", "use_for_climatology"}
FEATURES = [f for f in feature_columns(pd.read_csv(DATA_PATH)) if f not in LIGHTGBM_EXCLUDE]


def predict(booster, frame):
    proba = booster.predict(frame[FEATURES])
    # Multiclass label order is alphabetical: cooling, neutral, warming.
    labels = np.array(CLASSES)[proba.argmax(axis=1)]
    return labels, proba


def main():
    booster = lgb.Booster(model_file=str(MODEL_PATH))
    df = pd.read_csv(DATA_PATH)

    scores = {}
    for split in ("train", "validation"):
        rows = df[df["split"] == split]
        y_pred, _ = predict(booster, rows)
        scores[split] = score(rows["target_class"], y_pred)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "scores.json").write_text(json.dumps(scores, indent=2))

    board_rows = [
        {
            "model": "lightgbm",
            "split": s,
            "macro_f1": v["macro_f1"],
            "accuracy": v["accuracy"],
            "n": v["n"],
        }
        for s, v in scores.items()
    ]
    lgb_board = pd.DataFrame(board_rows)
    if BASELINES_LEADERBOARD.exists():
        combined = pd.concat(
            [pd.read_csv(BASELINES_LEADERBOARD), lgb_board], ignore_index=True
        )
    else:
        combined = lgb_board
    combined = combined.sort_values(
        ["split", "macro_f1"], ascending=[True, False], ignore_index=True
    )
    combined.to_csv(OUT_DIR / "leaderboard.csv", index=False)

    print(combined.to_string(index=False, float_format="%.3f"))
    print(f"\nWrote {OUT_DIR / 'scores.json'} and {OUT_DIR / 'leaderboard.csv'}")
    print(
        "\nValidation confusion matrix "
        "(rows=true, cols=pred, order=cooling/neutral/warming):"
    )
    print(np.array(scores["validation"]["confusion_matrix"]["rows_true_cols_pred"]))


if __name__ == "__main__":
    main()

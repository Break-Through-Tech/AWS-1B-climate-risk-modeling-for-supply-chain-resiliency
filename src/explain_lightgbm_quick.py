"""SHAP feature-importance plot for the saved LightGBM classifier.

Scores a validation sample from ``models/lightgbm_classifier.txt`` and
writes ``reports/lightgbm/shap_importance_by_class.png``. Skips the formal
``src.explain`` audit path, which still needs a completed ``src.evaluate``
run and upstream review.

Usage:
    python -m src.explain_lightgbm_quick
"""

from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.baselines import feature_columns

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "lightgbm_classifier.txt"
DATA_PATH = ROOT / "data" / "processed" / "baselines_table.csv"
OUT_DIR = ROOT / "reports" / "lightgbm"

LIGHTGBM_EXCLUDE = {"year", "day", "use_for_climatology"}
FEATURES = [f for f in feature_columns(pd.read_csv(DATA_PATH)) if f not in LIGHTGBM_EXCLUDE]
CLASSES = ["cooling", "neutral", "warming"]
SAMPLE_LIMIT = 1000


def main():
    booster = lgb.Booster(model_file=str(MODEL_PATH))
    df = pd.read_csv(DATA_PATH)
    val = df[df["split"] == "validation"].copy()

    sample = val.sample(n=min(SAMPLE_LIMIT, len(val)), random_state=42)
    X = sample[FEATURES]

    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for i, class_name in enumerate(CLASSES):
        class_shap = shap_values[i] if isinstance(shap_values, list) else shap_values[:, :, i]
        mean_abs = pd.Series(
            abs(class_shap).mean(axis=0), index=FEATURES
        ).sort_values(ascending=True)
        axes[i].barh(mean_abs.index, mean_abs.to_numpy())
        axes[i].set_title(class_name)
        axes[i].set_xlabel("mean |SHAP value|")
    fig.suptitle(
        "LightGBM feature importance by class (validation sample, n=%d)" % len(X)
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "shap_importance_by_class.png", dpi=150)
    plt.close(fig)

    print(f"Saved SHAP plot to {OUT_DIR / 'shap_importance_by_class.png'}")
    print("Sample size:", len(X))
    print("Boosting iterations:", booster.num_trees())


if __name__ == "__main__":
    main()

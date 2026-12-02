# Evaluation results (real data, validation split)

Macro F1, per-class metrics, confusion matrices, and SHAP on
`data/processed/baselines_table.csv` (from `model_data_classification.csv`).
All four models use the same rows and splits via `src.baselines.score`.
LightGBM uses `src.baselines.feature_columns` minus `year` / `day` /
`use_for_climatology` (SHAP showed those let it fit training years).

## Macro F1 leaderboard

| Model | Train Macro F1 | Validation Macro F1 |
|---|---|---|
| persistence | 0.515 | 0.517 |
| logistic | 0.542 | 0.317 |
| lightgbm | 0.813 | 0.314 |
| majority | 0.251 | 0.194 |

LightGBM (0.314) ties logistic (0.317) on validation and sits well below
persistence (0.517). Excluding year/day/use_for_climatology cut the
train/validation gap from 0.922/0.272 to 0.813/0.314.

## Per-class metrics (validation)

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| persistence | cooling | 0.70 | 0.56 | 0.62 | 15183 |
| persistence | neutral | 0.51 | 0.60 | 0.55 | 13598 |
| persistence | warming | 0.36 | 0.41 | 0.38 | 4318 |
| logistic | cooling | 0.69 | 0.23 | 0.34 | 15183 |
| logistic | neutral | 0.44 | 0.82 | 0.57 | 13598 |
| logistic | warming | 0.04 | 0.03 | 0.03 | 4318 |
| lightgbm | cooling | 0.85 | 0.14 | 0.24 | 15183 |
| lightgbm | neutral | 0.45 | 0.90 | 0.60 | 13598 |
| lightgbm | warming | 0.12 | 0.09 | 0.11 | 4318 |
| majority | cooling | 0.00 | 0.00 | 0.00 | 15183 |
| majority | neutral | 0.41 | 1.00 | 0.58 | 13598 |
| majority | warming | 0.00 | 0.00 | 0.00 | 4318 |

## Confusion matrices (validation, rows=true, cols=pred, order=cooling/neutral/warming)

**persistence**
```
  8521   5787    875
  3301   8101   2196
   428   2139   1751
```
**logistic**
```
  3464  10071   1648
  1323  11104   1171
   216   3979    123
```
**lightgbm**
```
  2113  11332   1738
   289  12237   1072
    79   3838    401
```
**majority**
```
     0  15183      0
     0  13598      0
     0   4318      0
```

## SHAP

Global feature importance by class from `models/lightgbm_classifier.txt`,
validation sample n=1000:
`reports/lightgbm/shap_importance_by_class.png`.

- cooling: driven by `ssta`
- neutral / warming: dominated by `latitude` / `longitude`
- `ss_temp_roll30` ranks in the top 4–5 for every class

## Notes

- Same table and scorer for every model; LightGBM drops the three
  year-memorization columns above.
- Does not use the formal `src.evaluate` / `src.explain` audit path
  (manifests, training receipts, `upstream_review`). That still needs
  real team sign-off.
- Persistence remains unbeaten. Broader history features (more sensors /
  windows) are the next lever.

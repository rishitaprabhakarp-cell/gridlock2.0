# Submissions

This folder holds **portfolio artifacts** — submission files committed for reviewers who want proof of results without re-running training.

| File | Public LB | Description |
|------|----------:|-------------|
| `submission_ensemble_91.38.csv` | **91.38** | Best result: 60% XGBoost + 40% CatBoost |

## Regenerate

From the project root:

```bash
pip install -r requirements.txt
python scripts/train/train_temporal.py
python scripts/blend/blend_ensemble.py --w-xgb 0.6 --w-cat 0.4
```

Fresh outputs are written to `outputs/submissions/`.

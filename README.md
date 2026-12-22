# Workforce Outlook Classification

Python 3.13.

## Run
```bash
pip install -r requirements.txt
python preprocessing.py          # processed data + data analysis figures
python classification_models.py  # training (a few minutes), models, metrics.json, figures
streamlit run app.py             # GUI (run after training)
```

## Files
| Path | Content |
|---|---|
| `preprocessing.py` | Data checks, preprocessing steps, analysis figures |
| `classification_models.py` | Feature selection, hyperparameter search, evaluation |
| `app.py`, `workforce_core.py` | GUI |
| `data/` | Raw and processed data, data quality summary |
| `models/` | Saved models, preprocessor and label encoder (joblib) |
| `figures/` | All figures, saved by the two scripts |
| `metrics.json` | Seed, split sizes and all metrics of every model |

Split: the given training file is split 80/20 (stratified, seed 42) into train (12,800) and
validation (3,200). The given test file (4,000) is used only for the final evaluation.

The project report is `Report.pdf`.

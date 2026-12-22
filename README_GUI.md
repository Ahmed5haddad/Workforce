# Workforce Outlook 2030 - GUI

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
The browser opens at http://localhost:8501.

* `artifacts/workforce_artifacts.joblib` holds the already-trained models (same split, same grids as
  `classification_models.py`). If it is missing, or was saved with another scikit-learn version, the app
  shows a "Train all models now" button (about 3-4 minutes) and caches the result.
* Re-train from the terminal: `python workforce_core.py`

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (6 tabs: Predict, What-if Lab, Batch, Models, Tuning, Data Explorer) |
| `workforce_core.py` | Preprocessing from raw data, training, caching, prediction helpers |
| `classification_models.py` | Your original script (unchanged) |

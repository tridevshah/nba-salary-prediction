# 🏀 NBA Player Salary Prediction

**[▶ Live demo](https://nba-salary-model.streamlit.app/)** · Streamlit app + full notebook

Predicts NBA player salaries (2010–2025) from box-score stats, career stage and previous-season
stats. Five regressors were compared (CatBoost, XGBoost, LightGBM, Random Forest, ElasticNet,
plus Linear Regression as a baseline); **CatBoost** performed best and is explained with SHAP.

## Results (grouped by player — no player appears in both train and test)

| Metric (CatBoost, split seed 42) | Value |
|---|---|
| Test R² | **81.8%** |
| MAE | $2.34M |
| RMSE | $3.69M |
| Train − test gap | 11.1 pts |

Across five different split seeds, test R² ranged from **77.9% to 81.8%** (mean ≈ 79%), so
~79–82% is the fair range to quote. R² is the share of salary variance explained — not classification accuracy.

**Known limitation:** the model over-predicts the lowest-paid players (minimum / prorated
contracts) and under-predicts top earners. See the *Model performance* page in the app.

## The app

| Page | What it does |
|---|---|
| Overview | Headline metrics, model comparison |
| Player explorer | Actual vs predicted salary for any player-season, with a SHAP breakdown |
| What-if predictor | Start from a real player-season, edit stats, see the prediction move |
| Model performance | Predicted-vs-actual, error by salary tier, SHAP importance, split stability |

## Repo layout

```
app.py                 Streamlit app
pipeline.py            Feature engineering, grouped split, training (mirrors the notebook)
train_model.py         Optional: pre-train and save models/salary_model.cbm for instant start
data/                  NBA_Player_Stats_and_Salaries_2010-2025.csv
notebooks/             Full analysis: EDA, feature engineering, model comparison, tuning, SHAP
requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
python train_model.py      # optional, makes startup instant
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.12, then **Deploy**.

## Data

`NBA_Player_Stats_and_Salaries_2010-2025.csv` — per-season player stats and salaries.
Source: _add the original source / link and its license here_.

## License

MIT — see [LICENSE](LICENSE).

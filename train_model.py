"""Optional: pre-train the final model so the app starts instantly.

    python train_model.py

Writes models/salary_model.cbm — commit it to the repo. Re-run it whenever the
data or the feature pipeline changes, otherwise the app will load a stale model.
"""
import pipeline as pl

df = pl.build_features(pl.load_raw())
train_idx, test_idx = pl.group_split(df)
X, y = df[pl.FINAL_FEATURES], df["Salary"]

model = pl.train_model(X.iloc[train_idx], y.iloc[train_idx])
pl.MODEL_PATH.parent.mkdir(exist_ok=True)
model.save_model(str(pl.MODEL_PATH))

m = pl.regression_metrics(y.iloc[test_idx], model.predict(X.iloc[test_idx]))
print(f"Saved {pl.MODEL_PATH}  |  test R2={m['r2']:.4f}  MAE=${m['mae']:,.0f}  RMSE=${m['rmse']:,.0f}")

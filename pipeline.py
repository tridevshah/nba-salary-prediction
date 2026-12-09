"""Data prep, split and model training — mirrors the final pipeline in the notebook."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "NBA_Player_Stats_and_Salaries_2010-2025.csv"
MODEL_PATH = ROOT / "models" / "salary_model.cbm"

BASE_FEATURES = [
    "Year", "Age", "G", "GS", "MP", "FG", "FGA", "FG%", "3P", "3PA", "3P%",
    "2P", "2PA", "2P%", "eFG%", "FT", "FTA", "FT%", "ORB", "DRB", "TRB",
    "AST", "STL", "BLK", "TOV", "PF", "PTS",
]
LAG_COLS = ["PTS", "AST", "TRB", "MP", "G", "GS"]
FINAL_FEATURES = (
    BASE_FEATURES
    + ["Years_in_League"]
    + [f"{c}_prev" for c in LAG_COLS]
    + ["PTS_YoY_change"]
)
PCT_COLS = ["FG%", "3P%", "2P%", "eFG%", "FT%"]

MODEL_PARAMS = dict(iterations=1000, learning_rate=0.03, depth=7,
                    l2_leaf_reg=5, random_seed=42, verbose=0)


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as the notebook (lag features, career-stage, YoY change)."""
    df = raw.copy()
    df[PCT_COLS] = df[PCT_COLS].fillna(0)
    df = df.sort_values(["Player", "Year"])
    for col in LAG_COLS:
        # previous season's value; a player's first season falls back to the current value
        df[f"{col}_prev"] = df.groupby("Player")[col].shift(1).fillna(df[col])
    df["Years_in_League"] = df.groupby("Player").cumcount()
    df["PTS_YoY_change"] = df["PTS"] - df["PTS_prev"]
    return df


def group_split(df: pd.DataFrame, seed: int = 42):
    """70/30 split grouped by player, so no player appears in both train and test."""
    splitter = GroupShuffleSplit(test_size=0.3, random_state=seed)
    return next(splitter.split(df[FINAL_FEATURES], df["Salary"], groups=df["Player"]))


def train_model(X_train, y_train):
    from catboost import CatBoostRegressor
    model = CatBoostRegressor(**MODEL_PARAMS)
    model.fit(X_train, y_train)
    return model


def load_or_train(X_train, y_train):
    """Use models/salary_model.cbm if present (fast start), otherwise train from scratch."""
    from catboost import CatBoostRegressor
    if MODEL_PATH.exists():
        model = CatBoostRegressor()
        model.load_model(str(MODEL_PATH))
        return model
    return train_model(X_train, y_train)


def shap_values(model, X: pd.DataFrame):
    """Per-row SHAP contributions via CatBoost's built-in TreeSHAP (no extra dependency)."""
    from catboost import Pool
    sv = model.get_feature_importance(Pool(X), type="ShapValues")
    return sv[:, :-1], sv[:, -1]


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }

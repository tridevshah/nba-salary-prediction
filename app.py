import html

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import pipeline as pl

st.set_page_config(page_title="NBA salary model", layout="wide")

# Colour rule: orange is always the model's prediction. Blue is the neutral accent.
INK, MUTED, GRID = "#161B2E", "#5A6275", "#D5D9E2"
BLUE, ORANGE, RED = "#1B4F9C", "#E0561B", "#B8372B"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input {{ font-family: 'Barlow', 'Segoe UI', sans-serif; }}
.stApp p, .stApp li {{ font-size: 1.06rem; line-height: 1.55; }}
h1, h2, h3 {{ font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif !important; color: {INK}; letter-spacing: 0; }}
h1 {{ font-size: 3.1rem !important; font-weight: 700 !important; line-height: 1.02 !important; padding: 0 0 .6rem !important; }}
h2 {{ font-size: 2.1rem !important; font-weight: 600 !important; margin-top: 1.6rem !important; }}
h3 {{ font-size: 1.5rem !important; font-weight: 600 !important; margin-top: 1.8rem !important; }}
.block-container {{ max-width: 980px; padding-top: 3.2rem; padding-bottom: 5rem; }}
[data-testid="stHeader"] {{ background: transparent; }}
footer {{ visibility: hidden; }}
.lede {{ font-size: 1.3rem; line-height: 1.45; max-width: 40rem; color: {INK}; margin: 0 0 1.4rem; }}
.result {{ font-family: 'Barlow Condensed', sans-serif; font-size: 2rem; font-weight: 500; line-height: 1.2; max-width: 38rem; margin: .6rem 0 1.2rem; }}
.result b {{ font-weight: 700; }}
.result .m {{ color: {ORANGE}; }}
.fine {{ color: {MUTED}; font-size: .92rem; line-height: 1.45; max-width: 42rem; margin: .4rem 0 1rem; }}
.wordmark {{ font-family: 'Barlow Condensed', sans-serif; font-size: 1.7rem; font-weight: 700; line-height: 1.05; margin: .4rem 0 .3rem; }}
table.box {{ border-collapse: collapse; width: 100%; margin: .8rem 0 .4rem; font-variant-numeric: tabular-nums; }}
.box th {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 600; font-size: 1.05rem; color: {MUTED};
          text-align: right; padding: .3rem .8rem; border-bottom: 2px solid {INK}; white-space: nowrap; }}
.box td {{ text-align: right; padding: .55rem .8rem; border-bottom: 1px solid {GRID}; white-space: nowrap; }}
.box th:first-child, .box td:first-child {{ text-align: left; padding-left: .2rem; }}
.box tr.hl td {{ background: rgba(224, 86, 27, .13); font-weight: 600; }}
.stApp table.box, .stApp table.box th, .stApp table.box td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
.stApp table.box {{ border: none !important; }}
</style>
"""

NICE = {
    "Years_in_League": "Seasons in dataset", "Year": "Season", "Age": "Age", "G": "Games", "GS": "Games started",
    "MP": "Minutes", "PTS": "Points", "TRB": "Rebounds", "AST": "Assists", "STL": "Steals", "BLK": "Blocks",
    "TOV": "Turnovers", "PF": "Fouls", "FG": "Field goals", "FGA": "Field goal attempts", "FT": "Free throws",
    "FTA": "Free throw attempts", "3P": "Threes made", "3PA": "Threes attempted", "2P": "Twos made",
    "2PA": "Twos attempted", "ORB": "Offensive rebounds", "DRB": "Defensive rebounds",
    "PTS_prev": "Points last season", "AST_prev": "Assists last season", "TRB_prev": "Rebounds last season",
    "MP_prev": "Minutes last season", "G_prev": "Games last season", "GS_prev": "Starts last season",
    "PTS_YoY_change": "Change in points",
}

# From the notebook run (split by player, 70/30, seed 42).
COMPARISON = [  # model, train R2, test R2, MAE $M, RMSE $M
    ("CatBoost", 0.929, 0.818, 2.34, 3.69),
    ("LightGBM", 0.980, 0.805, 2.40, 3.82),
    ("Random forest", 0.940, 0.804, 2.43, 3.82),
    ("XGBoost", 0.998, 0.798, 2.43, 3.89),
    ("Linear regression", 0.654, 0.672, 3.46, 4.95),
    ("ElasticNet", 0.645, 0.667, 3.48, 4.99),
]
SEEDS = [(0, .9387, .7851), (1, .9379, .7823), (42, .9289, .8178), (123, .9415, .7790), (2024, .9339, .7971)]


def usd(x: float) -> str:
    return f"${x:,.0f}"


def mil(x: float) -> str:
    return f"${x / 1e6:,.2f}M"


# ------------------------------------------------------------- text helpers
def _h(text: str) -> str:
    """Escape for HTML and keep '$' from being read as LaTeX by Streamlit's markdown."""
    return html.escape(str(text), quote=False).replace("$", "&#36;")


def lede(text):
    st.markdown(f'<p class="lede">{_h(text)}</p>', unsafe_allow_html=True)


def fine(text):
    st.markdown(f'<p class="fine">{_h(text)}</p>', unsafe_allow_html=True)


def result(html_inner: str):
    st.markdown(f'<p class="result">{html_inner}</p>', unsafe_allow_html=True)


def box(header, rows, highlight=None):
    """A plain stats table, like a box score. First column is text, the rest are numbers."""
    head = "".join(f"<th>{_h(c)}</th>" for c in header)
    body = ""
    for i, r in enumerate(rows):
        cls = ' class="hl"' if i == highlight else ""
        body += f"<tr{cls}>" + "".join(f"<td>{_h(c)}</td>" for c in r) + "</tr>"
    st.markdown(f'<table class="box"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
                unsafe_allow_html=True)


# ------------------------------------------------------------- chart helpers
def show(chart, height=320):
    chart = (
        chart.properties(width="container", height=height)
        .configure_axis(gridColor=GRID, domainColor=GRID, tickColor=GRID, labelColor=MUTED, titleColor=MUTED,
                        labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
        .configure_view(stroke=None)
        .configure_legend(orient="top", title=None, labelColor=INK, labelFontSize=13)
    )
    st.altair_chart(chart, theme=None)


def bars(data: pd.DataFrame, value: str, title: str, signed: bool = False):
    color = (alt.condition(alt.datum[value] > 0, alt.value(BLUE), alt.value(RED)) if signed else alt.value(BLUE))
    chart = alt.Chart(data).mark_bar().encode(
        x=alt.X(f"{value}:Q", title=title),
        y=alt.Y("Feature:N", sort=None if signed else "-x", title=None, axis=alt.Axis(labelLimit=220)),
        color=color,
    )
    show(chart, height=26 * len(data) + 40)


# ---------------------------------------------------------------- data + model
@st.cache_data
def get_data() -> pd.DataFrame:
    return pl.build_features(pl.load_raw())


@st.cache_resource(show_spinner="Loading the model. If it has to train from scratch this takes about 30 seconds.")
def get_bundle() -> dict:
    df = get_data()
    train_idx, test_idx = pl.group_split(df)
    X, y = df[pl.FINAL_FEATURES], df["Salary"]
    model = pl.load_or_train(X.iloc[train_idx], y.iloc[train_idx])

    df = df.copy()
    df["Predicted"] = model.predict(X)
    df["Split"] = "train"
    df.loc[df.index[test_idx], "Split"] = "test"
    test, train = df[df["Split"] == "test"], df[df["Split"] == "train"]
    metrics = pl.regression_metrics(test["Salary"], test["Predicted"])
    metrics["train_r2"] = pl.regression_metrics(train["Salary"], train["Predicted"])["r2"]
    return {"df": df, "model": model, "metrics": metrics}


def pick_row(df: pd.DataFrame, key: str):
    """Player, then season (then team, if a player has two rows in one season). Returns one row."""
    players = sorted(df["Player"].unique())
    default = players.index("LeBron James") if "LeBron James" in players else 0
    c1, c2, c3 = st.columns([2, 1, 1])
    player = c1.selectbox("Player", players, index=default, key=f"{key}_player")
    rows = df[df["Player"] == player].sort_values("Year")
    years = rows["Year"].tolist()
    year = c2.selectbox("Season (the year it ended)", years, index=len(years) - 1, key=f"{key}_year")
    rows = rows[rows["Year"] == year]
    if len(rows) > 1:
        team = c3.selectbox("Team", rows["Team"].tolist(), key=f"{key}_team")
        rows = rows[rows["Team"] == team]
    return rows.iloc[0]


# ------------------------------------------------------------------------ pages
def page_results(b):
    df, m = b["df"], b["metrics"]
    st.title("Can box-score stats predict an NBA salary?")
    lede(
        f"I trained six models on {len(df):,} player-seasons from {df['Year'].min()} to {df['Year'].max()}. "
        f"The best one, CatBoost, explains about four-fifths of the variation in salary for players it never "
        f"saw, and misses by {mil(m['mae'])} on average."
    )
    st.subheader("How the models compare")
    rows = [
        [name, f"{tr:.1%}", f"{te:.1%}", f"{(tr - te) * 100:.1f} pts", f"${mae:.2f}M", f"${rmse:.2f}M"]
        for name, tr, te, mae, rmse in COMPARISON
    ]
    box(["Model", "Train R²", "Test R²", "Gap", "MAE", "RMSE"], rows, highlight=0)
    fine("Every model was scored on the same held-out players. The split is by player, so nobody appears "
         "in both the training and test sets. A big gap between train and test means the model memorised "
         "its training data.")

    st.subheader("How much to trust the headline")
    st.markdown(
        "The 81.8% above comes from one split (seed 42), which was the best of the five I tried. "
        "Across all five, CatBoost's test R² ran from 77.9% to 81.8%, so **about 79 to 82%** is the "
        "fair way to quote it. R² is the share of salary variation explained, not a classification accuracy."
    )

    st.subheader("Around the app")
    st.markdown(
        "**Look up a player** shows the model's prediction next to what a player was actually paid. "
        "**Try different stats** lets you change a player's numbers and watch the prediction move. "
        "**Where it goes wrong** covers the errors, and **Method** explains how it was built."
    )


def page_lookup(b):
    df = b["df"]
    st.title("Look up a player")
    lede("Pick a player and a season to compare the model's prediction with the salary on the contract.")
    held_out = st.checkbox("Only show players the model never saw in training", key="held_out")
    pool = df[df["Split"] == "test"] if held_out else df
    row = pick_row(pool, "lookup")

    actual, pred = row["Salary"], row["Predicted"]
    off = (pred - actual) / actual
    st.header(f"{row['Player']}, {int(row['Year'])}")
    result(
        f'The model predicts <span class="m"><b>{_h(usd(pred))}</b></span>. '
        f'{_h(row["Player"])} was paid <b>{_h(usd(actual))}</b>, so it came in <b>{abs(off):.0%} '
        f'{"low" if off < 0 else "high"}</b>.'
    )
    box(["Team", "Age", "Games", "Starts", "Minutes", "Points", "Rebounds", "Assists"],
        [[row["Team"], int(row["Age"]), int(row["G"]), int(row["GS"]), f"{row['MP']:.1f}",
          f"{row['PTS']:.1f}", f"{row['TRB']:.1f}", f"{row['AST']:.1f}"]])
    fine("Per-game averages for that season, which are the inputs the model saw."
         + (" This player was held out of training, so this is a fair test."
            if row["Split"] == "test" else
            " This player was in the training data, so the prediction is flattered. "
            "Tick the box above to pick from players the model never saw."))

    st.subheader("Every season in the data")
    hist = df[df["Player"] == row["Player"]].sort_values("Year")
    long = pd.concat([
        pd.DataFrame({"Year": hist["Year"], "Series": "Actual", "Salary": hist["Salary"] / 1e6}),
        pd.DataFrame({"Year": hist["Year"], "Series": "Model", "Salary": hist["Predicted"] / 1e6}),
    ])
    line = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Salary:Q", title="Salary in millions of dollars"),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual", "Model"], range=[INK, ORANGE])),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=["Actual", "Model"], range=[[1, 0], [6, 4]]),
                                  legend=None),
    )
    show(line, height=300)

    st.subheader("What pushed this prediction up or down")
    X = pd.DataFrame([row[pl.FINAL_FEATURES].astype(float)])
    sv, base = pl.shap_values(b["model"], X)
    contrib = pd.DataFrame({"Feature": [NICE.get(f, f) for f in pl.FINAL_FEATURES], "Contribution": sv[0] / 1e6})
    top = contrib.reindex(contrib["Contribution"].abs().sort_values(ascending=False).index).head(10)
    bars(top, "Contribution", "Effect on predicted salary, millions of dollars", signed=True)
    fine(f"These are SHAP values. Blue bars raised the prediction and red bars lowered it, measured from the "
         f"model's average prediction of {mil(base[0])}.")


def page_whatif(b):
    df = b["df"]
    st.title("Try different stats")
    lede("Start from a real season, then change the numbers. Everything you leave alone, like shooting "
         "percentages, stays as it was in that season, so extreme edits can describe a player who couldn't exist.")
    row = pick_row(df, "whatif")
    uid = f"{row['Player']}_{row['Year']}_{row['Team']}"
    out = st.container()

    def f(col, lo, hi, step, label, **kw):
        if step == 1:  # whole-number stats get int sliders so they show 2025, not 2025.00
            val = int(np.clip(round(row[col]), lo, hi))
            return st.slider(label, int(lo), int(hi), val, 1, key=f"{col}_{uid}", **kw)
        val = float(np.clip(row[col], lo, hi))
        return st.slider(label, float(lo), float(hi), val, step, key=f"{col}_{uid}", **kw)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("The player")
        age = f("Age", 18, 45, 1, "Age")
        seasons = f("Years_in_League", 0, 15, 1, "Seasons in dataset so far",
                    help="Counts seasons since 2010 in this dataset, not true career length.")
        year = f("Year", 2010, 2025, 1, "Season (the year it ended)")
    with c2:
        st.subheader("This season")
        games = f("G", 1, 82, 1, "Games played")
        starts = st.slider("Games started", 0, int(games), int(min(row["GS"], games)), 1, key=f"GS_{uid}")
        mp = f("MP", 0, 48, 0.1, "Minutes per game")
        pts = f("PTS", 0, 40, 0.1, "Points per game")
        trb = f("TRB", 0, 18, 0.1, "Rebounds per game")
        ast = f("AST", 0, 14, 0.1, "Assists per game")
    with c3:
        st.subheader("Last season")
        pts_prev = f("PTS_prev", 0, 40, 0.1, "Points per game")
        mp_prev = f("MP_prev", 0, 48, 0.1, "Minutes per game")

    x = row[pl.FINAL_FEATURES].astype(float).copy()
    x["Age"], x["Years_in_League"], x["Year"] = age, seasons, year
    x["G"], x["GS"], x["MP"], x["PTS"], x["TRB"], x["AST"] = games, starts, mp, pts, trb, ast
    x["PTS_prev"], x["MP_prev"] = pts_prev, mp_prev
    x["PTS_YoY_change"] = pts - pts_prev
    pred = float(b["model"].predict(pd.DataFrame([x])[pl.FINAL_FEATURES])[0])

    with out:
        result(f'With these stats the model predicts <span class="m"><b>{_h(usd(pred))}</b></span>.')
        fine(f"For the original {int(row['Year'])} season of {row['Player']} it predicted "
             f"{usd(row['Predicted'])}, and he was paid {usd(row['Salary'])}.")


def page_errors(b):
    df, model = b["df"], b["model"]
    test = df[df["Split"] == "test"].copy()
    st.title("Where it goes wrong")
    lede("A single score hides the cases a model gets wrong. Everything here uses players held out of training.")

    st.subheader("Predicted against actual")
    pts = pd.DataFrame({"Actual": test["Salary"] / 1e6, "Predicted": test["Predicted"] / 1e6})
    mx = float(pts.to_numpy().max())
    dots = alt.Chart(pts).mark_circle(opacity=0.35, size=28, color=ORANGE).encode(
        x=alt.X("Actual:Q", title="Actual salary, millions of dollars"),
        y=alt.Y("Predicted:Q", title="Predicted salary, millions of dollars"))
    diag = alt.Chart(pd.DataFrame({"a": [0, mx], "b": [0, mx]})).mark_line(color=INK, strokeDash=[5, 4]).encode(
        x="a:Q", y="b:Q")
    show(dots + diag, height=380)
    fine("A perfect model would put every dot on the dashed line. Most of the biggest contracts sit below it, "
         "which means the model under-predicts top earners.")

    st.subheader("Error by salary tier")
    test["Pct"] = (test["Predicted"] - test["Salary"]) / test["Salary"] * 100
    test["Miss"] = (test["Predicted"] - test["Salary"]).abs()
    test["Tier"] = pd.qcut(test["Salary"], 5, labels=["Lowest 20%", "Next 20%", "Middle 20%", "Next 20% up", "Highest 20%"])
    g = test.groupby("Tier", observed=True).agg(
        actual=("Salary", "mean"), pred=("Predicted", "mean"), pct=("Pct", "median"), miss=("Miss", "mean"))
    box(["Salary tier", "Average salary", "Average prediction", "Median error", "Average miss"],
        [[t, mil(r.actual), mil(r.pred), f"{r.pct:+.0f}%", mil(r.miss)] for t, r in g.iterrows()])
    fine("A positive error means the model guessed too high. It over-predicts the lowest-paid players, such as "
         "minimum and part-season contracts, and under-predicts the highest paid. That is a common problem "
         "when salaries are this skewed.")

    st.subheader("What the model relies on")
    sv, _ = pl.shap_values(model, test[pl.FINAL_FEATURES])
    imp = pd.DataFrame({"Feature": [NICE.get(f, f) for f in pl.FINAL_FEATURES],
                        "Importance": np.abs(sv).mean(axis=0) / 1e6})
    bars(imp.nlargest(15, "Importance"), "Importance", "Average effect on predictions, millions of dollars")
    fine("Seasons in dataset counts years since 2010 in this data, not real career length, so for veterans "
         "it partly measures how long they have been in the dataset.")

    st.subheader("How much the score depends on the split")
    box(["Split seed", "Train R²", "Test R²", "Gap"],
        [[s, f"{tr:.1%}", f"{te:.1%}", f"{(tr - te) * 100:.1f} pts"] for s, tr, te in SEEDS], highlight=2)
    fine("Which players land in the test set moves the score by about four points. These five runs are from the notebook.")


def page_method(_):
    st.title("Method")
    st.subheader("Features")
    st.markdown(
        "Season box-score stats (games, minutes, points, rebounds, assists, shooting splits and so on), "
        "plus the same stats from the player's previous season, the change in points from last year, "
        "and how many seasons the player has appeared in the dataset."
    )
    st.subheader("Evaluation")
    st.markdown(
        "The data is split 70/30 by player with scikit-learn's `GroupShuffleSplit`. Early experiments used a "
        "random split, which lets the same player show up in both sets and inflates the score, so the final "
        "numbers all use the grouped split. I compared CatBoost, XGBoost, LightGBM, a random forest, "
        "ElasticNet and plain linear regression. CatBoost won on test R², MAE and RMSE."
    )
    st.subheader("Final model")
    st.markdown(
        "CatBoost with 1000 iterations, depth 7, learning rate 0.03 and L2 regularisation of 5. "
        "A log-transformed salary target helped the low-salary tiers but hurt overall accuracy, so I kept the "
        "raw target. Position added nothing and was dropped."
    )
    st.subheader("Limits")
    st.markdown(
        "- Salary is set by contract negotiations, draft position, injuries and cap space, none of which are in the data.\n"
        "- Relative errors are large for low-salary players.\n"
        "- Players that were in the training data get flattering predictions in the lookup page."
    )


PAGES = {
    "Results": page_results,
    "Look up a player": page_lookup,
    "Try different stats": page_whatif,
    "Where it goes wrong": page_errors,
    "Method": page_method,
}


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    bundle = get_bundle()
    st.sidebar.markdown('<div class="wordmark">NBA salary model</div>', unsafe_allow_html=True)
    st.sidebar.markdown('<p class="fine">Predicting pay from player stats, 2010 to 2025.</p>', unsafe_allow_html=True)
    choice = st.sidebar.radio("Pages", list(PAGES), label_visibility="collapsed")
    PAGES[choice](bundle)


if __name__ == "__main__":
    main()
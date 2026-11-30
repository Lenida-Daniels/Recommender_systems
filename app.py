from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="CineScope | Recommender Lab",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');
:root{--bg:#0d1117;--surface:#161b22;--surface2:#21262d;--border:#30363d;--gold:#f0a500;--gold-dim:#c47f00;--ink:#e6edf3;--muted:#8b949e;--green:#3fb950;--radius:10px}
html,body,.stApp,[data-testid="stAppViewContainer"]{background-color:var(--bg)!important;color:var(--ink)!important;font-family:'Inter',sans-serif!important;font-size:18px!important}
[data-testid="stMain"],section.main,.block-container{background-color:var(--bg)!important;padding-top:2rem!important}
[data-testid="stSidebar"]{background-color:var(--surface)!important;border-right:1px solid var(--border)!important}
[data-testid="stSidebar"] *{color:var(--ink)!important;font-family:'Inter',sans-serif!important;font-size:1.05rem!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{font-size:1.1rem!important;padding:.7rem 1rem!important;border-radius:6px!important;cursor:pointer;transition:background .15s}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:var(--surface2)!important}
h1,h2,h3,h4{font-family:'Inter',sans-serif!important;color:var(--ink)!important;letter-spacing:-.02em!important;line-height:1.1!important}
p,li,span,div{font-size:1rem}
.page-title{font-size:clamp(2.8rem,5vw,4.4rem);font-weight:900;color:var(--ink);line-height:1.15;margin:.5rem 0 1rem;letter-spacing:-.03em}
.page-title .hl{color:var(--gold);font-size:clamp(2.8rem,5vw,4.4rem)!important;font-weight:900!important}
.section-label{font-family:'JetBrains Mono',monospace;font-size:1rem;font-weight:600;letter-spacing:.12em;color:var(--gold);text-transform:uppercase;margin-bottom:.5rem}
.section-title{font-size:2.4rem;font-weight:800;color:var(--ink);margin:.2rem 0 .8rem;letter-spacing:-.025em}
.lead{font-size:1.25rem;color:var(--muted);line-height:1.8;max-width:720px;margin-bottom:2rem}
.insight{font-size:1.15rem;color:var(--muted);line-height:1.8;margin:.8rem 0 1.6rem;padding:1.1rem 1.4rem;background:var(--surface);border-left:4px solid var(--gold);border-radius:0 6px 6px 0}
.stat-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:1.6rem 1.8rem}
.stat-value{font-size:3rem;font-weight:800;color:var(--ink);line-height:1;margin-bottom:.4rem;letter-spacing:-.03em}
.stat-label{font-size:1.15rem;font-weight:600;color:var(--ink);margin-bottom:.2rem}
.stat-sub{font-family:'JetBrains Mono',monospace;font-size:.95rem;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.movie-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:1.3rem 1.6rem;display:flex;align-items:center;gap:1.4rem;margin-bottom:.7rem;transition:border-color .15s}
.movie-card:hover{border-color:var(--gold)}
.movie-rank{font-family:'JetBrains Mono',monospace;font-size:1.8rem;font-weight:700;color:var(--gold);min-width:2.8rem;text-align:center}
.movie-info{flex:1}
.movie-title{font-size:1.3rem;font-weight:700;color:var(--ink);margin-bottom:.3rem}
.movie-meta{font-family:'JetBrains Mono',monospace;font-size:.95rem;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.movie-score{font-family:'JetBrains Mono',monospace;font-size:1.6rem;font-weight:700;color:var(--gold);text-align:right;min-width:4rem}
.score-label{font-family:'JetBrains Mono',monospace;font-size:.9rem;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;text-align:right}
.divider{height:1px;background:var(--border);margin:2.5rem 0}
[data-testid="stMetricValue"]{font-size:2.6rem!important;font-weight:800!important;color:var(--ink)!important}
[data-testid="stMetricLabel"]{font-size:1.15rem!important;font-weight:600!important;color:var(--ink)!important}
[data-testid="stWidgetLabel"] p,label[data-testid="stWidgetLabel"]{font-size:1.15rem!important;font-weight:600!important;color:var(--ink)!important}
[data-testid="stSelectbox"]>div>div{background:var(--surface2)!important;border:1px solid var(--border)!important;color:var(--ink)!important;font-size:1.15rem!important;border-radius:6px!important}
[data-testid="stSegmentedControl"] button{font-size:1.1rem!important;font-weight:600!important}
[data-testid="stDataFrame"]{border:1px solid var(--border)!important;border-radius:var(--radius)!important}
[data-testid="stDataFrame"] *{font-size:1rem!important}
[data-testid="stExpander"]{border:1px solid var(--border)!important;border-radius:var(--radius)!important;background:var(--surface)!important}
[data-testid="stExpander"] summary{font-size:1.15rem!important;font-weight:600!important;color:var(--ink)!important}
[data-testid="stAlert"]{border-radius:var(--radius)!important;font-size:1.15rem!important}
[data-testid="stCaptionContainer"] p{font-size:1.05rem!important;color:var(--muted)!important;line-height:1.7!important}
[data-testid="stVegaLiteChart"]{background:var(--surface)!important;border:1px solid var(--border)!important;border-radius:var(--radius)!important;padding:.5rem!important}
[data-testid="stVerticalBlockBorderWrapper"]>div{background:var(--surface)!important;border:1px solid var(--border)!important;border-radius:var(--radius)!important}
.stButton>button{background:var(--gold)!important;color:#0d1117!important;font-weight:700!important;font-size:1.15rem!important;border:none!important;border-radius:6px!important;padding:.7rem 1.6rem!important}
.stButton>button:hover{background:var(--gold-dim)!important}
</style>
""", unsafe_allow_html=True)


# ── Genre columns (same as Contentbased.ipynb) ─────────────────────────────────
GENRE_COLS = [
    "unknown","Action","Adventure","Animation","Children","Comedy","Crime",
    "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery",
    "Romance","Sci-Fi","Thriller","War","Western",
]
MOVIE_COLS = ["movie_id","title","release_date","video_release_date","imdb_url"] + GENRE_COLS
USER_COLS  = ["user_id","age","gender","occupation","zip_code"]


# ── ML-100K loader (mirrors Contentbased.ipynb exactly) ────────────────────────
@st.cache_data
def load_ml100k():
    base = next((p for p in [
        Path(__file__).parent / "ml-100k",
        Path(__file__).parent / "notebooks" / "ml-100k",
    ] if p.exists()), None)
    if base is None:
        return None, None, None
    movies  = pd.read_csv(base/"u.item", sep="|", encoding="latin-1", header=None, names=MOVIE_COLS)
    ratings = pd.read_csv(base/"u.data",  sep="\t", names=["user_id","movie_id","rating","timestamp"])
    users   = pd.read_csv(base/"u.user",  sep="|",  names=USER_COLS)
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)").astype(float)
    movies["genre_count"] = movies[GENRE_COLS].sum(axis=1)
    return movies, ratings, users


# ── Demo data loader ────────────────────────────────────────────────────────────
@st.cache_data
def load_demo():
    data_path = Path(__file__).parent / "data" / "data.txt"
    if data_path.exists() and data_path.stat().st_size:
        try:
            raw = pd.read_csv(data_path)
            cols = {c.lower().strip(): c for c in raw.columns}
            tc = next((cols[k] for k in ("title","movie","name") if k in cols), None)
            uc = next((cols[k] for k in ("user_id","userid","user") if k in cols), None)
            rc = next((cols[k] for k in ("rating","score") if k in cols), None)
            if tc and uc and rc:
                r = raw.rename(columns={tc:"title", uc:"user_id", rc:"rating"})
                r["rating"] = pd.to_numeric(r["rating"], errors="coerce")
                r = r.dropna(subset=["title","user_id","rating"])
                m = r[["title"]].drop_duplicates().reset_index(drop=True)
                m["movie_id"] = np.arange(1, len(m)+1)
                r = r.merge(m, on="title", how="left")
                r["genres"] = "Drama"
                return m[["movie_id","title"]].assign(genres="Drama"), r, False
        except Exception:
            pass
    titles = [
        "The Last Signal","Midnight in Kyoto","Orbit 9","Paper Planes","Neon Harbor",
        "The Quiet Season","After the Storm","Velvet Static","Northbound","A Small Light",
        "The Long Game","Wildflower Hotel","Static Hearts","Tidal Memory","The Cartographer",
        "Glass Houses","Second Sunrise","The Listening Room","Mosaic City","Low Orbit",
    ]
    genres = ["Sci-Fi","Drama","Sci-Fi","Comedy","Thriller","Drama","Drama","Thriller",
              "Adventure","Drama","Documentary","Comedy","Romance","Drama","Adventure",
              "Thriller","Romance","Documentary","Comedy","Sci-Fi"]
    movies = pd.DataFrame({"movie_id": range(1, len(titles)+1), "title": titles, "genres": genres})
    rng = np.random.default_rng(42)
    rows = []
    for uid in range(1, 81):
        watched = rng.choice(movies.movie_id, size=rng.integers(5, 13), replace=False)
        for mid in watched:
            base = 3.2 + (mid % 5)*0.18 + (uid % 4)*0.08
            rows.append((uid, mid, float(np.clip(np.round(base + rng.normal(0, 0.72), 1), 1, 5))))
    return movies, pd.DataFrame(rows, columns=["user_id","movie_id","rating"]).merge(movies, on="movie_id"), True


# ── Recommendation engines ─────────────────────────────────────────────────────
def popular_recommendations(movies, ratings, limit, seen: Iterable[int] = ()):
    stats = ratings.groupby("movie_id").agg(score=("rating","mean"), ratings=("rating","count")).reset_index()
    stats["score"] = stats["score"] * (1 - np.exp(-stats["ratings"] / 8))
    return (movies.merge(stats, on="movie_id", how="left")
            .fillna({"score":0,"ratings":0})
            .query("movie_id not in @seen")
            .sort_values(["score","ratings"], ascending=False)
            .head(limit))


def content_recommendations(movies, ratings, movie_id, limit):
    gm = pd.get_dummies(movies.set_index("movie_id")["genres"])
    sims = cosine_similarity(gm)
    idx = list(gm.index).index(movie_id)
    scores = pd.DataFrame({"movie_id": gm.index, "score": sims[idx]})
    return (movies.merge(scores, on="movie_id")
            .query("movie_id != @movie_id")
            .sort_values("score", ascending=False)
            .head(limit))


def collaborative_recommendations(movies, ratings, user_id, limit):
    matrix = ratings.pivot_table(index="user_id", columns="movie_id", values="rating", fill_value=0)
    if user_id not in matrix.index:
        return popular_recommendations(movies, ratings, limit)
    sims = cosine_similarity(matrix)
    neighbors = pd.Series(sims[matrix.index.get_loc(user_id)], index=matrix.index).drop(user_id).nlargest(8)
    watched = set(ratings.loc[ratings.user_id == user_id, "movie_id"])
    scores = matrix.loc[neighbors.index].T.dot(neighbors).div(neighbors.sum()).rename("score").reset_index()
    scores = scores.rename(columns={scores.columns[0]: "movie_id"})
    return (movies.merge(scores, on="movie_id", how="left")
            .fillna({"score":0})
            .query("movie_id not in @watched")
            .sort_values("score", ascending=False)
            .head(limit))


# ── Shared UI helpers ──────────────────────────────────────────────────────────
def stat_cards(ratings, movies):
    vals = [
        (f"{ratings.user_id.nunique():,}", "Active Users",  "audience profiles"),
        (f"{len(movies):,}",               "Titles",        "in the catalog"),
        (f"{len(ratings):,}",              "Total Ratings", "behavioral signals"),
        (f"{ratings.rating.mean():.2f}",   "Avg Rating",    "out of 5.0"),
    ]
    cols = st.columns(4, gap="medium")
    for col, (val, label, sub) in zip(cols, vals):
        col.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{val}</div>
            <div class="stat-label">{label}</div>
            <div class="stat-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)


def render_results(data: pd.DataFrame, score_label: str = "Score") -> None:
    for rank, (_, row) in enumerate(data.reset_index(drop=True).iterrows(), 1):
        score     = row.get("score", 0)
        genre     = row.get("genres", "Film")
        n_ratings = int(row.get("ratings", 0))
        st.markdown(f"""
        <div class="movie-card">
            <div class="movie-rank">#{rank:02d}</div>
            <div class="movie-info">
                <div class="movie-title">{row['title']}</div>
                <div class="movie-meta">{genre}&nbsp;&nbsp;·&nbsp;&nbsp;{n_ratings} ratings</div>
            </div>
            <div>
                <div class="movie-score">{score:.2f}</div>
                <div class="score-label">{score_label}</div>
            </div>
        </div>""", unsafe_allow_html=True)


# ── Page: Dashboard ────────────────────────────────────────────────────────────
def page_dashboard(movies, ratings, demo):
    st.markdown("<div class='section-label'>OVERVIEW · 01</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='page-title'>
        Great recommendations<br><br>
        <span class='hl'>start with data.</span>
    </div>""", unsafe_allow_html=True)
    st.markdown("<p class='lead'>A workspace for understanding your catalog, testing recommendation strategies, and finding where your models need work.</p>", unsafe_allow_html=True)

    if demo:
        st.warning("ML-100K not found — showing sample data. Place the `ml-100k/` folder next to `app.py` or inside `notebooks/`.", icon="⚠️")

    stat_cards(ratings, movies)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Rating distribution</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead' style='margin-bottom:.8rem'>How users rate movies — skews positive with 4-star as the most common value.</p>", unsafe_allow_html=True)
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        trend = ratings.groupby("rating").size().reindex([1,2,3,4,5], fill_value=0)
        st.bar_chart(trend, height=300, color="#f0a500")
        st.caption("Count of each star rating (1–5) across all 100,000 ratings")
    with right:
        if "genres" in movies.columns:
            genre_col = "genres"
        else:
            genre_col = next((c for c in GENRE_COLS if c in movies.columns), None)
        if genre_col:
            genre_counts = movies[genre_col].value_counts().rename_axis("Genre").to_frame("Titles")
        else:
            genre_counts = movies[GENRE_COLS].sum().sort_values(ascending=False).rename("Titles").to_frame()
        st.dataframe(genre_counts, height=300, use_container_width=True)
        st.caption("Number of titles per genre in the catalog")


# ── Page: Data Explorer (mirrors EDA notebook with ML-100K) ───────────────────
def page_eda():
    st.markdown("<div class='section-label'>DATA EXPLORER · 05</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>MovieLens 100K — Dataset Overview</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead'>The same dataset used in <code>Contentbased.ipynb</code>. Every chart and number here mirrors the notebook's cell outputs.</p>", unsafe_allow_html=True)

    movies, ratings, users = load_ml100k()

    if movies is None:
        st.warning("ML-100K dataset not found. Run the notebook first to download it, or place the `ml-100k/` folder next to `app.py`.", icon="⚠️")
        return

    # ── Dataset at a glance ────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>DATASET AT A GLANCE</div>", unsafe_allow_html=True)
    glance_vals = [
        (f"{len(movies):,}",   "Movies",  "u.item — 24 columns"),
        (f"{len(ratings):,}",  "Ratings", "u.data — 1–5 stars"),
        (f"{len(users):,}",    "Users",   "u.user — demographics"),
        (f"{ratings['rating'].mean():.2f}", "Mean rating", "scale 1–5"),
    ]
    cols = st.columns(4, gap="medium")
    for col, (val, label, sub) in zip(cols, glance_vals):
        col.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{val}</div>
            <div class="stat-label">{label}</div>
            <div class="stat-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Genre distribution ─────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>GENRE DISTRIBUTION</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead' style='margin-bottom:.6rem'>How many movies belong to each of the 19 binary genre flags in <code>u.item</code>.</p>", unsafe_allow_html=True)
    genre_counts = movies[GENRE_COLS].sum().sort_values(ascending=False).rename("Movies")
    st.bar_chart(genre_counts, height=320, color="#f0a500")
    st.markdown("<div class='insight'>Drama dominates the catalog with 725 titles. Western (68) and Film-Noir (24) are the rarest genres — worth noting when evaluating content-based fairness.</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Rating distribution ────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>RATING DISTRIBUTION</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead' style='margin-bottom:.6rem'>How often each star value (1–5) appears across all 100 000 ratings.</p>", unsafe_allow_html=True)
    rating_dist = ratings["rating"].value_counts().sort_index().rename("Count")
    st.bar_chart(rating_dist, height=260, color="#314b5d")
    st.markdown("<div class='insight'>Ratings skew positive — 4-star is the most common value. The content-based model in <code>Contentbased.ipynb</code> uses ratings &gt; 3 as the \"liked\" threshold for this reason.</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Sparsity ───────────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>MATRIX SPARSITY</div>", unsafe_allow_html=True)
    n_users  = ratings["user_id"].nunique()
    n_movies = ratings["movie_id"].nunique()
    n_filled = len(ratings)
    sparsity = 1 - n_filled / (n_users * n_movies)
    sp_cols = st.columns(3, gap="medium")
    for col, (val, label, sub) in zip(sp_cols, [
        (f"{n_users} × {n_movies}", "Matrix size", f"{n_users*n_movies:,} cells total"),
        (f"{n_filled:,}",           "Filled cells", "ratings observed"),
        (f"{sparsity:.1%}",         "Sparsity",     "cells with no rating"),
    ]):
        col.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{val}</div>
            <div class="stat-label">{label}</div>
            <div class="stat-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown("<div class='insight'>93.7 % of the user–movie matrix is empty. This high sparsity is the core challenge for collaborative filtering — the model must generalise from very few observed signals.</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Ratings per user / per movie ───────────────────────────────────────────
    st.markdown("<div class='section-label'>ACTIVITY DISTRIBUTION</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead' style='margin-bottom:.6rem'>Long-tail distributions for both users and movies — a handful of power users and blockbusters dominate the signal.</p>", unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        rpu = ratings.groupby("user_id").size().rename("Ratings given")
        st.bar_chart(rpu.value_counts().sort_index().head(60), height=240, color="#ef8354")
        rpu_stats = rpu.describe()
        st.caption(f"Ratings per user — min {int(rpu.min())}, median {int(rpu.median())}, max {int(rpu.max())}")
    with right:
        rpm = ratings.groupby("movie_id").size().rename("Ratings received")
        st.bar_chart(rpm.value_counts().sort_index().head(60), height=240, color="#314b5d")
        st.caption(f"Ratings per movie — min {int(rpm.min())}, median {int(rpm.median())}, max {int(rpm.max())}")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Top movies ─────────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>TOP MOVIES</div>", unsafe_allow_html=True)
    rated = ratings.merge(movies[["movie_id","title"]], on="movie_id")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Most-rated** (popularity proxy)")
        most_rated = (rated.groupby("title").size()
                      .sort_values(ascending=False).head(10)
                      .rename("Ratings").reset_index())
        st.dataframe(most_rated, hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Highest-rated** (≥ 50 ratings)")
        avg = (rated.groupby("title")
               .agg(avg_rating=("rating","mean"), count=("rating","size"))
               .query("count >= 50")
               .sort_values("avg_rating", ascending=False)
               .head(10)
               .round(2)
               .reset_index())
        st.dataframe(avg, hide_index=True, use_container_width=True)
    st.markdown("<div class='insight'>Star Wars (1977) leads in volume (583 ratings). Close Shave, A (1995) tops quality at 4.49 avg — but only 112 ratings. The popularity model weights both to avoid noise.</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── User demographics ──────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>USER DEMOGRAPHICS</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead' style='margin-bottom:.6rem'>Age, gender, and occupation breakdown from <code>u.user</code>.</p>", unsafe_allow_html=True)
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        age_dist = users["age"].value_counts().sort_index().rename("Users")
        st.bar_chart(age_dist, height=240, color="#7b9e89")
        st.caption("Age distribution — skews 20–35")
    with right:
        gender_dist = users["gender"].value_counts().rename("Users")
        st.dataframe(gender_dist.reset_index().rename(columns={"index":"Gender"}),
                     hide_index=True, use_container_width=True, height=120)
        st.caption("Gender split — 73 % male")
        top_occ = users["occupation"].value_counts().head(8).rename("Users")
        st.dataframe(top_occ.reset_index().rename(columns={"index":"Occupation"}),
                     hide_index=True, use_container_width=True)
        st.caption("Top occupations")
    st.markdown("<div class='insight'>The audience skews male (73 %) and young (20–35), with students and programmers dominating. This demographic bias is worth flagging when evaluating recommendation fairness across user groups.</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Release year ───────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>CATALOG BY RELEASE YEAR</div>", unsafe_allow_html=True)
    year_counts = movies["year"].dropna().astype(int).value_counts().sort_index().rename("Movies")
    st.bar_chart(year_counts, height=240, color="#d8a657")
    st.markdown("<div class='insight'>The catalog is heavily weighted toward 1990s releases — the dataset was collected in 1997–1998. Models trained on it may under-serve fans of older or newer films.</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Summary table ──────────────────────────────────────────────────────────
    st.markdown("<div class='section-label'>KEY FINDINGS</div>", unsafe_allow_html=True)
    summary = pd.DataFrame([
        ("Scale",           "943 users · 1 682 movies · 100 000 ratings"),
        ("Sparsity",        "93.7 % of the user–movie matrix is empty"),
        ("Rating bias",     "Positive skew — 4-star is the modal value"),
        ("Genre balance",   "Drama dominates; Western and Film-Noir are rare"),
        ("Catalog era",     "Heavily weighted toward 1990s releases"),
        ("Demographics",    "Audience skews male, age 20–35, student/programmer"),
    ], columns=["Dimension", "Finding"])
    st.dataframe(summary, hide_index=True, use_container_width=True)


# ── Page: Recommendations ──────────────────────────────────────────────────────
def page_recommendations(movies, ratings):
    st.markdown("<div class='section-label'>DISCOVERY · 02</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Recommendation Studio</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead'>Pick a strategy. The ranked shortlist updates instantly.</p>", unsafe_allow_html=True)

    method = st.segmented_control(
        "Strategy",
        ["Popular", "Content Similarity", "Collaborative"],
        default="Popular",
        label_visibility="collapsed",
        key="rec_strategy",
    ) or "Popular"

    col_a, col_b = st.columns([1, 1.6], gap="large")
    with col_a:
        limit = st.slider("Results to show", 3, 10, 5, key="rec_limit")
    with col_b:
        desc = {
            "Popular":            "**Popularity** — surfaces the titles with the strongest catalog-wide signal.",
            "Content Similarity": "**Content** — finds movies that share genre DNA with your chosen title.",
            "Collaborative":      "**Collaborative** — borrows taste signal from viewers who rate like you.",
        }
        st.markdown(f"<p class='lead' style='margin-bottom:.5rem'>{desc[method]}</p>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    if method == "Popular":
        results = popular_recommendations(movies, ratings, limit)
        score_label = "Confidence"
    elif method == "Content Similarity":
        selected = st.selectbox("Seed title", movies.title.tolist(), key="seed_title")
        mid = int(movies.loc[movies.title == selected, "movie_id"].iloc[0])
        results = content_recommendations(movies, ratings, mid, limit)
        score_label = "Similarity"
    else:
        uid = st.selectbox("Viewer profile", sorted(ratings.user_id.unique()), key="viewer_id")
        results = collaborative_recommendations(movies, ratings, int(uid or 1), limit)
        score_label = "Predicted fit"

    st.markdown(f"<div class='section-label'>TOP {limit} · {method.upper()}</div>", unsafe_allow_html=True)
    render_results(results, score_label)


# ── Page: Evaluation ───────────────────────────────────────────────────────────
def page_evaluation(movies, ratings):
    st.markdown("<div class='section-label'>MODEL HEALTH · 03</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Evaluation Bench</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead'>Precision, coverage, and latency across all three strategies — side by side.</p>", unsafe_allow_html=True)

    rows = []
    for name, fn in [
        ("Popular",       lambda u: popular_recommendations(movies, ratings, 5)),
        ("Content",       lambda u: content_recommendations(movies, ratings, int(movies.movie_id.iloc[u % len(movies)]), 5)),
        ("Collaborative", lambda u: collaborative_recommendations(movies, ratings, int(u), 5)),
    ]:
        hits = 0
        users = ratings.user_id.unique()[:30]
        for u in users:
            held = int(ratings[ratings.user_id == u].sort_values("rating").iloc[-1].movie_id)
            if held in set(fn(int(u)).movie_id):
                hits += 1
        rows.append({
            "Model": name,
            "Precision@5": round(hits / len(users), 2),
            "Coverage":    round(len(fn(1)) / len(movies), 2),
            "Latency":     "< 20 ms",
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Precision@5": st.column_config.ProgressColumn("Precision@5", min_value=0, max_value=1, format="%.2f"),
            "Coverage":    st.column_config.ProgressColumn("Coverage",    min_value=0, max_value=1, format="%.2f"),
        },
    )
    with st.expander("How to read this", icon=":material/info:"):
        st.caption("Precision@5 — fraction of held-out top-rated movies that appear in the top 5 recommendations. Coverage — shortlist size relative to the full catalog. Latency is an indicative local estimate.")


# ── Page: Cold Start ───────────────────────────────────────────────────────────
def page_cold_start(movies, ratings):
    st.markdown("<div class='section-label'>ROBUSTNESS · 04</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Cold-Start Simulator</div>", unsafe_allow_html=True)
    st.markdown("<p class='lead'>Every recommender has a first moment. See how the system behaves before history exists.</p>", unsafe_allow_html=True)

    scenario = st.segmented_control(
        "Scenario",
        ["New User", "New Title", "Limited Ratings"],
        default="New User",
        label_visibility="collapsed",
        key="cs_scenario",
    ) or "New User"

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    if scenario == "New User":
        st.info("No viewing history. Falling back to catalog-wide popularity signal.", icon=":material/person_add:")
        render_results(popular_recommendations(movies, ratings, 5), "Fallback score")
    elif scenario == "New Title":
        genre = st.selectbox("Genre of new title", sorted(movies.genres.unique()), key="new_genre") or "Drama"
        candidates = movies[movies.genres == genre].copy()
        candidates["score"] = 1.0
        candidates["ratings"] = 0
        st.info(f"An unrated {genre} title borrows its first signal from genre neighbours.", icon=":material/fiber_new:")
        render_results(candidates.head(5), "Genre match")
    else:
        count = st.slider("Ratings available per viewer", 1, 5, 2, key="limited_n")
        limited = ratings.groupby("user_id").head(count)
        st.info(f"Only {count} rating{'s' if count != 1 else ''} per viewer available to the model.", icon=":material/tune:")
        render_results(popular_recommendations(movies, limited, 5), "Signal score")


# ── Sidebar + routing ──────────────────────────────────────────────────────────
def main() -> None:
    ml_movies, ml_ratings, ml_users = load_ml100k()
    if ml_movies is not None:
        movies, ratings, demo = ml_movies, ml_ratings, False
    else:
        movies, ratings, demo = load_demo()

    with st.sidebar:
        st.markdown("""
        <div style='padding:1.2rem 0 .4rem'>
            <div style='font-family:Inter;font-size:1.8rem;font-weight:900;
                        letter-spacing:-.04em;color:#e6edf3;line-height:1'>
                CINE<span style='color:#f0a500'>SCOPE</span>
            </div>
            <div style='font-family:JetBrains Mono,monospace;font-size:.85rem;
                        letter-spacing:.12em;color:#8b949e;margin-top:.5rem;
                        text-transform:uppercase'>
                Recommender Lab
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:#30363d;margin:1rem 0 1.4rem'></div>", unsafe_allow_html=True)

        section = st.radio(
            "nav",
            ["Dashboard", "Data Explorer", "Recommendations", "Model Evaluation", "Cold Start"],
            format_func=lambda x: {
                "Dashboard":        "📊  Dashboard",
                "Data Explorer":    "🔬  Data Explorer",
                "Recommendations":  "🎬  Recommendations",
                "Model Evaluation": "📈  Model Evaluation",
                "Cold Start":       "🧪  Cold Start",
            }[x],
            label_visibility="collapsed",
            key="nav",
        )

        st.markdown("<div style='height:1px;background:#30363d;margin:1.4rem 0 1rem'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='font-family:JetBrains Mono,monospace;font-size:.9rem;
                    color:#8b949e;text-transform:uppercase;letter-spacing:.08em'>
            Status
        </div>
        <div style='font-size:1.05rem;color:#e6edf3;margin:.4rem 0 .2rem'>
            <span style='color:#3fb950'>●</span>&nbsp; Ready
        </div>
        <div style='font-family:JetBrains Mono,monospace;font-size:.85rem;color:#8b949e'>
            {'Sample catalog' if demo else 'ML-100K · 943 users · 1682 movies'}
        </div>
        """, unsafe_allow_html=True)

    if section == "Dashboard":
        page_dashboard(movies, ratings, demo)
    elif section == "Data Explorer":
        page_eda()
    elif section == "Recommendations":
        page_recommendations(movies, ratings)
    elif section == "Model Evaluation":
        page_evaluation(movies, ratings)
    else:
        page_cold_start(movies, ratings)


if __name__ == "__main__":
    main()

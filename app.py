from __future__ import annotations

import pickle
from pathlib import Path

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
.metric-row{display:flex;gap:1rem;flex-wrap:wrap;margin-bottom:1.2rem}
.metric-pill{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:.9rem 1.4rem;min-width:140px;flex:1}
.metric-pill-val{font-family:'JetBrains Mono',monospace;font-size:2rem;font-weight:700;color:var(--gold);line-height:1}
.metric-pill-label{font-size:1rem;font-weight:600;color:var(--ink);margin:.3rem 0 .1rem}
.metric-pill-desc{font-size:.9rem;color:var(--muted);line-height:1.5}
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

# ── Constants ──────────────────────────────────────────────────────────────────
GENRE_COLS = [
    "unknown","Action","Adventure","Animation","Children","Comedy","Crime",
    "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery",
    "Romance","Sci-Fi","Thriller","War","Western",
]
MOVIE_COLS = ["movie_id","title","release_date","video_release_date","imdb_url"] + GENRE_COLS
USER_COLS  = ["user_id","age","gender","occupation","zip_code"]

CB_MODEL_PATH   = Path(__file__).parent / "models" / "saved_model" / "cb_model.pkl"
COLL_MODEL_PATH = Path(__file__).parent / "models" / "saved_model" / "collab_model.pkl"
POP_MODEL_PATH  = Path(__file__).parent / "models" / "saved_model" / "popular_model.pkl"
DATA_PATH       = Path(__file__).parent / "notebooks" / "ml-100k"


# ── Loaders ────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_cb_model():
    if not CB_MODEL_PATH.exists():
        return None
    with open(CB_MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_collab_model():
    if not COLL_MODEL_PATH.exists():
        return None
    with open(COLL_MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_popular_model():
    if not POP_MODEL_PATH.exists():
        return None
    with open(POP_MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_ml100k():
    base = next((p for p in [
        Path(__file__).parent / "ml-100k",
        DATA_PATH,
    ] if p.exists()), None)
    if base is None:
        return None, None, None
    movies  = pd.read_csv(base/"u.item", sep="|", encoding="latin-1", header=None, names=MOVIE_COLS)
    ratings = pd.read_csv(base/"u.data",  sep="\t", names=["user_id","movie_id","rating","timestamp"])
    users   = pd.read_csv(base/"u.user",  sep="|",  names=USER_COLS)
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)").astype(float)
    movies["genre_count"] = movies[GENRE_COLS].sum(axis=1)
    return movies, ratings, users


# ── UI helpers ─────────────────────────────────────────────────────────────────
def metric_pill(val: str, label: str, desc: str) -> str:
    return (
        f"<div class='metric-pill'>"
        f"<div class='metric-pill-val'>{val}</div>"
        f"<div class='metric-pill-label'>{label}</div>"
        f"<div class='metric-pill-desc'>{desc}</div>"
        f"</div>"
    )


def stat_card(val: str, label: str, sub: str) -> str:
    return (
        f"<div class='stat-card'>"
        f"<div class='stat-value'>{val}</div>"
        f"<div class='stat-label'>{label}</div>"
        f"<div class='stat-sub'>{sub}</div>"
        f"</div>"
    )


def render_movie_cards(df: pd.DataFrame, score_col: str = "similarity_score",
                       score_label: str = "Similarity", genre_col: str | None = None) -> None:
    for rank, (_, row) in enumerate(df.reset_index(drop=True).iterrows(), 1):
        score = float(row.get(score_col, 0))
        if genre_col and genre_col in row:
            genres = row[genre_col]
        else:
            active = [g for g in GENRE_COLS if row.get(g, 0) == 1]
            genres = " · ".join(active[:3]) if active else "—"
        st.markdown(
            f"<div class='movie-card'>"
            f"<div class='movie-rank'>#{rank:02d}</div>"
            f"<div class='movie-info'>"
            f"<div class='movie-title'>{row['title']}</div>"
            f"<div class='movie-meta'>{genres}</div>"
            f"</div>"
            f"<div><div class='movie-score'>{score:.3f}</div>"
            f"<div class='score-label'>{score_label}</div></div>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ── Content-based engine (uses saved model) ────────────────────────────────────
def cb_recommend_for_user(model, user_id: int, ratings: pd.DataFrame, top_n: int = 10) -> pd.DataFrame | None:
    movie_features = model["movie_features"]   # DataFrame indexed by movie_id
    movies         = model["movies"]
    genre_columns  = model["genre_columns"]

    user_ratings = ratings[(ratings["user_id"] == user_id) & (ratings["rating"] > 3)]
    if user_ratings.empty:
        return None

    liked = user_ratings.merge(
        movie_features.reset_index(), on="movie_id", how="inner"
    )
    if liked.empty:
        return None

    weights = liked["rating"].values
    vecs    = liked[genre_columns].values
    profile = (vecs * weights[:, None]).sum(axis=0)
    norm    = np.linalg.norm(profile)
    if norm == 0:
        return None
    profile = profile / norm

    seen = set(ratings[ratings["user_id"] == user_id]["movie_id"])
    unseen_ids = [mid for mid in movie_features.index if mid not in seen]
    unseen_vecs = movie_features.loc[unseen_ids].values

    sims = cosine_similarity([profile], unseen_vecs)[0]
    top_idx = np.argsort(sims)[::-1][:top_n]
    top_ids = [unseen_ids[i] for i in top_idx]
    top_sims = [sims[i] for i in top_idx]

    result = movies[movies["movie_id"].isin(top_ids)].copy()
    sim_map = dict(zip(top_ids, top_sims))
    result["similarity_score"] = result["movie_id"].map(sim_map)
    return result.sort_values("similarity_score", ascending=False).reset_index(drop=True)


def cb_recommend_cold_start(model, genre_prefs: dict, top_n: int = 10) -> pd.DataFrame:
    movie_features = model["movie_features"]
    movies         = model["movies"]
    genre_columns  = model["genre_columns"]

    profile = np.array([genre_prefs.get(g, 0.0) for g in genre_columns], dtype=float)
    norm = np.linalg.norm(profile)
    if norm == 0:
        profile = np.ones(len(genre_columns)) / len(genre_columns)
    else:
        profile = profile / norm

    sims = cosine_similarity([profile], movie_features.values)[0]
    top_idx = np.argsort(sims)[::-1][:top_n]
    top_ids = list(movie_features.index[top_idx])
    top_sims = sims[top_idx]

    result = movies[movies["movie_id"].isin(top_ids)].copy()
    sim_map = dict(zip(top_ids, top_sims))
    result["similarity_score"] = result["movie_id"].map(sim_map)
    return result.sort_values("similarity_score", ascending=False).reset_index(drop=True)


# ── Page: Dashboard ────────────────────────────────────────────────────────────
def page_dashboard(movies, ratings):
    st.markdown("<div class='section-label'>OVERVIEW · 01</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='page-title'>
        Great recommendations<br><br>
        <span class='hl'>start with data.</span>
    </div>""", unsafe_allow_html=True)
    st.markdown(
        "<p class='lead'>Content-based filtering on MovieLens 100K — "
        "943 users, 1 682 movies, 100 000 ratings.</p>",
        unsafe_allow_html=True,
    )

    cols = st.columns(4, gap="medium")
    for col, (val, label, sub) in zip(cols, [
        (f"{ratings['user_id'].nunique():,}", "Users",         "active profiles"),
        (f"{len(movies):,}",                  "Movies",        "in the catalogue"),
        (f"{len(ratings):,}",                 "Ratings",       "behavioural signals"),
        (f"{ratings['rating'].mean():.2f}",   "Avg Rating",    "out of 5.0"),
    ]):
        col.markdown(stat_card(val, label, sub), unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Rating distribution</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='lead' style='margin-bottom:.8rem'>"
        "Ratings skew positive — 4-star is the most common value. "
        "The model uses ratings &gt; 3 as the 'liked' threshold.</p>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        trend = ratings.groupby("rating").size().reindex([1,2,3,4,5], fill_value=0)
        st.bar_chart(trend, height=300, color="#f0a500")
        st.caption("Count of each star rating (1–5) across all 100 000 ratings")
    with right:
        genre_counts = movies[GENRE_COLS].sum().sort_values(ascending=False).rename("Titles").to_frame()
        st.dataframe(genre_counts, height=300, use_container_width=True)
        st.caption("Number of titles per genre in the catalogue")


# ── Page: Data Explorer ────────────────────────────────────────────────────────
def page_eda():
    st.markdown("<div class='section-label'>DATA EXPLORER · 05</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>MovieLens 100K — Dataset Overview</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='lead'>The same dataset used in <code>Contentbased.ipynb</code>. "
        "Every chart mirrors the notebook's cell outputs.</p>",
        unsafe_allow_html=True,
    )

    movies, ratings, users = load_ml100k()
    if movies is None:
        st.warning("ML-100K not found. Place the `ml-100k/` folder inside `notebooks/`.", icon="⚠️")
        return

    cols = st.columns(4, gap="medium")
    for col, (val, label, sub) in zip(cols, [
        (f"{len(movies):,}",                  "Movies",      "u.item — 24 columns"),
        (f"{len(ratings):,}",                 "Ratings",     "u.data — 1–5 stars"),
        (f"{len(users):,}",                   "Users",       "u.user — demographics"),
        (f"{ratings['rating'].mean():.2f}",   "Mean rating", "scale 1–5"),
    ]):
        col.markdown(stat_card(val, label, sub), unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-label'>GENRE DISTRIBUTION</div>", unsafe_allow_html=True)
    genre_counts = movies[GENRE_COLS].sum().sort_values(ascending=False).rename("Movies")
    st.bar_chart(genre_counts, height=320, color="#f0a500")
    st.markdown(
        "<div class='insight'>Drama dominates with 725 titles. "
        "Western (68) and Film-Noir (24) are the rarest — "
        "worth noting when evaluating content-based fairness.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-label'>RATING DISTRIBUTION</div>", unsafe_allow_html=True)
    rating_dist = ratings["rating"].value_counts().sort_index().rename("Count")
    st.bar_chart(rating_dist, height=260, color="#314b5d")
    st.markdown(
        "<div class='insight'>4-star is the modal value. "
        "The content-based model uses ratings &gt; 3 as the liked threshold.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-label'>MATRIX SPARSITY</div>", unsafe_allow_html=True)
    n_u = ratings["user_id"].nunique()
    n_m = ratings["movie_id"].nunique()
    sparsity = 1 - len(ratings) / (n_u * n_m)
    sp_cols = st.columns(3, gap="medium")
    for col, (val, label, sub) in zip(sp_cols, [
        (f"{n_u} × {n_m}", "Matrix size",  f"{n_u*n_m:,} cells total"),
        (f"{len(ratings):,}", "Filled cells", "ratings observed"),
        (f"{sparsity:.1%}", "Sparsity",     "cells with no rating"),
    ]):
        col.markdown(stat_card(val, label, sub), unsafe_allow_html=True)
    st.markdown(
        "<div class='insight'>93.7% of the user–movie matrix is empty. "
        "This is the core challenge for collaborative filtering.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-label'>ACTIVITY DISTRIBUTION</div>", unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        rpu = ratings.groupby("user_id").size()
        st.bar_chart(rpu.value_counts().sort_index().head(60), height=240, color="#ef8354")
        st.caption(f"Ratings per user — min {int(rpu.min())}, median {int(rpu.median())}, max {int(rpu.max())}")
    with right:
        rpm = ratings.groupby("movie_id").size()
        st.bar_chart(rpm.value_counts().sort_index().head(60), height=240, color="#314b5d")
        st.caption(f"Ratings per movie — min {int(rpm.min())}, median {int(rpm.median())}, max {int(rpm.max())}")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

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
               .head(10).round(2).reset_index())
        st.dataframe(avg, hide_index=True, use_container_width=True)
    st.markdown(
        "<div class='insight'>Star Wars (1977) leads in volume (583 ratings). "
        "Close Shave, A (1995) tops quality at 4.49 avg.</div>",
        unsafe_allow_html=True,
    )


# ── Page: Recommendations ──────────────────────────────────────────────────────

# ── Page: Recommendations ──────────────────────────────────────────────────────
def page_recommendations(movies, ratings, cb_model, collab_model, pop_model):
    st.markdown("<div class='section-label'>DISCOVERY · 02</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Recommendations</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='lead'>Select a model and a user. "
        "Each model uses a different strategy to rank unseen movies.</p>",
        unsafe_allow_html=True,
    )

    available = []
    if cb_model is not None:     available.append("Content-Based")
    if collab_model is not None: available.append("Collaborative")
    if pop_model is not None:    available.append("Popularity")

    if not available:
        st.error(
            "No saved models found in `models/saved_model/`. "
            "Run the notebooks first to generate them.",
            icon="🚨",
        )
        return

    missing = []
    if cb_model is None:     missing.append("`cb_model.pkl` (Content-Based)")
    if collab_model is None: missing.append("`collab_model.pkl` (Collaborative)")
    if pop_model is None:    missing.append("`popular_model.pkl` (Popularity)")
    if missing:
        st.info(
            "Some models are not yet available: " + ", ".join(missing) + ". "
            "Run the corresponding notebooks to unlock them.",
            icon="ℹ️",
        )

    model_choice = st.segmented_control(
        "Model", available, default=available[0],
        label_visibility="collapsed", key="rec_model_choice",
    ) or available[0]

    col_a, col_b = st.columns([1, 1], gap="large")
    with col_a:
        all_users = sorted(ratings["user_id"].unique().tolist())
        user_id = int(st.selectbox(
            "Select a user", all_users,
            index=all_users.index(196) if 196 in all_users else 0,
            key="rec_user",
        ))
    with col_b:
        top_n = st.slider("Number of recommendations", 5, 20, 10, key="rec_topn")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    user_ratings = ratings[ratings["user_id"] == user_id]
    liked = user_ratings[user_ratings["rating"] > 3]
    u_cols = st.columns(3, gap="medium")
    u_cols[0].markdown(stat_card(str(len(user_ratings)), "Total ratings", "movies seen"), unsafe_allow_html=True)
    u_cols[1].markdown(stat_card(str(len(liked)), "Liked movies", "rating > 3"), unsafe_allow_html=True)
    u_cols[2].markdown(stat_card(f"{user_ratings['rating'].mean():.2f}", "Avg rating", "this user"), unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ── Content-Based ──────────────────────────────────────────────────────────
    if model_choice == "Content-Based":
        st.markdown("<div class='section-label'>USER GENRE PROFILE</div>", unsafe_allow_html=True)
        mf = cb_model["movie_features"]
        gc = cb_model["genre_columns"]
        liked_ids = liked["movie_id"].tolist()
        liked_vecs = mf[mf.index.isin(liked_ids)]
        if not liked_vecs.empty:
            weights = liked.set_index("movie_id").loc[liked_vecs.index, "rating"].values
            profile_vec = (liked_vecs.values * weights[:, None]).sum(axis=0)
            profile_series = pd.Series(profile_vec, index=gc).sort_values(ascending=False)
            st.bar_chart(profile_series[profile_series > 0], height=220, color="#f0a500")
            st.caption("Weighted genre profile built from this user's liked movies")
        else:
            st.info("Not enough liked movies to build a profile.", icon="ℹ️")

        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='section-label'>TOP {top_n} · CONTENT-BASED · USER {user_id}</div>", unsafe_allow_html=True)
        recs = cb_recommend_for_user(cb_model, user_id, ratings, top_n)
        if recs is None or recs.empty:
            st.warning("Could not generate recommendations (no liked movies in training data).", icon="⚠️")
            return
        render_movie_cards(recs, score_col="similarity_score", score_label="Similarity")

        with st.expander("How does Content-Based work?", icon=":material/info:"):
            st.markdown("""
**Step 1 — Build a genre profile**
Averages the genre vectors of movies the user rated > 3, weighted by rating.

**Step 2 — Score every unseen movie**
Cosine similarity between the user profile and every unseen movie's genre vector.
1.0 = identical genre mix, 0.0 = completely different.

**Step 3 — Return top-N**
Highest-scoring unseen movies are returned.
Tied scores mean movies share the exact same genre combination.
            """)

    # ── Collaborative ──────────────────────────────────────────────────────────
    elif model_choice == "Collaborative":
        st.markdown(f"<div class='section-label'>TOP {top_n} · COLLABORATIVE · USER {user_id}</div>", unsafe_allow_html=True)
        st.info(
            "Collaborative model loaded. "
            "Wire `collab_model` to your recommendation function here.",
            icon="🔧",
        )
        # TODO: replace with your collaborative recommend function, e.g.:
        # recs = collab_recommend_for_user(collab_model, user_id, ratings, top_n)
        # render_movie_cards(recs, score_col="score", score_label="Predicted fit")

        with st.expander("How does Collaborative Filtering work?", icon=":material/info:"):
            st.markdown("""
**Collaborative filtering** finds users with similar rating patterns and recommends
movies those neighbours liked but the current user hasn't seen yet.

Unlike content-based, it doesn't need genre information — it learns purely from
the pattern of who rated what.
            """)

    # ── Popularity ─────────────────────────────────────────────────────────────
    elif model_choice == "Popularity":
        st.markdown(f"<div class='section-label'>TOP {top_n} · POPULARITY · USER {user_id}</div>", unsafe_allow_html=True)
        st.info(
            "Popularity model loaded. "
            "Wire `pop_model` to your recommendation function here.",
            icon="🔧",
        )
        # TODO: replace with your popularity recommend function, e.g.:
        # recs = pop_recommend(pop_model, user_id, ratings, top_n)
        # render_movie_cards(recs, score_col="score", score_label="Popularity score")

        with st.expander("How does Popularity-Based work?", icon=":material/info:"):
            st.markdown("""
**Popularity-based** recommends the most-rated or highest-rated movies in the catalogue,
excluding ones the user has already seen.

It requires no user history, making it a strong baseline and a natural
fallback for cold-start users.
            """)


# ── Page: Model Evaluation ─────────────────────────────────────────────────────
def page_evaluation(cb_model, collab_model, pop_model):
    st.markdown("<div class='section-label'>MODEL HEALTH · 03</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Model Evaluation</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='lead'>Results from each model's notebook run on the MovieLens 100K "
        "train/test split (80/20 per user). "
        "Tabs for models not yet saved are shown as placeholders.</p>",
        unsafe_allow_html=True,
    )

    tab_labels = ["Content-Based", "Collaborative", "Popularity"]
    tab1, tab2, tab3 = st.tabs(tab_labels)

    # ── Content-Based ──────────────────────────────────────────────────────────
    with tab1:
        if cb_model is None:
            st.info("Content-Based model not yet saved. Run `Contentbased.ipynb` first.", icon="ℹ️")
        else:
            metric_tabs = st.tabs(["Ranking", "Accuracy", "Classification", "Novelty & Serendipity", "Engagement"])

            with metric_tabs[0]:
                st.markdown("<div class='section-label'>CORE RANKING METRICS</div>", unsafe_allow_html=True)
                st.markdown(
                    "<p class='lead' style='margin-bottom:1rem'>"
                    "Evaluated on 926 of 943 users. "
                    "A movie is <strong>relevant</strong> if rated ≥ 4 stars.</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("0.022", "Precision@10", "Out of every 10 recommendations, ~0.2 are movies the user actually liked in the test set")
                    + metric_pill("0.022", "Recall@10", "The top-10 list captures ~2.2% of all movies the user would have liked")
                    + metric_pill("0.091", "NDCG@10", "Relevant movies that do appear tend to be placed near the top (0 = worst, 1 = perfect)")
                    + metric_pill("0.498", "Catalogue Coverage", "The model recommends from ~50% of the full catalogue across all users")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='insight'><strong>Why are Precision and Recall low?</strong> "
                    "The test set is tiny per user (~20% of ratings) and the model only uses genre information — "
                    "no collaborative signal. 0.022 is typical for pure content-based models on sparse datasets. "
                    "NDCG of 0.091 shows relevant items rank higher than random (random ≈ 0.05).</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("0.011", "MAP@10", "Mean Average Precision — rewards models that place relevant items early in the list")
                    + metric_pill("0.018", "F1@10", "Harmonic mean of Precision@10 and Recall@10")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                with st.expander("Train / test split details", icon=":material/info:"):
                    st.markdown("""
- **Split:** 80% train / 20% test, per user
- **Training ratings:** 80 367 · **Testing ratings:** 19 633
- **Evaluated users:** 926 / 943
                    """)

            with metric_tabs[1]:
                st.markdown("<div class='section-label'>RATING PREDICTION ACCURACY</div>", unsafe_allow_html=True)
                st.markdown(
                    "<p class='lead' style='margin-bottom:1rem'>"
                    "Cosine similarity scaled to [1, 5] and compared against actual test ratings.</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("1.18", "MAE", "On average the predicted rating is 1.18 stars off from the actual rating")
                    + metric_pill("1.45", "RMSE", "Punishes large mistakes more — a few big errors pull this up")
                    + metric_pill("0.14", "MSLE", "Relative error is moderate — no wild over- or under-prediction")
                    + metric_pill("0.36", "NRMSE", "Normalised error of 36% on a 1–5 scale")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='insight'><strong>Why is the error high?</strong> "
                    "The model ranks by genre similarity, not by predicted rating. "
                    "Converting similarity to a star rating is an approximation.</div>",
                    unsafe_allow_html=True,
                )

            with metric_tabs[2]:
                st.markdown("<div class='section-label'>CLASSIFICATION METRICS</div>", unsafe_allow_html=True)
                st.markdown(
                    "<p class='lead' style='margin-bottom:1rem'>"
                    "Positive = test items rated ≥ 4. Score = cosine similarity.</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("0.562", "AUC-ROC", "Probability a liked movie scores higher than a disliked one. 0.5 = random, 1.0 = perfect")
                    + metric_pill("0.597", "AUC-PR", "Area under Precision-Recall curve — more informative when positives are rare")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='insight'>Both scores are just above 0.5 (random baseline). "
                    "Genre alone is not enough to perfectly separate liked from disliked movies, "
                    "but the model does better than guessing.</div>",
                    unsafe_allow_html=True,
                )

            with metric_tabs[3]:
                st.markdown("<div class='section-label'>BEYOND-ACCURACY</div>", unsafe_allow_html=True)
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("0.132", "Intra-list Diversity", "Low = genre-repetitive lists (0 = identical, 1 = completely different)")
                    + metric_pill("11.71", "Avg Novelty", "Higher = less mainstream picks")
                    + metric_pill("0.379", "Long-tail Exposure", "38% of recommendations come from less-popular movies")
                    + metric_pill("0.498", "Catalogue Coverage", "Uses ~50% of the catalogue — not just the same popular movies")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='insight'>High novelty but low diversity — "
                    "a Drama fan gets 10 Drama movies, all slightly different but all Drama.</div>",
                    unsafe_allow_html=True,
                )
                st.markdown("<div class='section-label' style='margin-top:1.5rem'>NOVELTY — ERN</div>", unsafe_allow_html=True)
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("116.69", "ERN@10", "Novel movies tend to appear near the top of the list, not buried at the bottom")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown("<div class='section-label' style='margin-top:1.5rem'>SERENDIPITY</div>", unsafe_allow_html=True)
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("0.185", "Surprise Index", "Mean cosine distance between each recommendation and the user profile")
                    + metric_pill("0.035", "Surprise Rate", "Only 3.5% of recommendations are genuinely surprising (distance > 0.5)")
                    + metric_pill("0.005", "Expected Surprise", "Among relevant recommendations, almost none are surprising")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='insight'>The model plays it safe — recommends movies very close to "
                    "what the user already likes. Expected for a pure content-based approach.</div>",
                    unsafe_allow_html=True,
                )

            with metric_tabs[4]:
                st.markdown("<div class='section-label'>SIMULATED USER ENGAGEMENT</div>", unsafe_allow_html=True)
                st.markdown(
                    "<p class='lead' style='margin-bottom:1rem'>"
                    "ML-100K has no click data. Engagement is simulated from cosine similarity scores.</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("0.981", "CTR (simulated)", "98% of recommendations have similarity > 0.7")
                    + metric_pill("97.8 s", "Avg Dwell Time", "Predicted engagement time per recommendation (similarity × 120 s)")
                    + metric_pill("0.022", "Conversion Rate", "~2.2% of recommendations are ones the user actually rated ≥ 4")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='insight'><strong>High CTR ≠ high relevance.</strong> "
                    "The model is very confident (98% score above 0.7) but only 2.2% convert to actual likes. "
                    "Genre similarity alone is not a reliable proxy for user satisfaction.</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
            st.markdown("<div class='section-label'>OVERALL SUMMARY</div>", unsafe_allow_html=True)
            summary = pd.DataFrame([
                ("Relevance",        "Weak",     "Precision@10 = 0.022 — expected for genre-only filtering"),
                ("Ranking quality",  "Moderate", "NDCG = 0.091 — relevant items appear near the top when found"),
                ("Rating prediction","Rough",    "MAE = 1.18 stars — model ranks, not predicts"),
                ("Diversity",        "Low",      "Intra-list Diversity = 0.132 — genre-repetitive lists"),
                ("Novelty",          "Good",     "Avg Novelty = 11.71 — surfaces non-mainstream movies"),
                ("Serendipity",      "Very low", "Surprise Rate = 3.5% — model plays it safe"),
                ("Catalogue use",    "Healthy",  "Coverage = 49.8% — not just the top-50 popular movies"),
            ], columns=["Dimension", "Verdict", "Detail"])
            st.dataframe(summary, hide_index=True, use_container_width=True)

    # ── Collaborative ──────────────────────────────────────────────────────────
    with tab2:
        if collab_model is None:
            st.info(
                "Collaborative model not yet saved. "
                "Run the collaborative notebook and save to `models/saved_model/collab_model.pkl`.",
                icon="ℹ️",
            )
        else:
            st.success("Collaborative model loaded. Add your evaluation metrics here.", icon="✅")
            # TODO: render collaborative evaluation metrics here

    # ── Popularity ─────────────────────────────────────────────────────────────
    with tab3:
        if pop_model is None:
            st.info(
                "Popularity model not yet saved. "
                "Run the popularity notebook and save to `models/saved_model/popular_model.pkl`.",
                icon="ℹ️",
            )
        else:
            st.success("Popularity model loaded. Add your evaluation metrics here.", icon="✅")
            # TODO: render popularity evaluation metrics here


# ── Page: Cold Start ───────────────────────────────────────────────────────────
def page_cold_start(cb_model, collab_model, pop_model):
    st.markdown("<div class='section-label'>ROBUSTNESS · 04</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Cold-Start Simulator</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='lead'>"
        "A brand-new user has no rating history. "
        "See how each model handles this scenario.</p>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["Content-Based", "Collaborative", "Popularity"])

    # ── Content-Based cold-start ───────────────────────────────────────────────
    with tab1:
        if cb_model is None:
            st.info("Content-Based model not yet saved. Run `Contentbased.ipynb` first.", icon="ℹ️")
        else:
            st.markdown(
                "<p class='lead' style='margin-bottom:.8rem'>"
                "Content-based filtering handles cold-start naturally — "
                "the user just picks their favourite genres and the model recommends immediately. "
                "No rating history needed.</p>",
                unsafe_allow_html=True,
            )

            presets = {
                "Action + Sci-Fi (notebook default)": {"Action": 5, "Sci-Fi": 5},
                "Romance + Drama":                    {"Romance": 5, "Drama": 5},
                "Horror + Thriller":                  {"Horror": 5, "Thriller": 5},
                "Comedy + Animation":                 {"Comedy": 5, "Animation": 5},
                "Custom":                             {},
            }
            preset_name = st.selectbox("Quick preset", list(presets.keys()), key="cs_preset")
            preset_vals = presets[preset_name]

            displayable = [g for g in GENRE_COLS if g != "unknown"]
            genre_prefs: dict[str, float] = {}
            rows = [displayable[i:i+4] for i in range(0, len(displayable), 4)]
            for row_genres in rows:
                row_cols = st.columns(len(row_genres), gap="small")
                for col, g in zip(row_cols, row_genres):
                    genre_prefs[g] = float(col.slider(
                        g, 0.0, 5.0, float(preset_vals.get(g, 0)), 0.5, key=f"cs_cb_{g}"
                    ))

            top_n = st.slider("Number of recommendations", 5, 20, 10, key="cs_cb_topn")
            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

            active = {g: v for g, v in genre_prefs.items() if v > 0}
            if not active:
                st.info("Set at least one genre preference above.", icon="ℹ️")
            else:
                st.markdown("<div class='section-label'>GENRE PROFILE</div>", unsafe_allow_html=True)
                st.bar_chart(pd.Series(active).sort_values(ascending=False), height=200, color="#f0a500")
                st.caption("Synthetic profile — no rating history needed")

                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                st.markdown(f"<div class='section-label'>TOP {top_n} COLD-START RECOMMENDATIONS</div>", unsafe_allow_html=True)
                recs = cb_recommend_cold_start(cb_model, genre_prefs, top_n)
                render_movie_cards(recs, score_col="similarity_score", score_label="Similarity")

                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                st.markdown("<div class='section-label'>COLD-START EVALUATION (FROM NOTEBOOK)</div>", unsafe_allow_html=True)
                st.markdown(
                    "<p class='lead' style='margin-bottom:1rem'>"
                    "No ground-truth ratings exist for a new user, so only "
                    "beyond-accuracy metrics can be computed. "
                    "Numbers below are from the Action + Sci-Fi preset run in the notebook.</p>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='metric-row'>"
                    + metric_pill("0.037", "Intra-list Diversity",
                                  "Very similar to each other — almost all pure Action/Sci-Fi. "
                                  "Low because only two genres were specified")
                    + metric_pill("11.22", "Avg Novelty",
                                  "Mix of popular and obscure titles")
                    + metric_pill("0.006", "Catalogue Coverage",
                                  "Covers only 0.6% of the catalogue — just 10 movies out of 1 682")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<div class='insight'>"
                    "<strong>Key insight:</strong> Cold-start works well for genre matching but produces "
                    "a narrow, repetitive list. Diversity is near zero because every recommended movie "
                    "shares the same two genres. Spreading preferences across more genres increases diversity."
                    "</div>",
                    unsafe_allow_html=True,
                )

                with st.expander("Notebook default results — Action + Sci-Fi", icon=":material/table:"):
                    nb_recs = pd.DataFrame([
                        (1,  "Face/Off (1997)",                    0.962),
                        (2,  "Terminator, The (1984)",              0.962),
                        (3,  "Terminator 2: Judgment Day (1991)",   0.962),
                        (4,  "Arrival, The (1996)",                 0.962),
                        (5,  "Lawnmower Man, The (1992)",           0.962),
                        (6,  "Solo (1996)",                         0.962),
                        (7,  "Lost in Space (1998)",                0.962),
                        (8,  "Nemesis 2: Nebula (1995)",            0.962),
                        (9,  "Johnny Mnemonic (1995)",              0.962),
                        (10, "Highlander III: The Sorcerer (1994)", 0.943),
                    ], columns=["Rank", "Title", "Similarity"])
                    st.dataframe(nb_recs, hide_index=True, use_container_width=True)

    # ── Collaborative cold-start ───────────────────────────────────────────────
    with tab2:
        if collab_model is None:
            st.info(
                "Collaborative model not yet saved. "
                "Run the collaborative notebook and save to `models/saved_model/collab_model.pkl`.",
                icon="ℹ️",
            )
        else:
            st.success("Collaborative model loaded. Add your cold-start logic here.", icon="✅")
            st.markdown(
                "<div class='insight'>"
                "Collaborative filtering typically struggles with cold-start because it needs "
                "rating history to find similar users. A common fallback is to use popularity-based "
                "recommendations until enough ratings are collected."
                "</div>",
                unsafe_allow_html=True,
            )
            # TODO: add collaborative cold-start handling here

    # ── Popularity cold-start ──────────────────────────────────────────────────
    with tab3:
        if pop_model is None:
            st.info(
                "Popularity model not yet saved. "
                "Run the popularity notebook and save to `models/saved_model/popular_model.pkl`.",
                icon="ℹ️",
            )
        else:
            st.success("Popularity model loaded. Add your cold-start logic here.", icon="✅")
            st.markdown(
                "<div class='insight'>"
                "Popularity-based is the strongest cold-start strategy — "
                "it requires no user history at all and always has something to recommend."
                "</div>",
                unsafe_allow_html=True,
            )
            # TODO: add popularity cold-start recommendations here


# ── Sidebar + routing ──────────────────────────────────────────────────────────
def main() -> None:
    movies, ratings, users = load_ml100k()
    cb_model     = load_cb_model()
    collab_model = load_collab_model()
    pop_model    = load_popular_model()

    if movies is None:
        st.error("ML-100K dataset not found. Place the `ml-100k/` folder inside `notebooks/`.", icon="🚨")
        st.stop()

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

        def _dot(loaded): return "<span style='color:#3fb950'>●</span>" if loaded else "<span style='color:#f85149'>●</span>"
        st.markdown(f"""
        <div style='font-family:JetBrains Mono,monospace;font-size:.9rem;
                    color:#8b949e;text-transform:uppercase;letter-spacing:.08em'>
            Models
        </div>
        <div style='font-size:1rem;color:#e6edf3;margin:.5rem 0;line-height:2'>
            {_dot(cb_model is not None)}&nbsp; Content-Based<br>
            {_dot(collab_model is not None)}&nbsp; Collaborative<br>
            {_dot(pop_model is not None)}&nbsp; Popularity
        </div>
        <div style='font-family:JetBrains Mono,monospace;font-size:.85rem;color:#8b949e;margin-top:.4rem'>
            ML-100K · 943 users · 1682 movies
        </div>
        """, unsafe_allow_html=True)

    if section == "Dashboard":
        page_dashboard(movies, ratings)
    elif section == "Data Explorer":
        page_eda()
    elif section == "Recommendations":
        page_recommendations(movies, ratings, cb_model, collab_model, pop_model)
    elif section == "Model Evaluation":
        page_evaluation(cb_model, collab_model, pop_model)
    else:
        page_cold_start(cb_model, collab_model, pop_model)


if __name__ == "__main__":
    main()

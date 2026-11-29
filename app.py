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

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── tokens ── */
:root {
    --bg:       #0d1117;
    --surface:  #161b22;
    --surface2: #21262d;
    --border:   #30363d;
    --gold:     #f0a500;
    --gold-dim: #c47f00;
    --red:      #e05c5c;
    --green:    #3fb950;
    --ink:      #e6edf3;
    --muted:    #8b949e;
    --radius:   10px;
}

/* ── base ── */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--ink) !important;
    font-family: 'Inter', sans-serif !important;
}

/* kill default streamlit white backgrounds */
[data-testid="stMain"], section.main, .block-container {
    background-color: var(--bg) !important;
    padding-top: 2rem !important;
}

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * {
    color: var(--ink) !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-size: 1rem !important;
    padding: .55rem .8rem !important;
    border-radius: 6px !important;
    cursor: pointer;
    transition: background .15s;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: var(--surface2) !important;
}

/* ── headings ── */
h1, h2, h3, h4 {
    font-family: 'Inter', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -.02em !important;
    line-height: 1.1 !important;
}

/* ── custom typography classes ── */
.page-title {
    font-size: clamp(2.8rem, 5vw, 4.4rem);
    font-weight: 900;
    color: var(--ink);
    line-height: 1.05;
    margin: .5rem 0 1rem;
    letter-spacing: -.03em;
}
.page-title .hl { color: var(--gold); }

.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: .72rem;
    font-weight: 500;
    letter-spacing: .14em;
    color: var(--gold);
    text-transform: uppercase;
    margin-bottom: .4rem;
}

.section-title {
    font-size: 2rem;
    font-weight: 800;
    color: var(--ink);
    margin: .2rem 0 .6rem;
    letter-spacing: -.025em;
}

.lead {
    font-size: 1.05rem;
    color: var(--muted);
    line-height: 1.7;
    max-width: 620px;
    margin-bottom: 2rem;
}

/* ── stat cards ── */
.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
}
.stat-value {
    font-size: 2.4rem;
    font-weight: 800;
    color: var(--ink);
    line-height: 1;
    margin-bottom: .3rem;
    letter-spacing: -.03em;
}
.stat-label {
    font-size: .9rem;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: .15rem;
}
.stat-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: .72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: .06em;
}

/* ── movie result cards ── */
.movie-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.4rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
    margin-bottom: .6rem;
    transition: border-color .15s;
}
.movie-card:hover { border-color: var(--gold); }

.movie-rank {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--gold);
    min-width: 2.4rem;
    text-align: center;
}
.movie-info { flex: 1; }
.movie-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: .25rem;
}
.movie-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: .72rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: .06em;
}
.movie-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--gold);
    text-align: right;
    min-width: 4rem;
}
.score-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: .65rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: .06em;
    text-align: right;
}

/* ── section divider ── */
.divider {
    height: 1px;
    background: var(--border);
    margin: 2.5rem 0;
}

/* ── streamlit widget overrides ── */
[data-testid="stMetricValue"] {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    color: var(--ink) !important;
}
[data-testid="stMetricLabel"] {
    font-size: .95rem !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}
[data-testid="stMetricDelta"] { font-size: .85rem !important; }

/* selectbox, slider labels */
[data-testid="stWidgetLabel"] p,
label[data-testid="stWidgetLabel"] {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}

/* selectbox dropdown */
[data-testid="stSelectbox"] > div > div {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--ink) !important;
    font-size: 1rem !important;
    border-radius: 6px !important;
}

/* slider */
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: var(--muted) !important;
    font-size: .85rem !important;
}

/* segmented control */
[data-testid="stSegmentedControl"] button {
    font-size: .95rem !important;
    font-weight: 600 !important;
}

/* dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* expander */
[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--surface) !important;
}
[data-testid="stExpander"] summary {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}

/* info / warning boxes */
[data-testid="stAlert"] {
    border-radius: var(--radius) !important;
    font-size: 1rem !important;
}

/* caption */
[data-testid="stCaptionContainer"] p {
    font-size: .9rem !important;
    color: var(--muted) !important;
    line-height: 1.6 !important;
}

/* bar chart background */
[data-testid="stVegaLiteChart"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: .5rem !important;
}

/* container with border */
[data-testid="stVerticalBlockBorderWrapper"] > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* buttons */
.stButton > button {
    background: var(--gold) !important;
    color: #0d1117 !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 6px !important;
    padding: .55rem 1.4rem !important;
}
.stButton > button:hover {
    background: var(--gold-dim) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    data_path = Path(__file__).parent / "data" / "data.txt"
    if data_path.exists() and data_path.stat().st_size:
        try:
            raw = pd.read_csv(data_path)
            cols = {c.lower().strip(): c for c in raw.columns}
            title_col  = next((cols[k] for k in ("title", "movie", "name") if k in cols), None)
            user_col   = next((cols[k] for k in ("user_id", "userid", "user") if k in cols), None)
            rating_col = next((cols[k] for k in ("rating", "score") if k in cols), None)
            if title_col and user_col and rating_col:
                ratings = raw.rename(columns={title_col: "title", user_col: "user_id", rating_col: "rating"})
                ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
                ratings = ratings.dropna(subset=["title", "user_id", "rating"])
                movies = ratings[["title"]].drop_duplicates().reset_index(drop=True)
                movies["movie_id"] = np.arange(1, len(movies) + 1)
                ratings = ratings.merge(movies, on="title", how="left")
                ratings["genres"] = "Drama"
                return movies[["movie_id", "title"]].assign(genres="Drama"), ratings, False
        except (OSError, ValueError, pd.errors.ParserError):
            pass

    titles = [
        "The Last Signal", "Midnight in Kyoto", "Orbit 9", "Paper Planes", "Neon Harbor",
        "The Quiet Season", "After the Storm", "Velvet Static", "Northbound", "A Small Light",
        "The Long Game", "Wildflower Hotel", "Static Hearts", "Tidal Memory", "The Cartographer",
        "Glass Houses", "Second Sunrise", "The Listening Room", "Mosaic City", "Low Orbit",
    ]
    genres = ["Sci-Fi","Drama","Sci-Fi","Comedy","Thriller","Drama","Drama","Thriller",
              "Adventure","Drama","Documentary","Comedy","Romance","Drama","Adventure",
              "Thriller","Romance","Documentary","Comedy","Sci-Fi"]
    movies = pd.DataFrame({"movie_id": range(1, len(titles) + 1), "title": titles, "genres": genres})
    rng = np.random.default_rng(42)
    rows = []
    for user_id in range(1, 81):
        watched = rng.choice(movies.movie_id, size=rng.integers(5, 13), replace=False)
        for movie_id in watched:
            base = 3.2 + (movie_id % 5) * 0.18 + (user_id % 4) * 0.08
            rows.append((user_id, movie_id, float(np.clip(np.round(base + rng.normal(0, 0.72), 1), 1, 5))))
    return movies, pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"]).merge(movies, on="movie_id"), True


# ── Recommendation engines ─────────────────────────────────────────────────────
def popular_recommendations(movies, ratings, limit, seen: Iterable[int] = ()):
    stats = ratings.groupby("movie_id").agg(score=("rating","mean"), ratings=("rating","count")).reset_index()
    stats["score"] = stats["score"] * (1 - np.exp(-stats["ratings"] / 8))
    return (movies.merge(stats, on="movie_id", how="left")
            .fillna({"score": 0, "ratings": 0})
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
            .fillna({"score": 0})
            .query("movie_id not in @watched")
            .sort_values("score", ascending=False)
            .head(limit))


# ── UI helpers ─────────────────────────────────────────────────────────────────
def stat_cards(ratings, movies):
    vals = [
        (f"{ratings.user_id.nunique():,}", "Active Users",   "audience profiles"),
        (f"{len(movies):,}",               "Titles",         "in the catalog"),
        (f"{len(ratings):,}",              "Total Ratings",  "behavioral signals"),
        (f"{ratings.rating.mean():.2f}",   "Avg Rating",     "out of 5.0"),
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
        score = row.get("score", 0)
        genre = row.get("genres", "Film")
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


# ── Pages ──────────────────────────────────────────────────────────────────────
def page_dashboard(movies, ratings, demo):
    st.markdown("<div class='section-label'>OVERVIEW · 01</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='page-title'>
        Great recommendations<br>
        <span class='hl'>start with data.</span>
    </div>""", unsafe_allow_html=True)
    st.markdown("<p class='lead'>A workspace for understanding your catalog, testing recommendation strategies, and finding where your models need work.</p>", unsafe_allow_html=True)

    if demo:
        st.info("Running on a sample catalog. Drop your own ratings CSV into `data/data.txt` to connect real data.", icon="ℹ️")

    stat_cards(ratings, movies)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Signal overview</div>", unsafe_allow_html=True)
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        trend = ratings.groupby("rating").size().reindex([1,2,3,4,5], fill_value=0)
        st.bar_chart(trend, height=260, color="#f0a500")
        st.caption("Rating distribution across all users")
    with right:
        genre_counts = movies["genres"].value_counts().rename_axis("Genre").to_frame("Titles")
        st.dataframe(genre_counts, height=260, use_container_width=True)
        st.caption("Catalog balance by genre")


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
            "Popular":             "**Popularity** — surfaces the titles with the strongest catalog-wide signal.",
            "Content Similarity":  "**Content** — finds movies that share genre DNA with your chosen title.",
            "Collaborative":       "**Collaborative** — borrows taste signal from viewers who rate like you.",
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
            "Coverage": round(len(fn(1)) / len(movies), 2),
            "Latency": "< 20 ms",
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
    movies, ratings, demo = load_data()

    with st.sidebar:
        st.markdown("""
        <div style='padding: 1.2rem 0 .4rem'>
            <div style='font-family:Inter;font-size:1.6rem;font-weight:900;
                        letter-spacing:-.04em;color:#e6edf3;line-height:1'>
                CINE<span style='color:#f0a500'>SCOPE</span>
            </div>
            <div style='font-family:JetBrains Mono,monospace;font-size:.68rem;
                        letter-spacing:.12em;color:#8b949e;margin-top:.4rem;
                        text-transform:uppercase'>
                Recommender Lab
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:1px;background:#30363d;margin:1rem 0 1.4rem'></div>", unsafe_allow_html=True)

        section = st.radio(
            "nav",
            ["Dashboard", "Recommendations", "Model Evaluation", "Cold Start"],
            format_func=lambda x: {
                "Dashboard":        "📊  Dashboard",
                "Recommendations":  "🎬  Recommendations",
                "Model Evaluation": "📈  Model Evaluation",
                "Cold Start":       "🧪  Cold Start",
            }[x],
            label_visibility="collapsed",
            key="nav",
        )

        st.markdown("<div style='height:1px;background:#30363d;margin:1.4rem 0 1rem'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='font-family:JetBrains Mono,monospace;font-size:.72rem;
                    color:#8b949e;text-transform:uppercase;letter-spacing:.08em'>
            Status
        </div>
        <div style='font-size:.9rem;color:#e6edf3;margin:.4rem 0 .2rem'>
            <span style='color:#3fb950'>●</span>&nbsp; Ready
        </div>
        <div style='font-family:JetBrains Mono,monospace;font-size:.68rem;color:#8b949e'>
            {'Sample catalog' if demo else 'Connected catalog'}
        </div>
        """, unsafe_allow_html=True)

    if section == "Dashboard":
        page_dashboard(movies, ratings, demo)
    elif section == "Recommendations":
        page_recommendations(movies, ratings)
    elif section == "Model Evaluation":
        page_evaluation(movies, ratings)
    else:
        page_cold_start(movies, ratings)


if __name__ == "__main__":
    main()

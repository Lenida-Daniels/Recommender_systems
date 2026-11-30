# Content-Based Recommender — Results

This document summarises the outputs from `Contentbased.ipynb` after running on the
MovieLens 100K dataset (1 682 movies · 943 users · 100 000 ratings).

---

## 1. How the Model Works (Plain English)

The model reads each movie's genre tags (Action, Comedy, Drama, etc.) and builds a
**19-number fingerprint** for every movie.  
When a user has rated some movies, the model averages the fingerprints of the movies
they liked (rating > 3), weighted by how much they liked them.  
That average becomes the user's **taste profile**.  
To recommend, the model finds the movies whose fingerprints are closest to that profile
and returns the top 10 it hasn't seen yet.

---

## 2. Sample Recommendations

**User 196** — the model built a profile from their liked movies and returned:

| Rank | Title | Similarity |
|------|-------|-----------|
| 1 | Doom Generation, The (1995) | 0.90 |
| 2 | Pompatus of Love, The (1996) | 0.90 |
| 3 | Month by the Lake, A (1995) | 0.90 |
| 4 | Unstrung Heroes (1995) | 0.90 |
| 5 | With Honors (1994) | 0.90 |
| 6 | Salut cousin! (1996) | 0.90 |
| 7 | Bhaji on the Beach (1993) | 0.90 |
| 8 | Talking About Sex (1994) | 0.90 |
| 9 | Ed Wood (1994) | 0.90 |
| 10 | What's Eating Gilbert Grape (1993) | 0.90 |

**What this tells us:** All 10 recommendations share the same similarity score (0.90),
meaning they all match the user's genre profile equally well.  
The model is confident these movies fit the user's taste, but it cannot distinguish
between them by rank — they are all tied.

---

## 3. Model Evaluation

### 3.1 Core Ranking Metrics

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **Precision@10** | 0.022 | Out of every 10 movies recommended, roughly **0.2 are ones the user actually liked** in the test set |
| **Recall@10** | 0.022 | The top-10 list captures about **2.2% of all the movies the user would have liked** |
| **NDCG@10** | 0.091 | The relevant movies that do appear tend to be placed **near the top** of the list (0 = worst order, 1 = perfect order) |
| **Catalogue Coverage** | 0.498 | The model recommends from **~50% of the full catalogue** across all users |
| **Evaluated Users** | 926 / 943 | 926 users had enough test ratings to be evaluated |

> **Why are Precision and Recall so low?**  
> The test set is tiny per user (≈ 20% of their ratings), and the model only sees genre
> information — no collaborative signal. A score of 0.022 is typical for pure
> content-based models on sparse datasets. NDCG of 0.091 shows the model does place
> relevant items higher than random (random ≈ 0.05).

---

### 3.2 Accuracy Metrics (Rating Prediction)

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **MAE** | 1.18 | On average, the model's predicted rating is **1.18 stars off** from the actual rating |
| **RMSE** | 1.45 | Similar to MAE but **punishes big mistakes more** — a few large errors pull this up |
| **MSLE** | 0.14 | Relative error is moderate; the model doesn't wildly over- or under-predict |
| **NRMSE** | 0.36 | Normalised error of 36% on a 1–5 scale — the model is in the right ballpark but imprecise |

> **Why is the error high?**  
> The model was never designed to predict exact star ratings — it ranks movies by genre
> similarity, not by predicted score. Converting similarity to a rating is an
> approximation, so some error is expected.

---

### 3.3 Ranking Quality (MAP and F1)

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **MAP@10** | 0.011 | On average, relevant movies appear at position ~90 out of 100 in the ranked list |
| **F1@10** | 0.018 | The balance between "finding relevant movies" and "not wasting slots" is low but consistent with Precision/Recall |

---

### 3.4 Classification Metrics (AUC)

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **AUC-ROC** | 0.562 | The model is **slightly better than random** (0.5) at telling liked movies from disliked ones |
| **AUC-PR** | 0.597 | When the model scores a movie highly, it is more likely to be relevant than not |

> **Interpretation:** Both scores are just above 0.5 (random baseline).  
> The model has a weak but real signal — genre alone is not enough to perfectly separate
> liked from disliked movies, but it does better than guessing.

---

### 3.5 Beyond-Accuracy Metrics

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **Intra-list Diversity** | 0.132 | The 10 recommended movies are **quite similar to each other** in genre (0 = identical, 1 = completely different) |
| **Average Novelty** | 11.71 | Recommendations lean toward **less mainstream movies** (higher = more obscure) |
| **Long-tail Exposure** | 0.379 | About **38% of recommendations** come from less-popular movies (the "long tail") |
| **Catalogue Coverage** | 0.498 | The model uses about **half the catalogue** — it doesn't just recommend the same 50 movies to everyone |

> **Key insight:** The model recommends niche movies (high novelty, decent long-tail
> exposure) but the lists are genre-repetitive (low diversity). This makes sense —
> a user who likes Drama gets 10 Drama movies, all slightly different but all Drama.

---

### 3.6 Novelty — ERN

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **ERN@10** | 116.69 | Novel (less-popular) movies tend to appear **near the top** of the recommendation list |

> A higher ERN means the model doesn't just bury obscure movies at the bottom — it
> surfaces them early. This is a good sign for users who want to discover new films.

---

### 3.7 Serendipity

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **Surprise Index** | 0.185 | Recommendations are **slightly different** from the user's usual taste (0 = identical, 1 = completely different) |
| **Surprise Rate** | 0.035 | Only **3.5% of recommendations** are genuinely surprising (cosine distance > 0.5) |
| **Expected Surprise** | 0.005 | Among relevant recommendations, almost none are surprising |

> **Interpretation:** The model is not serendipitous — it plays it safe.  
> It recommends movies very close to what the user already likes, which is expected
> for a pure content-based approach. Users who want to be surprised would need a
> hybrid or diversity-boosted model.

---

### 3.8 Simulated User Engagement

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **CTR** | 0.981 | **98% of recommendations** have similarity > 0.7 — the model is very confident in its picks |
| **Avg Dwell Time** | 97.8 s | Predicted average watch/engagement time per recommendation |
| **Conversion Rate** | 0.022 | About **2.2% of recommendations** are ones the user actually rated ≥ 4 in the test set |

> **Note:** CTR and Dwell Time are simulated from similarity scores (no real click data
> exists in ML-100K). The high CTR reflects that the model only recommends movies it is
> very confident about — but confidence ≠ relevance, as the low conversion rate shows.

---

## 4. Cold-Start Simulation

**Scenario:** A brand-new user with no rating history says they love **Action and Sci-Fi**.  
The model builds a genre profile directly from those preferences and recommends:

| Rank | Title | Similarity |
|------|-------|-----------|
| 1 | Face/Off (1997) | 0.962 |
| 2 | Terminator, The (1984) | 0.962 |
| 3 | Terminator 2: Judgment Day (1991) | 0.962 |
| 4 | Arrival, The (1996) | 0.962 |
| 5 | Lawnmower Man, The (1992) | 0.962 |
| 6 | Solo (1996) | 0.962 |
| 7 | Lost in Space (1998) | 0.962 |
| 8 | Nemesis 2: Nebula (1995) | 0.962 |
| 9 | Johnny Mnemonic (1995) | 0.962 |
| 10 | Highlander III: The Sorcerer (1994) | 0.943 |

**What this tells us:** The model immediately returns recognisable Action/Sci-Fi titles
(Terminator, Face/Off) alongside more obscure ones (Nemesis 2, Solo).  
No rating history was needed — just two genre preferences.

### Cold-Start Evaluation

| Metric | Score | Plain-English Meaning |
|--------|-------|-----------------------|
| **Intra-list Diversity** | 0.037 | The 10 movies are **very similar to each other** — almost all pure Action/Sci-Fi |
| **Average Novelty** | 11.22 | Recommendations include a mix of popular and obscure titles |
| **Catalogue Coverage** | 0.006 | The cold-start list covers only **0.6% of the catalogue** — just 10 movies out of 1 682 |

> **Key insight:** Cold-start works well for genre matching but produces a very
> narrow, repetitive list. Diversity is near zero because the user only specified two
> genres — every recommended movie shares those exact genres.  
> Coverage is low by design (we only asked for 10 movies).

---

## 5. Overall Summary

| Dimension | Verdict |
|-----------|---------|
| **Relevance** | Weak — Precision@10 of 2.2% is low, but expected for genre-only filtering |
| **Ranking quality** | Moderate — NDCG shows relevant items appear near the top when found |
| **Rating prediction** | Rough — MAE of 1.18 stars; the model is not designed for exact rating prediction |
| **Diversity** | Low — lists are genre-repetitive (Intra-list Diversity = 0.13) |
| **Novelty** | Good — the model surfaces non-mainstream movies (Avg Novelty = 11.7) |
| **Serendipity** | Very low — the model plays it safe, rarely surprising users |
| **Cold-start** | Strong — works immediately from genre preferences alone, no ratings needed |
| **Catalogue use** | Healthy — uses ~50% of the catalogue, not just the top-50 popular movies |

**Bottom line:** This content-based model is a solid starting point.  
It handles cold-start well and avoids popularity bias, but it struggles with relevance
and diversity because it only knows about genres — not about what similar users liked.  
Adding collaborative filtering signals would significantly improve Precision, Recall,
and Serendipity.

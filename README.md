# Movie Recommendation System

Personalised movie recommendations and viewer taste personas, built from the 1,000,209 ratings of
**MovieLens 1M**: exploratory analysis, K-Means clustering checked against three other methods,
and eleven models compared under one leak-free evaluation protocol. The best model, **EASE**,
makes top-10 lists that are **35% better than recommending the most popular movies**.

[![CI](https://github.com/Shivam3754/Movie-Recommendation-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Shivam3754/Movie-Recommendation-System/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[Try the live demo](https://movie-recommender-personas.vercel.app)**: pick a few movies and get
recommendations, your taste persona and "more like this", all computed in the browser.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/web_demo-dark.jpg">
  <img alt="The web demo: four example sci-fi picks, a search box, sample tastes to start from, the visitor's taste persona (Action and sci-fi thrill-seekers) and the top 10 recommendations from EASE, each with the liked movie that explains it" src="reports/figures/web_demo.jpg">
</picture>

## Results at a glance

| Question | Answer (all numbers from `python -m movierec report`) |
|---|---|
| Which model recommends best? | **EASE**: NDCG@10 **0.123** (95% CI 0.119 to 0.127), at least one liked movie in the top 10 for **52.5%** of viewers. Most popular scores 0.091. |
| Is the gap real? | EASE beats the runner-up, PureSVD, by 0.0036 NDCG (paired bootstrap 95% CI 0.0013 to 0.0059) and most popular by 0.032 (CI 0.028 to 0.036). |
| Does the best rating predictor give the best lists? | **No.** ALS matrix factorisation has the best RMSE (0.876) but the worst top-10 lists (NDCG 0.020). |
| Are there viewer segments? | **Five reproducible taste personas** (bootstrap ARI 0.954), but they overlap (silhouette 0.151) and density-based HDBSCAN finds no separate groups: taste is a continuum. |
| Do demographics explain taste? | Only partly. Cramér's V is 0.27 for gender, 0.18 for age and 0.16 for occupation. |
| What about brand-new viewers? | Most popular wins for the first 5 ratings; item-kNN takes over at 10 and EASE at 15. |
| Do movies cluster by genre? | Not much. 12 clusters learned from who likes what agree with genres at NMI 0.20. |

## What's inside

| Part | Where | What it does |
|---|---|---|
| Exploratory analysis | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) | Data quality, rating habits, the popularity long tail, session-based rating, genres, eras, demographics |
| Clustering | [`notebooks/02_clustering.ipynb`](notebooks/02_clustering.ipynb) | Taste features, PCA, choosing k with 5 criteria plus stability, K-Means vs Gaussian mixture vs Ward vs HDBSCAN, persona profiles, movie clusters |
| Recommenders | [`notebooks/03_recommenders.ipynb`](notebooks/03_recommenders.ipynb) | Evaluation protocol, live EASE run, full benchmark, rating vs ranking, cold start |
| Library | [`src/movierec/`](src/movierec) | Data download with checksum, splits, features, 11 models, metrics, clustering, report and charts |
| Full study | `python -m movierec report` | Re-runs everything and writes [`reports/results.md`](reports/results.md), every figure in [`reports/figures/`](reports/figures) and every table in [`reports/metrics/`](reports/metrics) |
| Web demo | [`web/index.html`](web/index.html) | Golden-ratio layout, search as you type, recommendations with their reasons, taste persona, and the analysis in tabs (personas, models, movie map, data); models exported by `python -m movierec export-web`, published as a static site on Vercel |
| Streamlit app | [`app/streamlit_app.py`](app/streamlit_app.py) | Recommendations for new and existing viewers, persona card, similar movies |
| Tests | [`tests/`](tests) | 98 tests on a synthetic MovieLens-shaped dataset, run by GitHub Actions on Python 3.11 and 3.13 |

## Key findings

### 1. The data: sparse, positive, popularity-skewed and session-based

* Only **4.47%** of user-movie pairs have a rating; **58%** of ratings are 4 or 5 stars.
* The most-rated 10% of movies collect **44.5%** of all ratings (Gini 0.63).
* **63%** of viewers made all their ratings within 24 hours of their first, so the evaluation splits each viewer's history by time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/eda_long_tail-dark.png">
  <img alt="Lorenz curve of ratings per movie: the most-rated 10% of movies collect 44.5% of all ratings" src="reports/figures/eda_long_tail.png">
</picture>

### 2. Five taste personas

Each viewer is described by 20 features of *what* they watch: genre lift (their genre mix against
everyone's, 18 features), the share of pre-1970 films and the average release year. The features
are standardised and reduced to 8 principal components (75.0% of the variance), then clustered.
k = 5 has the best average rank over silhouette, Calinski-Harabasz, Davies-Bouldin and bootstrap
stability.

| Persona | Viewers | Watches more than average | Median ratings | Women |
|---|---|---|---|---|
| Big-appetite generalists | 2,199 (36%) | Children's ×1.2, Animation ×1.2, Fantasy ×1.2 | 181 | 22% |
| Arthouse & drama lovers | 1,197 (20%) | Documentary ×1.8, Drama ×1.6, Romance ×1.3 | 55 | 38% |
| Action & sci-fi thrill-seekers | 1,037 (17%) | Sci-Fi ×2.2, Action ×2.0, Horror ×1.8 | 65 | 13% |
| Classic-film buffs | 931 (15%) | Film-Noir ×2.7, Documentary ×1.8, Mystery ×1.7 | 104 | 28% |
| Family & feel-good fans | 676 (11%) | Children's ×2.2, Animation ×2.0, Musical ×2.0 | 58 | 54% |

28% of all viewers are women. "×2.2" means the persona's share of ratings in that genre is 2.2 times the share across all viewers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/personas_genre_heatmap-dark.png">
  <img alt="Heatmap of genre lift for the five personas: what each persona watches more or less than the average viewer" src="reports/figures/personas_genre_heatmap.png">
</picture>

**How robust are they?** Refitting on 20 random 80% subsamples reproduces the same partition
(adjusted Rand index 0.954). But the silhouette is only 0.151, a Gaussian mixture and Ward
linkage agree with K-Means only partly (ARI 0.25 and 0.37), and HDBSCAN finds no dense cluster at
any minimum size from 10 to 200. Viewers' tastes form one continuous space; the personas are
stable regions of it, which is what a segment is for, not naturally separate groups.

### 3. Movies cluster by audience, not by genre

Movies with 50+ ratings (2,514) get a 32-dimensional embedding from an SVD of the user-centred
rating matrix, so two movies are close when the same people like them. Twelve K-Means clusters
agree with each movie's first genre at only NMI 0.20: clusters mix genres that share an audience,
an era or a level of acclaim (for example "Drama & Thriller · 1950s · ★4.1" holds *The Wizard of
Oz*, *2001: A Space Odyssey* and *Casablanca*).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/movie_clusters_map-dark.png">
  <img alt="t-SNE map of 2,514 movie embeddings with one of the 12 movie clusters highlighted per panel" src="reports/figures/movie_clusters_map.png">
</picture>

### 4. Eleven models, one protocol

Every model is tuned on a validation split and evaluated once on the test split, ranking the
whole catalogue of 3,883 movies for each of 5,968 test viewers (a hidden 4- or 5-star rating is a
hit).

| Model | Family | NDCG@10 (95% CI) | Hit rate | Catalogue coverage | Long-tail share |
|---|---|---|---|---|---|
| **EASE** (linear autoencoder) | Collaborative | **0.123 (0.119–0.127)** | 52.5% | 16.9% | 2.3% |
| PureSVD (truncated SVD) | Collaborative | 0.119 (0.115–0.124) | 50.0% | 17.1% | 4.0% |
| Item-kNN (cosine) | Collaborative | 0.117 (0.113–0.121) | 50.6% | 15.8% | 1.9% |
| Taste clusters (K-Means) | Clustering | 0.108 (0.104–0.111) | 45.3% | 13.9% | 2.9% |
| Most popular | Baseline | 0.091 (0.088–0.095) | 39.2% | 3.2% | 0.0% |
| Top rated (Bayesian average) | Baseline | 0.089 (0.085–0.092) | 38.2% | 3.4% | 0.0% |
| Content-based (genres + decade) | Content-based | 0.034 (0.032–0.037) | 19.1% | 51.3% | 58.7% |
| Biased MF (ALS), tuned for RMSE | Collaborative | 0.020 (0.019–0.022) | 15.3% | 14.6% | 78.4% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/models_ranking-dark.png">
  <img alt="Bar chart of test NDCG@10 with 95% confidence intervals: EASE first, then PureSVD and item-kNN; content-based and RMSE-tuned matrix factorisation last" src="reports/figures/models_ranking.png">
</picture>

Item-kNN led on the validation split (0.113 against 0.108 for EASE) but finished third on test, a
reminder to tune on one split and report on another. EASE fitted in 2.6 seconds in this run: its
weights have a closed-form solution, so there is no training loop to tune.

**Predicting stars is a different problem.** For rating prediction (RMSE on the same test split):

| Model | RMSE | MAE |
|---|---|---|
| Biased MF (ALS) | 0.876 | 0.689 |
| Item-kNN (baseline-adjusted) | 0.882 | 0.689 |
| Taste clusters (K-Means) | 0.920 | 0.723 |
| Baseline (user + movie bias) | 0.921 | 0.723 |
| Global mean | 1.147 | 0.944 |

The most accurate star predictor fills its top-10 lists with little-known movies (78% from the
long tail) and ranks last. RMSE only scores movies people chose to rate; a top-10 list has to
choose from everything.

### 5. Cold start

20% of viewers are removed from training. Each reveals their first n ratings and is scored on
what they rated after their first 20 (1,070 viewers have enough later ratings), NDCG@10:

| First n ratings | Most popular | Taste clusters | Item-kNN | PureSVD | EASE |
|---|---|---|---|---|---|
| 1 | **0.260** | 0.204 | 0.161 | 0.195 | 0.163 |
| 2 | **0.262** | 0.214 | 0.211 | 0.220 | 0.205 |
| 3 | **0.265** | 0.230 | 0.236 | 0.240 | 0.225 |
| 5 | **0.272** | 0.243 | 0.264 | 0.266 | 0.260 |
| 10 | 0.294 | 0.266 | **0.311** | 0.280 | 0.278 |
| 15 | 0.309 | 0.291 | **0.354** | 0.315 | 0.316 |
| 20 | 0.322 | 0.323 | **0.405** | 0.368 | 0.375 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/cold_start-dark.png">
  <img alt="Line chart of NDCG@10 against the number of onboarding ratings: most popular leads up to 5 ratings, item-kNN leads from 10" src="reports/figures/cold_start.png">
</picture>

## What a streaming product team could do with this

1. **Use EASE for "Recommended for you".** It is the most accurate model here, fits in seconds and explains itself: every recommendation traces back to a movie the viewer liked.
2. **Ask new viewers for about a dozen ratings** and show popular titles until then; personalisation overtakes popularity between 5 and 15 ratings.
3. **Use personas to describe and to explain, not to rank.** They are stable and easy to name ("popular with Classic-film buffs, like you"), but a persona-based recommender loses to item-level models (NDCG 0.108 against 0.123).
4. **Watch catalogue exposure.** EASE reaches 16.9% of the catalogue and only 2.3% of its slots go to the long tail. A diversity re-ranker would be the next experiment if exposure matters to the business.
5. **Choose models with the metric of the product decision.** Selecting by RMSE would have shipped the worst list-maker.

## How it was evaluated

* **Split:** for each viewer, the most recent 20% of ratings form the test set (ties in timestamp are broken randomly with a fixed seed). A validation split is carved from the training data the same way and is the only data used for tuning. Train 800,193 ratings, test 200,016.
* **Metrics:** NDCG@10 with binary relevance (test rating of 4 or more), precision, recall and hit rate, plus catalogue coverage, long-tail share (slots outside the 10% most-rated movies), novelty and intra-list diversity. 95% confidence intervals come from 1,000 bootstrap resamples of viewers; model differences use a paired bootstrap on the same viewers.
* **Models:** most popular, top rated (Bayesian average), content-based (TF-IDF genres plus decade), item-kNN (cosine, and a baseline-adjusted version for ratings), PureSVD, biased matrix factorisation (ALS), EASE, cluster-based CF on the taste personas, and the global-mean and user-plus-movie-bias baselines.
* **Clustering:** StandardScaler, PCA (8 components), K-Means with k chosen by consensus over silhouette, Calinski-Harabasz, Davies-Bouldin and bootstrap stability, Gaussian-mixture BIC as a second opinion, then Gaussian mixture, Ward and HDBSCAN as cross-checks and chi-square tests with Cramér's V against gender, age and occupation.
* **Web demo:** the browser keeps each movie's 100 strongest EASE weights, quantised to integers. That version scores NDCG@10 0.121 on the same test split, against 0.123 for the full model. Persona assignment in the browser matches the Python model.

Everything is seeded (seed 42), and every number in this README comes from the saved output of `python -m movierec report` (in `reports/`) or `python -m movierec export-web`.

## Quick start

```bash
git clone https://github.com/Shivam3754/Movie-Recommendation-System.git
cd Movie-Recommendation-System
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,dev]"         # or: pip install -r requirements-dev.txt && pip install -e .

python -m movierec download         # MovieLens 1M, checksum-verified (about 6 MB)
python -m movierec report           # the full study, about 8 minutes: reports/
python -m movierec export-web       # models for the browser demo: web/data/
python -m movierec serve-web        # open http://127.0.0.1:8000/local.html
python -m movierec build-site       # the demo as a static site in site/, for any host
streamlit run app/streamlit_app.py  # the Streamlit app
pytest                              # 98 tests, no download needed
```

The same steps are available as `make data`, `make report`, `make web`, `make serve`, `make site`, `make app`, `make notebooks` and `make test`. The live demo is `site/` deployed with `npx vercel deploy site --prod`; the page needs no server code, so any static host works.

Recommendations from the command line:

```console
$ python -m movierec recommend --likes "Toy Story" "Aladdin" "Lion King" -k 5
You like: Toy Story (1995); Aladdin (1992); The Lion King (1994)
Closest persona: Family & feel-good fans

 movie_id                       title                                          genres    because_you_liked
      595 Beauty and the Beast (1991)                  Animation, Children's, Musical The Lion King (1994)
     3114          Toy Story 2 (1999)                   Animation, Children's, Comedy     Toy Story (1995)
     2355         A Bug's Life (1998)                   Animation, Children's, Comedy     Toy Story (1995)
     2081   The Little Mermaid (1989) Animation, Children's, Comedy, Musical, Romance       Aladdin (1992)
       34                 Babe (1995)                       Children's, Comedy, Drama     Toy Story (1995)

$ python -m movierec similar "Fargo" -k 5
Movies similar to Fargo (1996):

 movie_id                           title                              genres
      296             Pulp Fiction (1994)                        Crime, Drama
      593 The Silence of the Lambs (1991)                     Drama, Thriller
      318 The Shawshank Redemption (1994)                               Drama
       50       The Usual Suspects (1995)                     Crime, Thriller
     1617        L.A. Confidential (1997) Crime, Film-Noir, Mystery, Thriller
```

`python -m movierec recommend --user 42` does the same for an existing MovieLens viewer.

<details>
<summary>The Streamlit app</summary>

<img alt="Streamlit app: four picked sci-fi movies, ten EASE recommendations with the liked movie behind each one, and the visitor's taste persona" src="reports/figures/streamlit_app.png">

</details>

## Project structure

```text
├── app/streamlit_app.py        Streamlit front end
├── data/README.md              how the data is downloaded (raw files are not committed)
├── notebooks/                  01 EDA · 02 clustering · 03 recommenders (executed, with outputs)
├── reports/
│   ├── figures/                every chart, light and dark
│   ├── metrics/                every table and summary.json
│   └── results.md              generated results tables
├── src/movierec/
│   ├── data.py                 download, checksum, loading, validation
│   ├── split.py                per-user temporal split
│   ├── interactions.py         sparse user × movie matrices
│   ├── features.py             content and taste features
│   ├── clustering.py           personas, choice of k, method comparison, movie clusters
│   ├── models/                 11 recommenders behind one interface
│   ├── metrics.py, evaluation.py
│   ├── experiments.py          benchmarks, cold start, clustering study
│   ├── report.py, plots.py     python -m movierec report
│   ├── service.py              train-once, query-many recommender (CLI, app)
│   └── webexport.py            models to JSON, local preview and static site for the demo
├── tests/                      pytest suite on synthetic data
└── web/                        the browser demo (index.html) and its link-preview card
```

## Limitations and next steps

* MovieLens 1M was collected from 2000 to 2003 and contains explicit ratings only. A streaming service would also have views, watch time and a changing catalogue.
* Offline NDCG measures how well a model predicts what people rated next, not what they would have enjoyed if shown. An online A/B test is the real judge.
* EASE favours well-known movies. Worth trying next: diversity-aware re-ranking, sequence-aware models for the session-based rating behaviour, and a hybrid with content embeddings (plot summaries) for movies without ratings.

## Data and licence

The code is MIT-licensed ([LICENSE](LICENSE)). The data is **not** included: MovieLens 1M is
provided by GroupLens Research for research use and may not be redistributed (see
[`data/README.md`](data/README.md)). GroupLens does not endorse this project.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
> *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19. https://doi.org/10.1145/2827872

EASE: Harald Steck. 2019. Embarrassingly Shallow Autoencoders for Sparse Data. *The Web Conference 2019*.

"""Export the trained models to compact JSON for the browser demo in ``web/``.

The demo runs entirely in the visitor's browser, so the models have to ship as data:

``movies.json``
    The catalogue, one record per line, in the model's item order: title, year, genres,
    number of ratings, mean rating, movie cluster and position on the movie map. No
    individual ratings and nothing about users.
``neighbors.json``
    One record per movie, aligned with ``movies.json``. ``ease_to``/``ease_w`` hold the
    movie's strongest positive EASE weights (quantised to integers on one global scale), so
    a visitor's scores are the sum of the rows of the movies they picked. ``similar_to``/
    ``similar_w`` hold the most similar movies by shrunk cosine similarity.
``insights.json``
    Everything else the page shows: personas and the fitted scaler, PCA and K-Means
    centres needed to place a visitor in a persona, the benchmark and cold-start results,
    headline EDA numbers, and how closely the sparsified EASE agrees with the full model.

``python -m movierec export-web`` writes the three files to ``web/data`` after
``python -m movierec report`` has produced ``reports/metrics``.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import date
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.manifold import TSNE

from . import config, eda
from .data import GENRES, MovieLens, load_movielens
from .evaluation import evaluate_ranking
from .experiments import analyze_movie_clusters, make_splits
from .interactions import Interactions, binarize
from .models import EASE
from .models.base import Recommender, popularity_tiebreak
from .report import movie_cluster_label
from .service import MovieRecommender

WEB_DIR = config.PROJECT_ROOT / "web"
MIN_RATINGS = 20  # same floor as MovieRecommender.recommend_for_movies
EASE_NEIGHBORS = 100
SIMILAR_NEIGHBORS = 12
QUANT_LEVELS = 9999

# Sample tastes the page offers as one-click starting points (MovieLens movie ids).
PRESETS = {
    "Sci-fi classics": [260, 541, 1214, 1240],  # Star Wars, Blade Runner, Alien, The Terminator
    "90s crime": [296, 608, 50, 1089],  # Pulp Fiction, Fargo, Usual Suspects, Reservoir Dogs
    "Animated favourites": [1, 588, 364, 595],  # Toy Story, Aladdin, Lion King, Beauty & Beast
    "Romantic comedies": [
        1307,
        539,
        597,
        2671,
    ],  # Harry & Sally, Sleepless, Pretty Woman, Notting Hill
    "Golden-age classics": [
        912,
        923,
        904,
        910,
    ],  # Casablanca, Citizen Kane, Rear Window, Some Like It Hot
    "Horror nights": [
        1258,
        593,
        1219,
        1997,
    ],  # The Shining, Silence of the Lambs, Psycho, The Exorcist
}


# --------------------------------------------------------------------------- sparsifying


def strongest_per_row(W: np.ndarray, k: int, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column indices and values of each row's ``k`` largest entries among ``allowed`` columns.

    The diagonal is never selected. Rows come back sorted from largest to smallest.
    """
    W = np.array(W, dtype=np.float32, copy=True)
    W[:, ~allowed] = -np.inf
    np.fill_diagonal(W, -np.inf)
    k = min(k, int(allowed.sum()) - 1)
    part = np.argpartition(-W, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(W, part, axis=1)
    order = np.argsort(-values, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(values, order, axis=1)


def quantize(values: np.ndarray, levels: int = QUANT_LEVELS) -> tuple[np.ndarray, float]:
    """Map positive weights to integers 0..levels on one global scale (negatives become 0)."""
    scale = float(values[np.isfinite(values)].max()) / levels
    q = np.rint(np.where(np.isfinite(values), values, 0.0) / scale)
    return np.clip(q, 0, levels).astype(np.int32), scale


def sparse_top_k(
    liked: np.ndarray, to: list[np.ndarray], w: list[np.ndarray], popular: np.ndarray, k: int
) -> np.ndarray:
    """Recommendations exactly as the page computes them (summed sparse rows, then popularity)."""
    scores = np.zeros(len(to))
    for i in liked:
        np.add.at(scores, to[i], w[i])
    scores[liked] = 0.0
    ranked = np.argsort(-scores, kind="stable")
    top = [int(j) for j in ranked[:k] if scores[j] > 0]
    if len(top) < k:  # too few neighbours: fill with the most-rated movies, like the page
        taken = set(top) | {int(i) for i in liked}
        top += [int(j) for j in popular if int(j) not in taken][: k - len(top)]
    return np.asarray(top)


def ease_agreement(
    rec: MovieRecommender,
    to: list[np.ndarray],
    w: list[np.ndarray],
    popular: np.ndarray,
    sizes=(1, 3, 5, 10),
    n_sets: int = 300,
    k: int = 10,
    seed: int = config.SEED,
) -> list[dict]:
    """How often the sparsified browser scores reproduce the full EASE top-k.

    Liked sets are drawn from real users' 4- and 5-star ratings, the way a visitor would
    pick movies they enjoyed.
    """
    rng = np.random.default_rng(seed)
    R = rec.data_.R
    item_ids = rec.data_.item_ids
    rows = []
    for size in sizes:
        overlaps, same_first = [], []
        while len(overlaps) < n_sets:
            user = int(rng.integers(R.shape[0]))
            start, end = R.indptr[user], R.indptr[user + 1]
            liked_pool = R.indices[start:end][R.data[start:end] >= 4]
            if len(liked_pool) < size:
                continue
            liked = rng.choice(liked_pool, size, replace=False)
            exact = rec.recommend_for_movies(list(item_ids[liked]), k)["movie_id"].to_numpy()
            approx = item_ids[sparse_top_k(liked, to, w, popular, k)]
            overlaps.append(len(set(exact) & set(approx)) / k)
            same_first.append(bool(exact[0] == approx[0]))
        rows.append(
            {
                "liked_movies": size,
                "overlap_at_10": float(np.mean(overlaps)),
                "same_top_pick": float(np.mean(same_first)),
                "sets": n_sets,
            }
        )
    return rows


class SparseEASE(Recommender):
    """EASE with each row cut to its strongest quantised weights, as shipped to the page."""

    name = "EASE, browser version"

    def __init__(self, l2: float, neighbors: int = EASE_NEIGHBORS, min_ratings: int = MIN_RATINGS):
        self.l2 = l2
        self.neighbors = neighbors
        self.min_ratings = min_ratings

    def fit(self, train: Interactions) -> SparseEASE:
        super().fit(train)
        allowed = train.item_counts() >= self.min_ratings
        idx, values = strongest_per_row(EASE(self.l2).fit(train).weights_, self.neighbors, allowed)
        q, _ = quantize(values)
        rows = np.repeat(np.arange(train.n_items), idx.shape[1])
        keep = q.ravel() > 0
        self.weights_ = sp.csr_matrix(
            (q.ravel()[keep].astype(np.float64), (rows[keep], idx.ravel()[keep])),
            shape=(train.n_items, train.n_items),
        )
        self._popularity = popularity_tiebreak(train)
        return self

    def score_rows(self, R_rows: sp.csr_matrix) -> np.ndarray:
        scores = (binarize(R_rows) @ self.weights_).toarray()
        untouched = scores == 0  # the page fills short lists with the most-rated movies
        scores[untouched] = self._popularity[np.nonzero(untouched)[1]] - 1.0
        return scores


def held_out_quality(ml: MovieLens, l2: float) -> dict:
    """Test-split NDCG@10 of the full EASE and of the browser's sparse version."""
    splits = make_splits(ml)
    full = evaluate_ranking(EASE(l2).fit(splits.train), splits.train, splits.test).summary
    sparse = evaluate_ranking(SparseEASE(l2).fit(splits.train), splits.train, splits.test).summary
    keys = ("ndcg", "precision", "recall", "hit_rate")
    return {"full": {k: full[k] for k in keys}, "browser": {k: sparse[k] for k in keys}}


# --------------------------------------------------------------------------- personas


def persona_model(rec: MovieRecommender) -> dict:
    """The fitted featurizer, scaler, PCA and K-Means centres, for in-browser assignment."""
    featurizer, clusters = rec.featurizer_, rec.personas_
    return {
        "smoothing": featurizer.smoothing,
        "overall_share": featurizer.overall_share_.tolist(),
        "overall_pre_1970": float(featurizer.overall_pre_1970_),
        "overall_year": float(featurizer.overall_year_),
        "feature_names": featurizer.feature_names_,
        "scaler_mean": clusters.scaler_.mean_.tolist(),
        "scaler_scale": clusters.scaler_.scale_.tolist(),
        "pca_mean": clusters.pca_.mean_.tolist(),
        "pca_components": clusters.pca_.components_.tolist(),
        "pca_explained_variance_ratio": clusters.pca_.explained_variance_ratio_.tolist(),
        "centers": clusters.centers_.tolist(),
    }


def assign_persona(liked: np.ndarray, model: dict, genres: np.ndarray, years: np.ndarray) -> int:
    """Pure-NumPy twin of the page's persona code (used to check the two agree)."""
    n = len(liked)
    share = genres[liked].sum(axis=0) / n
    s = model["smoothing"]
    lift = np.log((share + s) / (np.asarray(model["overall_share"]) + s))
    features = np.r_[lift, np.mean(years[liked] < 1970), np.mean(years[liked])]
    scaled = (features - np.asarray(model["scaler_mean"])) / np.asarray(model["scaler_scale"])
    z = (scaled - np.asarray(model["pca_mean"])) @ np.asarray(model["pca_components"]).T
    return int(np.argmin(((np.asarray(model["centers"]) - z) ** 2).sum(axis=1)))


# --------------------------------------------------------------------------- helpers


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", double_precision=6))


def _strip_year(title: str, year: int) -> str:
    suffix = f" ({year})"
    return title[: -len(suffix)] if title.endswith(suffix) else title


def _write_lines(records: list, path: Path) -> None:
    """A JSON array with one compact record per line (diff- and editor-friendly)."""
    body = ",\n".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) for r in records)
    path.write_text("[\n" + body + "\n]\n", encoding="utf-8")


def _lorenz_points(curve: pd.DataFrame, n: int = 101) -> list[list[float]]:
    grid = np.linspace(0, 1, n)
    y = np.interp(grid, np.r_[0.0, curve["share_of_movies"]], np.r_[0.0, curve["share_of_ratings"]])
    return [[round(float(a), 3), round(float(b), 4)] for a, b in zip(grid, y, strict=True)]


# --------------------------------------------------------------------------- local preview and static site

LOCAL_PAGE = "local.html"
SITE_DIR = config.PROJECT_ROOT / "site"
SOCIAL_CARD = "social-card.png"  # 1200 x 630 link-preview image, kept next to web/index.html
_BASE_STYLE = (
    ":root{color-scheme:light}body{margin:0;font:14px system-ui,sans-serif}"
    "img{max-width:100%}[hidden]{display:none!important}"
)
_HEAD_TAG = re.compile(r"\s*(<title>.*?</title>|<meta\b[^>]*>|<link\b[^>]*>)", re.S)
_FAVICON = "data:image/svg+xml," + quote(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#d9a21f"/>'
    '<path d="M25 19v26l21-13z" fill="#14161b"/></svg>'
)


def split_head(page: str) -> tuple[list[str], str]:
    """Split the ``<title>``, ``<meta>`` and ``<link>`` tags that open a page from the rest."""
    tags, pos = [], 0
    while match := _HEAD_TAG.match(page, pos):
        tags.append(match.group(1))
        pos = match.end()
    return tags, page[pos:].lstrip()


def standalone_page(page: str, site_url: str | None = None, image: str | None = None) -> str:
    """Turn ``web/index.html`` (a page body, as Claude Artifacts expect) into a full document.

    The page's opening ``<title>``, ``<meta>`` and ``<link>`` tags move into ``<head>`` next to
    a favicon. Given the public ``site_url`` (and the file name of a preview ``image``), the
    head also gets the canonical link and the Open Graph and Twitter tags that let a shared
    link unfurl with a title, a description and a picture.
    """
    tags, body = split_head(page)
    tags = [tag for tag in tags if 'name="claude:' not in tag]
    head = [
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">',
        *tags,
        f'<link rel="icon" href="{_FAVICON}">',
    ]
    if site_url:
        url = site_url.rstrip("/") + "/"
        found = re.search(r"<title>(.*?)</title>", page, re.S)
        title = found.group(1).strip() if found else "Movie Recommendation System"
        found = re.search(r'<meta name="description" content="([^"]*)"', page)
        description = found.group(1) if found else title
        head += [
            f'<link rel="canonical" href="{url}">',
            '<meta property="og:type" content="website">',
            f'<meta property="og:url" content="{url}">',
            f'<meta property="og:title" content="{title}">',
            f'<meta property="og:description" content="{description}">',
            '<meta name="twitter:card" content="summary_large_image">',
        ]
        if image:
            head += [
                f'<meta property="og:image" content="{url}{image}">',
                '<meta property="og:image:width" content="1200">',
                '<meta property="og:image:height" content="630">',
                f'<meta property="og:image:alt" content="{title}: the movie picker and its '
                'recommendations">',
            ]
    head.append(f"<style>{_BASE_STYLE}</style>")
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n'
        + "\n".join(head)
        + f"\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


def _require_data(web_dir: Path) -> None:
    if not (web_dir / "data" / "neighbors.json").exists():
        raise FileNotFoundError(
            f"{web_dir / 'data'} is empty: run `python -m movierec export-web` first"
        )


def serve_web(port: int = 8000, web_dir: Path | None = None) -> None:
    """Serve the demo on http://127.0.0.1:<port> (the page needs HTTP to load its data files)."""
    import contextlib
    import functools
    import http.server

    web_dir = Path(web_dir) if web_dir is not None else WEB_DIR
    _require_data(web_dir)
    page = (web_dir / "index.html").read_text(encoding="utf-8")
    (web_dir / LOCAL_PAGE).write_text(standalone_page(page), encoding="utf-8")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web_dir))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Demo running at http://127.0.0.1:{port}/{LOCAL_PAGE} (press Ctrl+C to stop)")
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()


def build_site(
    out_dir: Path | None = None, web_dir: Path | None = None, site_url: str | None = None
) -> Path:
    """Write the demo as a static website: ``index.html``, ``data/`` and the social card.

    Any static host can serve the folder (``npx vercel deploy site --prod`` is how the live
    demo is published). ``data/`` is rewritten; other files already in ``out_dir``, such as
    Vercel's ``.vercel`` project link, are left alone.
    """
    web_dir = Path(web_dir) if web_dir is not None else WEB_DIR
    out_dir = Path(out_dir) if out_dir is not None else SITE_DIR
    _require_data(web_dir)
    shutil.rmtree(out_dir / "data", ignore_errors=True)
    (out_dir / "data").mkdir(parents=True)
    for path in sorted((web_dir / "data").glob("*.json")):
        shutil.copyfile(path, out_dir / "data" / path.name)
    card = web_dir / SOCIAL_CARD
    if card.exists():
        shutil.copyfile(card, out_dir / SOCIAL_CARD)
    page = (web_dir / "index.html").read_text(encoding="utf-8")
    html = standalone_page(page, site_url, SOCIAL_CARD if card.exists() else None)
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    return out_dir


# --------------------------------------------------------------------------- export


def export_web_data(
    ml: MovieLens | None = None,
    out_dir: Path | None = None,
    metrics_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Fit the production models and write ``movies.json``, ``neighbors.json``, ``insights.json``."""
    out_dir = Path(out_dir) if out_dir is not None else WEB_DIR / "data"
    metrics_dir = Path(metrics_dir) if metrics_dir is not None else config.METRICS_DIR
    summary_path = metrics_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} is missing: run `python -m movierec report` first")
    summary = json.loads(summary_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    ml = ml if ml is not None else load_movielens()

    def log(message: str) -> None:
        if verbose:
            print(message, flush=True)

    rec = MovieRecommender.from_study(ml).fit()
    log(f"fitted EASE (l2 = {rec.l2:g}) and {rec.n_personas} personas")
    item_ids = rec.data_.item_ids
    n_items = len(item_ids)
    counts = rec.counts_
    allowed = counts >= MIN_RATINGS
    popular = np.argsort(-counts, kind="stable")
    movies = rec.movies_

    # EASE rows: strongest positive weights towards recommendable movies.
    idx, values = strongest_per_row(rec.model_.weights_, EASE_NEIGHBORS, allowed)
    q, scale = quantize(values)
    ease_to = [row_idx[row_q > 0] for row_idx, row_q in zip(idx, q, strict=True)]
    ease_w = [row_q[row_q > 0] for row_q in q]
    agreement = ease_agreement(rec, ease_to, ease_w, popular)
    log("sparse EASE vs full model: " + ", ".join(
        f"{a['liked_movies']} liked -> {a['overlap_at_10']:.1%} overlap" for a in agreement))  # fmt: skip
    quality = held_out_quality(ml, rec.l2)
    log(
        f"test NDCG@10: full {quality['full']['ndcg']:.4f}, browser {quality['browser']['ndcg']:.4f}"
    )

    sim_idx, sim_values = strongest_per_row(rec.similarity_, SIMILAR_NEIGHBORS, allowed)

    # Persona model and a parity check of the pure-NumPy assignment against the service.
    model = persona_model(rec)
    genre_frac = rec.featurizer_.genres_
    years = rec.featurizer_.years_
    rng = np.random.default_rng(config.SEED)
    mismatches = 0
    for _ in range(500):
        liked = rng.choice(np.flatnonzero(allowed), int(rng.integers(1, 9)), replace=False)
        expected = rec.persona_for_movies(list(item_ids[liked]))["persona"]
        mine = rec.persona_profile_.iloc[assign_persona(liked, model, genre_frac, years)]["persona"]
        mismatches += int(mine != expected)
    if mismatches:
        raise AssertionError(f"persona re-implementation disagrees on {mismatches} of 500 sets")

    # Movie clusters and the 2-D map (same settings as the report's figure).
    clusters = analyze_movie_clusters(ml)
    coords = TSNE(
        n_components=2, perplexity=30, init="pca", random_state=config.SEED
    ).fit_transform(clusters.embedding)
    coords = coords - coords.min(axis=0)
    coords = np.rint(coords / coords.max() * 1000).astype(int)
    cluster_of = np.full(n_items, -1)
    cluster_of[clusters.items] = clusters.labels
    xy = np.full((n_items, 2), -1)
    xy[clusters.items] = coords
    cluster_profile = clusters.profile.copy()
    cluster_profile.insert(1, "name", cluster_profile.apply(movie_cluster_label, axis=1))
    log("movie map ready")

    mean_rating = np.asarray(rec.data_.R.sum(axis=0)).ravel() / np.maximum(counts, 1)
    catalogue = []
    for i in range(n_items):
        row = movies.iloc[i]
        year = int(row["year"])
        record = {
            "id": int(item_ids[i]),
            "title": _strip_year(str(row["title"]), year),
            "year": year,
            "genres": str(row["genres"]).split("|"),
            "ratings": int(counts[i]),
            "mean": round(float(mean_rating[i]), 3) if counts[i] else None,
        }
        if cluster_of[i] >= 0:
            record.update(cluster=int(cluster_of[i]), x=int(xy[i, 0]), y=int(xy[i, 1]))
        catalogue.append(record)
    _write_lines(catalogue, out_dir / "movies.json")

    neighbors = [
        {
            "ease_to": ease_to[i].tolist(),
            "ease_w": ease_w[i].tolist(),
            "similar_to": sim_idx[i][sim_values[i] > 0].tolist(),
            "similar_w": np.round(sim_values[i][sim_values[i] > 0], 4).tolist(),
        }
        for i in range(n_items)
    ]
    _write_lines(neighbors, out_dir / "neighbors.json")

    # Everything else the page shows, mostly straight from the study's output tables.
    def table(name: str) -> pd.DataFrame:
        return pd.read_csv(metrics_dir / f"{name}.csv")

    index_of = {int(m): i for i, m in enumerate(item_ids)}
    profile = rec.persona_profile_
    curve, _ = eda.popularity_concentration(ml.ratings)
    insights = {
        "meta": {
            "generated": date.today().isoformat(),
            "dataset": "MovieLens 1M (GroupLens Research, University of Minnesota)",
            "citation": (
                "F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History "
                "and Context. ACM Transactions on Interactive Intelligent Systems 5(4): 19."
            ),
            "doi": "https://doi.org/10.1145/2827872",
            "ease_l2": rec.l2,
            "ease_neighbors": EASE_NEIGHBORS,
            "ease_weight_scale": scale,
            "similarity_shrinkage": rec.shrinkage,
            "min_ratings_to_recommend": MIN_RATINGS,
            "recommendable_movies": int(allowed.sum()),
            "popular_order": popular[:200].tolist(),
        },
        "genres": list(GENRES),
        "presets": [
            {"name": name, "movies": [index_of[m] for m in ids]} for name, ids in PRESETS.items()
        ],
        "agreement": agreement,
        "held_out_quality": quality,
        "persona_model": model,
        "personas": {
            "chosen_k": int(summary["personas"]["chosen_k"]),
            "profile": _records(profile),
            "genre_lift": json.loads(
                rec.persona_genre_lift_.to_json(orient="split", double_precision=4)
            ),
            "k_selection": _records(table("personas_k_selection")),
            "method_comparison": _records(table("personas_method_comparison")),
            "demographics": _records(table("personas_demographics")),
            "hdbscan": _records(table("personas_hdbscan_sweep")),
            "silhouette": summary["personas"]["silhouette"],
            "stability_ari": summary["personas"]["stability_ari"],
            "pca_variance_explained": summary["personas"]["pca_variance_explained"],
        },
        "movie_clusters": {
            "chosen_k": int(clusters.chosen_k),
            "movies_clustered": int(len(clusters.items)),
            "nmi_vs_primary_genre": float(clusters.profile.attrs["nmi_vs_primary_genre"]),
            "profile": _records(
                cluster_profile[
                    [
                        "cluster",
                        "name",
                        "movies",
                        "top_genres",
                        "median_year",
                        "mean_rating",
                        "examples",
                    ]
                ]  # fmt: skip
            ),
        },
        "benchmarks": {
            "ranking": summary["ranking"],
            "rating": summary["rating"],
            "significance": summary["ranking_significance"],
            "best_params": summary["best_params"],
            "splits": summary["splits"],
        },
        "cold_start": summary["cold_start"],
        "eda": {
            "stats": summary["eda"],
            "rating_distribution": _records(table("eda_rating_distribution")),
            "genres": _records(table("eda_genres")),
            "decades": _records(table("eda_decades")),
            "long_tail": _lorenz_points(curve),
            "top_rated": _records(table("eda_top_rated").head(10)),
        },
    }
    (out_dir / "insights.json").write_text(
        json.dumps(insights, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    sizes = {p.name: p.stat().st_size for p in sorted(out_dir.glob("*.json"))}
    log("wrote " + ", ".join(f"{name} ({size / 1e6:.2f} MB)" for name, size in sizes.items()))
    return {"agreement": agreement, "sizes": sizes}

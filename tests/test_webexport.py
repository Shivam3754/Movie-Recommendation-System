from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from movierec.clustering import TasteClusters
from movierec.experiments import make_splits
from movierec.features import TasteFeaturizer
from movierec.webexport import (
    SparseEASE,
    _lorenz_points,
    _strip_year,
    _write_lines,
    assign_persona,
    build_site,
    persona_model,
    quantize,
    serve_web,
    sparse_top_k,
    split_head,
    standalone_page,
    strongest_per_row,
)


def test_strongest_per_row_skips_the_diagonal_and_disallowed_movies():
    W = np.random.default_rng(0).normal(size=(8, 8)) + 10 * np.eye(8)  # a huge diagonal
    allowed = np.ones(8, dtype=bool)
    allowed[[2, 5]] = False
    idx, values = strongest_per_row(W, 3, allowed)
    assert idx.shape == values.shape == (8, 3)
    for row in range(8):
        assert row not in idx[row]
        assert not set(idx[row]) & {2, 5}
        assert (np.diff(values[row]) <= 0).all()
        candidates = [c for c in range(8) if c != row and allowed[c]]
        assert set(idx[row]) == set(sorted(candidates, key=lambda c: -W[row, c])[:3])
    idx, _ = strongest_per_row(W, 100, allowed)  # k is capped at what every row can supply
    assert idx.shape == (8, 5)


def test_quantize_maps_weights_to_integers_on_one_scale():
    values = np.array([[0.42, 1.0, -0.1], [-np.inf, 0.0, 0.7]])
    q, scale = quantize(values, levels=10)
    assert scale == pytest.approx(0.1)
    np.testing.assert_array_equal(q, [[4, 10, 0], [0, 0, 7]])
    assert q.dtype == np.int32


def test_sparse_top_k_fills_short_lists_with_popular_movies():
    to = [
        np.array([4, 2]),
        np.array([0]),
        np.array([], int),
        np.array([1]),
        np.array([0]),
        np.array([3]),
    ]
    w = [
        np.array([3, 3]),
        np.array([1]),
        np.array([], int),
        np.array([2]),
        np.array([9]),
        np.array([1]),
    ]
    popular = np.array([3, 0, 5, 1, 4, 2])
    # ties go to the lower index (2 before 4), then the most popular unseen movies
    np.testing.assert_array_equal(sparse_top_k(np.array([0]), to, w, popular, k=4), [2, 4, 3, 5])
    # movie 4 points back at movie 0, which is already liked: it is never recommended
    np.testing.assert_array_equal(sparse_top_k(np.array([0, 4]), to, w, popular, k=3), [2, 3, 5])


def test_browser_ease_scores_like_the_page(splits_for_web):
    train = splits_for_web.train
    model = SparseEASE(l2=50.0, neighbors=10, min_ratings=20).fit(train)
    per_row = np.diff(model.weights_.indptr)
    assert per_row.max() <= 10
    allowed = train.item_counts() >= 20
    assert not model.weights_[:, ~allowed].nnz  # rare movies are never a target
    scores = model.score(np.arange(5))
    assert scores.shape == (5, train.n_items)
    assert (scores[model.score_rows(train.R[:5]) > 0] >= 1).all()  # quantised weights are >= 1
    assert (scores[scores <= 0] < 0).all()  # untouched movies sit below every scored one


@pytest.fixture(scope="module")
def splits_for_web(ml):
    return make_splits(ml)


def test_browser_persona_matches_the_python_model(ml, interactions):
    featurizer = TasteFeaturizer(ml.movies, interactions.item_ids).fit(interactions.X)
    clusters = TasteClusters(n_clusters=4).fit(featurizer.transform(interactions.X))
    model = json.loads(
        json.dumps(persona_model(SimpleNamespace(featurizer_=featurizer, personas_=clusters)))
    )
    rng = np.random.default_rng(3)
    for _ in range(100):
        liked = rng.choice(interactions.n_items, int(rng.integers(1, 11)), replace=False)
        row = sp.csr_matrix(
            (np.ones(len(liked)), (np.zeros(len(liked), int), liked)),
            shape=(1, interactions.n_items),
        )
        expected = int(clusters.predict(featurizer.transform(row))[0])
        assert assign_persona(liked, model, featurizer.genres_, featurizer.years_) == expected


def test_small_export_helpers(tmp_path):
    assert _strip_year("Toy Story (1995)", 1995) == "Toy Story"
    assert _strip_year("1984 (1984)", 1984) == "1984"
    assert _strip_year("Untitled", 1999) == "Untitled"

    curve = pd.DataFrame({"share_of_movies": [0.1, 0.5, 1.0], "share_of_ratings": [0.5, 0.9, 1.0]})
    points = _lorenz_points(curve, n=11)
    assert points[0] == [0.0, 0.0] and points[-1] == [1.0, 1.0]
    assert all(b2 >= b1 for (_, b1), (_, b2) in zip(points, points[1:], strict=False))

    records = [{"id": 1, "title": "Amélie"}, {"id": 2, "title": "Heat"}]
    path = tmp_path / "records.json"
    _write_lines(records, path)
    text = path.read_text(encoding="utf-8")
    assert json.loads(text) == records
    assert text.count("\n") == 4  # "[", one line per record, "]"
    assert "Amélie" in text  # kept readable, not \u-escaped


def test_the_local_preview_is_a_complete_html_document(tmp_path):
    html = standalone_page("<title>Demo</title><main>hello</main>")
    assert html.startswith("<!doctype html>")
    head, body = html.split("</head>")
    assert "<title>Demo</title>" in head and 'rel="icon"' in head
    assert "<main>hello</main>" in body and "<title>" not in body
    assert "og:" not in html  # link-preview tags need the public URL
    with pytest.raises(FileNotFoundError, match="export-web"):
        serve_web(web_dir=tmp_path)  # refuses to start before the data is exported
    with pytest.raises(FileNotFoundError, match="export-web"):
        build_site(out_dir=tmp_path / "site", web_dir=tmp_path)


def test_split_head_takes_only_the_opening_tags():
    page = '<title>A</title>\n<meta name="x" content="1">\n<link rel="y" href="z">\n<p><meta>'
    tags, rest = split_head(page)
    assert tags == ["<title>A</title>", '<meta name="x" content="1">', '<link rel="y" href="z">']
    assert rest == "<p><meta>"


def test_the_static_site_is_complete_and_unfurls_when_shared(tmp_path):
    web = tmp_path / "web"
    (web / "data").mkdir(parents=True)
    (web / "index.html").write_text(
        "<title>Movies &amp; more</title>\n"
        '<meta name="claude:viewport-fit-sides" content="cover">\n'
        '<meta name="description" content="Pick movies you love.">\n'
        "<style>main{}</style>\n<main>hello</main>",
        encoding="utf-8",
    )
    for name in ("insights.json", "movies.json", "neighbors.json"):
        (web / "data" / name).write_text("[]", encoding="utf-8")
    (web / "social-card.png").write_bytes(b"png")
    site = tmp_path / "site"
    (site / ".vercel").mkdir(parents=True)
    (site / ".vercel" / "project.json").write_text("{}", encoding="utf-8")
    (site / "data").mkdir()
    (site / "data" / "stale.json").write_text("[]", encoding="utf-8")

    assert build_site(out_dir=site, web_dir=web, site_url="https://demo.example.app") == site
    head, body = (site / "index.html").read_text(encoding="utf-8").split("</head>")
    assert "<title>Movies &amp; more</title>" in head and "claude:" not in head
    assert '<link rel="canonical" href="https://demo.example.app/">' in head
    assert '<meta property="og:title" content="Movies &amp; more">' in head
    assert '<meta property="og:description" content="Pick movies you love.">' in head
    assert '<meta property="og:image" content="https://demo.example.app/social-card.png">' in head
    assert body.strip().startswith("<body>\n<style>main{}</style>")
    assert sorted(p.name for p in (site / "data").iterdir()) == [
        "insights.json",
        "movies.json",
        "neighbors.json",
    ]
    assert (site / "social-card.png").read_bytes() == b"png"
    assert (site / ".vercel" / "project.json").exists()  # the host's project link survives

    (web / "social-card.png").unlink()
    build_site(out_dir=tmp_path / "bare", web_dir=web, site_url="https://demo.example.app")
    assert "og:image" not in (tmp_path / "bare" / "index.html").read_text(encoding="utf-8")

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.datasets import make_blobs

from movierec.clustering import (
    TasteClusters,
    _persona_name,
    _unique,
    bootstrap_stability,
    compare_methods,
    demographic_association,
    hdbscan_sweep,
    movie_embeddings,
    profile_movie_clusters,
    scan_kmeans,
    select_k,
)


@pytest.fixture(scope="module")
def blobs():
    features, truth = make_blobs(
        n_samples=[300, 200, 100], n_features=5, cluster_std=0.6, random_state=0
    )
    return features, truth


def test_taste_clusters_are_numbered_from_largest_to_smallest(blobs):
    features, _ = blobs
    clusters = TasteClusters(n_clusters=3, n_components=3).fit(features)
    np.testing.assert_array_equal(np.bincount(clusters.labels_), [300, 200, 100])
    np.testing.assert_array_equal(clusters.predict(features), clusters.labels_)
    for label, center in enumerate(clusters.centers_):  # centres follow the new numbering
        np.testing.assert_allclose(
            clusters.embedding_[clusters.labels_ == label].mean(axis=0), center, atol=1e-6
        )


def test_choosing_k_finds_the_true_number_of_groups(blobs):
    features, _ = blobs
    scan = scan_kmeans(features, range(2, 7))
    assert list(scan.columns) == [
        "k",
        "inertia",
        "silhouette",
        "calinski_harabasz",
        "davies_bouldin",
        "smallest_cluster_share",
    ]
    assert scan["inertia"].is_monotonic_decreasing  # the elbow curve only goes down
    stability = bootstrap_stability(features, range(2, 7), n_boot=5)
    assert stability.set_index("k").loc[3, "ari_mean"] > 0.95
    best, table = select_k(scan, stability)
    assert best == 3
    assert "mean_rank" in table


def test_select_k_breaks_ties_towards_fewer_clusters():
    scan = pd.DataFrame(
        {
            "k": [2, 3],
            "silhouette": [0.5, 0.4],
            "calinski_harabasz": [10.0, 20.0],
            "davies_bouldin": [1.0, 1.0],
        }
    )
    stability = pd.DataFrame({"k": [2, 3], "ari_mean": [0.9, 0.9]})
    assert select_k(scan, stability)[0] == 2


def test_other_clustering_families_agree_on_clear_groups(blobs):
    features, truth = blobs
    comparison = compare_methods(features, k=3, hdbscan_min_cluster_size=20)
    assert comparison.summary["method"].tolist() == [
        "K-Means",
        "Gaussian mixture",
        "Agglomerative (Ward)",
        "HDBSCAN (density)",
    ]
    assert (comparison.summary["ari_vs_kmeans"] > 0.9).all()
    assert comparison.agreement.shape == (4, 4)
    sweep = hdbscan_sweep(features, min_cluster_sizes=(20, 50))
    assert (sweep["clusters_found"] == 3).all()


def test_hdbscan_finds_no_dense_islands_in_uniform_noise():
    noise = np.random.default_rng(0).uniform(size=(600, 5))
    sweep = hdbscan_sweep(noise, min_cluster_sizes=(100,))
    assert sweep["clusters_found"].iloc[0] <= 1 or sweep["noise_share"].iloc[0] > 0.3


@pytest.mark.parametrize(
    ("top_genres", "top_lift", "pre_1970", "name"),
    [
        (["Drama", "Romance", "War"], 1.6, 0.40, "Classic-film buffs"),
        (["Film-Noir", "Mystery", "War"], 3.0, 0.10, "Classic-film buffs"),
        (["Comedy", "Drama", "Romance"], 1.2, 0.05, "Big-appetite generalists"),
        (["Children's", "Animation", "Musical"], 2.5, 0.05, "Family & feel-good fans"),
        (["Sci-Fi", "Action", "Horror"], 1.8, 0.05, "Action & sci-fi thrill-seekers"),
        (["Documentary", "Drama", "War"], 1.9, 0.10, "Arthouse & drama lovers"),
    ],
)
def test_persona_names_follow_the_genre_evidence(top_genres, top_lift, pre_1970, name):
    assert _persona_name(top_genres, top_lift, pre_1970) == name


def test_duplicate_persona_names_get_their_top_genre():
    names = _unique(
        ["Comedy lovers", "Comedy lovers", "Classic-film buffs"],
        [["Comedy"], ["Romance"], ["Drama"]],
    )
    assert names == ["Comedy lovers (Comedy)", "Comedy lovers (Romance)", "Classic-film buffs"]


def test_cramers_v_is_one_when_clusters_follow_gender(ml):
    users = ml.users.sort_values("user_id")
    by_gender = np.where(users["gender"] == "F", 0, 1 + (users["user_id"] % 2))  # 3 clusters
    table = demographic_association(by_gender, users).set_index("variable")
    assert table.loc["gender", "cramers_v"] == pytest.approx(1.0)
    random_labels = np.random.default_rng(0).integers(0, 3, len(users))
    table = demographic_association(random_labels, users).set_index("variable")
    assert (table["cramers_v"] < 0.25).all()


def test_movie_embeddings_are_unit_vectors_for_well_rated_movies(interactions):
    items, vectors = movie_embeddings(interactions.R, n_factors=6, min_ratings=20)
    counts = interactions.item_counts()
    assert (counts[items] >= 20).all()
    assert len(items) == (counts >= 20).sum()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)


def test_a_rare_genre_cannot_name_a_movie_cluster():
    # cluster 0: 18 comedies and 2 westerns; cluster 1: 20 dramas, 4 of them also comedies
    genres = ["Comedy"] * 18 + ["Western"] * 2 + ["Drama"] * 16 + ["Comedy|Drama"] * 4
    movies = pd.DataFrame(
        {
            "movie_id": np.arange(40),
            "title": [f"Movie {i}" for i in range(40)],
            "year": [1990] * 20 + [1960] * 20,
            "genres": genres,
        }
    )
    labels = np.repeat([0, 1], 20)
    R = sp.csr_matrix(np.random.default_rng(0).integers(1, 6, size=(30, 40)).astype(float))
    items, item_ids = np.arange(40), np.arange(40)
    floor = profile_movie_clusters(labels, items, R, item_ids, movies)
    assert floor.loc[0, "top_genres"][0] == "Comedy"  # Western has the higher lift but 10% share
    assert floor.loc[0, "top_genre_shares"][0] == pytest.approx(0.9)
    assert floor.loc[1, "top_genres"][0] == "Drama"
    no_floor = profile_movie_clusters(labels, items, R, item_ids, movies, min_genre_share=0.0)
    assert no_floor.loc[0, "top_genres"][0] == "Western"
    assert floor["median_year"].tolist() == [1990, 1960]
    assert floor.attrs["nmi_vs_primary_genre"] > 0

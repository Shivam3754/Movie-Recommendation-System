"""Clustering users into taste personas and movies into "watched-together" groups.

The workflow follows the usual unsupervised-learning checklist:

1. build interpretable features (:class:`~movierec.features.TasteFeaturizer`),
2. scale them and reduce noise with PCA,
3. choose k with several internal criteria (elbow, silhouette, Calinski-Harabasz,
   Davies-Bouldin, Gaussian-mixture BIC) *and* bootstrap stability,
4. cross-check K-Means against a Gaussian mixture, Ward linkage and density-based HDBSCAN,
5. profile the clusters and test whether they relate to demographics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import chi2_contingency
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize

from .data import GENRES
from .linalg import truncated_svd


class TasteClusters:
    """StandardScaler -> PCA -> K-Means, with clusters numbered from largest to smallest."""

    def __init__(
        self, n_clusters: int = 6, n_components: int = 8, random_state: int = 42, n_init: int = 20
    ):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.random_state = random_state
        self.n_init = n_init

    def fit(self, features: np.ndarray) -> TasteClusters:
        self.scaler_ = StandardScaler().fit(features)
        scaled = self.scaler_.transform(features)
        n_components = min(self.n_components, scaled.shape[1], max(1, scaled.shape[0] - 1))
        self.pca_ = PCA(n_components=n_components, random_state=self.random_state).fit(scaled)
        embedding = self.pca_.transform(scaled)
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, n_init=self.n_init, random_state=self.random_state
        ).fit(embedding)
        sizes = np.bincount(self.kmeans_.labels_, minlength=self.n_clusters)
        order = np.argsort(-sizes, kind="stable")
        self.relabel_ = np.empty(self.n_clusters, dtype=int)
        self.relabel_[order] = np.arange(self.n_clusters)
        self.labels_ = self.relabel_[self.kmeans_.labels_]
        self.centers_ = self.kmeans_.cluster_centers_[order]
        self.embedding_ = embedding
        return self

    def embed(self, features: np.ndarray) -> np.ndarray:
        return self.pca_.transform(self.scaler_.transform(features))

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.relabel_[self.kmeans_.predict(self.embed(features))]


# --------------------------------------------------------------------------- choosing k


def scan_kmeans(Z: np.ndarray, ks, random_state: int = 42, n_init: int = 10) -> pd.DataFrame:
    """Elbow and internal validity indices for K-Means over a range of k."""
    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(Z)
        labels = model.labels_
        rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(Z, labels),
                "calinski_harabasz": calinski_harabasz_score(Z, labels),
                "davies_bouldin": davies_bouldin_score(Z, labels),
                "smallest_cluster_share": np.bincount(labels).min() / len(labels),
            }
        )
    return pd.DataFrame(rows)


def scan_gmm(Z: np.ndarray, ks, random_state: int = 42) -> pd.DataFrame:
    """Bayesian information criterion of a full-covariance Gaussian mixture (lower is better)."""
    rows = []
    for k in ks:
        gmm = GaussianMixture(
            n_components=k, covariance_type="full", n_init=3, random_state=random_state
        ).fit(Z)
        rows.append({"k": k, "bic": gmm.bic(Z), "aic": gmm.aic(Z)})
    return pd.DataFrame(rows)


def bootstrap_stability(
    Z: np.ndarray,
    ks,
    n_boot: int = 20,
    sample_fraction: float = 0.8,
    random_state: int = 42,
) -> pd.DataFrame:
    """How reproducible is each k? Refit K-Means on random 80% subsamples and compare.

    Agreement with the full-data clustering is measured with the adjusted Rand index
    (1 = identical partitions, 0 = no better than chance).
    """
    rng = np.random.default_rng(random_state)
    n = len(Z)
    rows = []
    for k in ks:
        reference = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(Z)
        scores = []
        for b in range(n_boot):
            idx = rng.choice(n, size=int(sample_fraction * n), replace=False)
            labels = KMeans(n_clusters=k, n_init=5, random_state=random_state + 1 + b).fit_predict(
                Z[idx]
            )
            scores.append(adjusted_rand_score(reference[idx], labels))
        rows.append(
            {
                "k": k,
                "ari_mean": float(np.mean(scores)),
                "ari_std": float(np.std(scores)),
                "ari_min": float(np.min(scores)),
            }
        )
    return pd.DataFrame(rows)


def select_k(kmeans_scan: pd.DataFrame, stability: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    """Pick k by consensus: average rank over silhouette, Calinski-Harabasz, Davies-Bouldin
    and bootstrap stability (each criterion alone tends to favour a different k).
    """
    table = kmeans_scan.merge(stability[["k", "ari_mean"]], on="k")
    ranks = pd.DataFrame(
        {
            "silhouette": table["silhouette"].rank(ascending=False),
            "calinski_harabasz": table["calinski_harabasz"].rank(ascending=False),
            "davies_bouldin": table["davies_bouldin"].rank(ascending=True),
            "stability": table["ari_mean"].rank(ascending=False),
        }
    )
    table["mean_rank"] = ranks.mean(axis=1)
    best = int(table.sort_values(["mean_rank", "k"]).iloc[0]["k"])
    return best, table


def hdbscan_sweep(Z: np.ndarray, min_cluster_sizes=(10, 25, 50, 100, 200)) -> pd.DataFrame:
    """Density-based clustering at several resolutions: does taste space contain dense islands?"""
    rows = []
    for size in min_cluster_sizes:
        labels = HDBSCAN(min_cluster_size=size, copy=True).fit_predict(Z)
        clustered = labels >= 0
        rows.append(
            {
                "min_cluster_size": size,
                "clusters_found": len(np.unique(labels[clustered])),
                "noise_share": float(1 - clustered.mean()),
                "largest_cluster_share": float(np.bincount(labels[clustered]).max() / len(labels))
                if clustered.any()
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class MethodComparison:
    labels: dict[str, np.ndarray]
    summary: pd.DataFrame
    agreement: pd.DataFrame  # pairwise adjusted Rand index


def compare_methods(
    Z: np.ndarray, k: int, random_state: int = 42, hdbscan_min_cluster_size: int = 50
) -> MethodComparison:
    """Cluster the same embedding with four different families of algorithm."""
    labels = {
        "K-Means": KMeans(n_clusters=k, n_init=20, random_state=random_state).fit_predict(Z),
        "Gaussian mixture": GaussianMixture(
            n_components=k, covariance_type="full", n_init=3, random_state=random_state
        ).fit_predict(Z),
        "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(
            Z
        ),
        "HDBSCAN (density)": HDBSCAN(
            min_cluster_size=hdbscan_min_cluster_size, copy=True
        ).fit_predict(Z),
    }
    rows = []
    for method, lab in labels.items():
        clustered = lab >= 0
        n_clusters = len(np.unique(lab[clustered]))
        silhouette = (
            silhouette_score(Z[clustered], lab[clustered]) if n_clusters > 1 else float("nan")
        )
        sizes = np.bincount(lab[clustered]) if clustered.any() else np.array([0])
        rows.append(
            {
                "method": method,
                "clusters_found": n_clusters,
                "noise_share": float(1 - clustered.mean()),
                "largest_cluster_share": float(sizes.max() / len(lab)),
                "silhouette": silhouette,
                "ari_vs_kmeans": adjusted_rand_score(labels["K-Means"], lab),
            }
        )
    names = list(labels)
    agreement = pd.DataFrame(
        [[adjusted_rand_score(labels[a], labels[b]) for b in names] for a in names],
        index=names,
        columns=names,
    )
    return MethodComparison(labels, pd.DataFrame(rows), agreement)


# --------------------------------------------------------------------------- profiling


def _persona_name(top_genres: list[str], top_lift: float, pre_1970: float) -> str:
    """Readable name from a cluster's most over-represented genres (a labelling heuristic).

    The evidence (genre lifts, signature movies) is always reported next to the name.
    """
    first, first_two = top_genres[0], set(top_genres[:2])
    if pre_1970 >= 0.25 or first_two & {"Film-Noir", "Western"}:
        return "Classic-film buffs"
    if top_lift < 1.5:  # no genre is strongly over-represented
        return "Big-appetite generalists"
    if first in {"Fantasy", "Adventure"}:
        return "Fantasy & adventure fans"
    if first_two & {"Children's", "Musical", "Animation"}:
        return "Family & feel-good fans"
    if first_two & {"Action", "Sci-Fi", "Horror", "Thriller"}:
        return "Action & sci-fi thrill-seekers"
    if first_two & {"Documentary", "Drama", "Romance"}:
        return "Arthouse & drama lovers"
    if first_two & {"Crime", "Mystery"}:
        return "Crime & mystery fans"
    if "Comedy" in first_two:
        return "Comedy lovers"
    return f"{top_genres[0]} & {top_genres[1]} fans"


def _unique(names: list[str], top_genres: list[list[str]]) -> list[str]:
    seen: dict[str, int] = {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
    result = []
    for name, genres in zip(names, top_genres, strict=True):
        result.append(f"{name} ({genres[0]})" if seen[name] > 1 else name)
    return result


def profile_user_clusters(
    labels: np.ndarray,
    X: sp.csr_matrix,
    R: sp.csr_matrix,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    movies: pd.DataFrame,
    users: pd.DataFrame,
    genre_shares: np.ndarray,
    min_movie_support: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe each cluster: size, activity, genre lift, signature movies, demographics.

    Returns ``(profile, genre_lift)`` where ``genre_lift`` is clusters x genres
    (cluster genre share / population genre share; 1.0 = average).
    """
    k = int(labels.max()) + 1
    titles = movies.set_index("movie_id").loc[item_ids, "title"].to_numpy()
    years = movies.set_index("movie_id").loc[item_ids, "year"].to_numpy()
    counts = np.asarray(X.sum(axis=1)).ravel()
    item_reach = np.asarray(X.sum(axis=0)).ravel() / X.shape[0]  # share of users who rated it
    overall_share = (genre_shares * counts[:, None]).sum(axis=0) / counts.sum()
    demo = users.set_index("user_id").loc[user_ids]
    overall_age = demo["age_group"].value_counts(normalize=True)
    overall_occupation = demo["occupation"].value_counts(normalize=True)

    rows, lifts = [], []
    for c in range(k):
        members = labels == c
        Xc, Rc = X[members], R[members]
        share = (genre_shares[members] * counts[members, None]).sum(axis=0) / counts[members].sum()
        with np.errstate(invalid="ignore", divide="ignore"):  # a genre nobody watched: NaN
            lift = share / overall_share
        lifts.append(lift)
        top = [GENRES[i] for i in np.argsort(-lift)[:3]]
        reach = np.asarray(Xc.sum(axis=0)).ravel() / members.sum()
        supported = item_reach * X.shape[0] >= min_movie_support
        movie_lift = np.where(supported, reach / np.maximum(item_reach, 1e-12), 0.0)
        movie_lift[reach < 0.10] = 0  # must be watched by at least 10% of the cluster
        signature = [titles[i] for i in np.argsort(-movie_lift)[:3] if movie_lift[i] > 0]
        rated_years = years[Xc.indices]
        d = demo[members]
        age_lift = d["age_group"].value_counts(normalize=True) / overall_age
        occupation_lift = (
            d["occupation"].value_counts(normalize=True) / overall_occupation
        ).dropna()
        common = d["occupation"].value_counts()
        frequent = occupation_lift[common.reindex(occupation_lift.index).fillna(0) >= 30]
        occupation_lift = frequent if len(frequent) else occupation_lift  # tiny clusters
        rows.append(
            {
                "cluster": c,
                "users": int(members.sum()),
                "share_of_users": float(members.mean()),
                "median_ratings_per_user": float(np.median(counts[members])),
                "mean_rating": float(Rc.data.mean()),
                "share_pre_1970": float(np.mean(rated_years < 1970)),
                "mean_release_year": float(np.mean(rated_years)),
                "top_genres": top,
                "top_genre_lifts": [float(lift[GENRES.index(g)]) for g in top],
                "signature_movies": signature,
                "share_female": float((d["gender"] == "F").mean()),
                "most_over_represented_age": str(age_lift.idxmax()),
                "most_over_represented_occupation": str(occupation_lift.idxmax()),
            }
        )
    profile = pd.DataFrame(rows)
    names = [
        _persona_name(top, lifts[0], old)
        for top, lifts, old in zip(
            profile["top_genres"],
            profile["top_genre_lifts"],
            profile["share_pre_1970"],
            strict=True,
        )
    ]
    profile.insert(1, "persona", _unique(names, list(profile["top_genres"])))
    genre_lift = pd.DataFrame(lifts, index=profile["persona"], columns=list(GENRES))
    return profile, genre_lift


def demographic_association(labels: np.ndarray, demographics: pd.DataFrame) -> pd.DataFrame:
    """Chi-square test of independence and Cramer's V between clusters and each demographic.

    Cramer's V runs from 0 (no association) to 1 (clusters fully determined by the variable).
    """
    rows = []
    for column in ["gender", "age_group", "occupation"]:
        table = pd.crosstab(labels, demographics[column].to_numpy())
        chi2, p_value, dof, _ = chi2_contingency(table)
        n = table.to_numpy().sum()
        cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        rows.append(
            {
                "variable": column,
                "chi2": chi2,
                "dof": dof,
                "p_value": p_value,
                "cramers_v": cramers_v,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- movie clusters


def movie_embeddings(
    R: sp.csr_matrix, n_factors: int = 32, min_ratings: int = 50, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Latent movie vectors from an SVD of the user-mean-centred rating matrix.

    Centring on each user's mean means two movies end up close when the *same people like*
    them, not merely when both are popular. Only movies with ``min_ratings`` ratings are kept,
    because a vector learned from a handful of ratings is mostly noise. Rows are L2-normalised
    so that Euclidean K-Means behaves like clustering on cosine similarity.
    """
    R = sp.csr_matrix(R, dtype=np.float64, copy=True)
    counts = np.diff(R.indptr)
    means = np.asarray(R.sum(axis=1)).ravel() / np.maximum(counts, 1)
    R.data -= np.repeat(means, counts)
    _, s, Vt = truncated_svd(R, n_factors, random_state)
    items = np.flatnonzero(np.diff(R.tocsc().indptr) >= min_ratings)
    return items, normalize((Vt.T * s)[items])


def profile_movie_clusters(
    labels: np.ndarray,
    items: np.ndarray,
    R: sp.csr_matrix,
    item_ids: np.ndarray,
    movies: pd.DataFrame,
    n_examples: int = 4,
    min_genre_share: float = 0.15,
) -> pd.DataFrame:
    """Size, dominant genres, era, average rating and best-known titles per movie cluster.

    A cluster's genres are ranked by lift (how over-represented the genre is compared with the
    whole catalogue), but only among genres that tag at least ``min_genre_share`` of its movies.
    Without that floor, three Westerns in a cluster of 200 would name the cluster.
    """
    meta = movies.set_index("movie_id").loc[item_ids[items]]
    genres = meta["genres"].str.get_dummies(sep="|").reindex(columns=list(GENRES), fill_value=0)
    counts = np.diff(R.tocsc().indptr)[items]
    sums = np.asarray(R.sum(axis=0)).ravel()[items]
    overall = genres.mean(axis=0)
    rows = []
    for c in range(int(labels.max()) + 1):
        members = labels == c
        share = genres[members].mean(axis=0)
        lift = share / overall.replace(0, np.nan)
        common = lift[share >= min_genre_share].sort_values(ascending=False)
        rare = [g for g in share.sort_values(ascending=False).index if share[g] < min_genre_share]
        top = pd.concat([common, lift.loc[rare]]).dropna().head(3)
        best_known = np.argsort(-counts[members])[:n_examples]
        rows.append(
            {
                "cluster": c,
                "movies": int(members.sum()),
                "top_genres": list(top.index),
                "top_genre_lifts": [float(v) for v in top.to_numpy()],
                "top_genre_shares": [float(share[g]) for g in top.index],
                "median_year": int(np.median(meta["year"].to_numpy()[members])),
                "mean_rating": float(sums[members].sum() / counts[members].sum()),
                "median_ratings_per_movie": float(np.median(counts[members])),
                "examples": list(meta["title"].to_numpy()[members][best_known]),
            }
        )
    profile = pd.DataFrame(rows)
    primary = genres.idxmax(axis=1).to_numpy()  # first listed genre as a crude "main genre"
    profile.attrs["nmi_vs_primary_genre"] = float(normalized_mutual_info_score(primary, labels))
    return profile

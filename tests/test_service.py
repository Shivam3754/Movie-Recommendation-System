from __future__ import annotations

import numpy as np
import pytest

from movierec.service import MovieRecommender


@pytest.fixture(scope="module")
def rec(ml):
    return MovieRecommender(ml, l2=50.0, n_personas=4).fit()


def _ids(ml, movie_group, group, n=None):
    ids = np.sort(ml.movies["movie_id"].to_numpy())[movie_group == group]
    return [int(i) for i in ids[:n]]


def test_search_is_case_insensitive_and_puts_popular_titles_first(rec):
    hits = rec.search("MOVIE 1", limit=50)
    assert len(hits) > 0
    assert hits["title"].str.lower().str.contains("movie 1").all()
    counts = rec.counts_[rec.data_.item_index(hits["movie_id"])]
    assert (np.diff(counts) <= 0).all()
    assert rec.search("no such film").empty
    assert len(rec.search("movie", limit=3)) == 3


def test_recommendations_for_a_visitor_follow_their_taste(ml, rec, movie_group):
    liked = _ids(ml, movie_group, "scifi", 4)
    recs = rec.recommend_for_movies(liked, k=5)
    assert len(recs) == 5
    assert not set(recs["movie_id"]) & set(liked)
    group_of = dict(zip(np.sort(ml.movies["movie_id"]), movie_group, strict=True))
    assert np.mean([group_of[m] == "scifi" for m in recs["movie_id"]]) >= 0.8
    titles = {rec.title(m) for m in liked}
    assert set(recs["because_you_liked"]) <= titles  # every pick is explained by a liked movie
    assert recs["score"].is_monotonic_decreasing


def test_rarely_rated_movies_are_never_recommended(ml, rec, movie_group):
    rare = set(_ids(ml, movie_group, "rare")) | set(_ids(ml, movie_group, "unrated"))
    for group in ("scifi", "romance", "family", "classic"):
        recs = rec.recommend_for_movies(_ids(ml, movie_group, group, 3), k=20)
        assert not set(recs["movie_id"]) & rare
        similar = rec.similar_movies(_ids(ml, movie_group, group, 1)[0], k=20)
        assert not set(similar["movie_id"]) & rare


def test_a_visitor_with_no_known_movies_gets_the_most_popular(rec):
    np.testing.assert_array_equal(
        rec.recommend_for_movies([], k=5)["movie_id"], rec.popular(5)["movie_id"]
    )


def test_existing_users_never_get_movies_they_already_rated(ml, rec):
    for user_id in (1, 2, 3, 4):
        recs = rec.recommend_for_user(user_id, k=10)
        rated = set(ml.ratings.loc[ml.ratings["user_id"] == user_id, "movie_id"])
        assert not set(recs["movie_id"]) & rated
        history = rec.user_history(user_id, n=5)
        assert history["rating"].is_monotonic_decreasing
        assert set(history["movie_id"]) <= rated


def test_similar_movies_exclude_the_movie_itself(ml, rec, movie_group):
    movie = _ids(ml, movie_group, "family", 1)[0]
    similar = rec.similar_movies(movie, k=5)
    assert movie not in set(similar["movie_id"])
    group_of = dict(zip(np.sort(ml.movies["movie_id"]), movie_group, strict=True))
    assert np.mean([group_of[m] == "family" for m in similar["movie_id"]]) >= 0.8


def test_a_visitor_lands_in_the_persona_of_people_with_the_same_taste(ml, rec, movie_group):
    classic_user = 4  # users 4, 8, 12, ... are in the classic-film group
    persona = rec.persona_for_movies(_ids(ml, movie_group, "classic", 5))
    assert persona["persona"] == rec.persona_for_user(classic_user)["persona"]
    assert persona["persona"] == "Classic-film buffs"
    assert len(rec.persona_profile_) == 4
    assert rec.persona_profile_["users"].sum() == ml.users.shape[0]


def test_unknown_movies_are_reported(rec):
    with pytest.raises(KeyError):
        rec.similar_movies(999_999)

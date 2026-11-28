from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from movierec import data
from movierec.data import MovieLens, display_title, load_movies, load_ratings, load_users, validate


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Matrix, The", "The Matrix"),
        ("Graduate, The", "The Graduate"),
        ("Few Good Men, A", "A Few Good Men"),
        ("Toy Story", "Toy Story"),
        ("Homme, L'", "L'Homme"),
        (
            "City of Lost Children, The (Cité des enfants perdus, La)",
            "The City of Lost Children (Cité des enfants perdus, La)",
        ),
        ("Associate, The (L'Associe)", "The Associate (L'Associe)"),
        ("Them!", "Them!"),
    ],
)
def test_display_title_moves_only_the_main_titles_article(raw, expected):
    assert display_title(raw) == expected


def _write_dat(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


@pytest.fixture
def raw_dir(tmp_path):
    _write_dat(
        tmp_path / "movies.dat",
        [
            "1::Toy Story (1995)::Animation|Children's|Comedy",
            "2::Matrix, The (1999)::Action|Sci-Fi|Thriller",
            "3::Associate, The (L'Associe)(1982)::Comedy",
            "4::Cité des enfants perdus, La (1995)::Adventure|Sci-Fi",
        ],
    )
    _write_dat(
        tmp_path / "ratings.dat",
        ["1::1::5::978300760", "1::2::3::978302109", "2::4::4::978301968", "2::3::1::978300275"],
    )
    _write_dat(tmp_path / "users.dat", ["1::F::1::10::48067", "2::M::56::16::70072"])
    return tmp_path


def test_loaders_parse_titles_years_and_demographics(raw_dir):
    movies = load_movies(raw_dir)
    assert movies["title"].tolist() == [
        "Toy Story (1995)",
        "The Matrix (1999)",
        "The Associate (L'Associe) (1982)",
        "La Cité des enfants perdus (1995)",
    ]
    assert movies["year"].tolist() == [1995, 1999, 1982, 1995]
    assert movies["raw_title"].iloc[1] == "Matrix, The (1999)"

    ratings = load_ratings(raw_dir)
    assert ratings.shape == (4, 4)
    assert ratings["rating"].dtype == "int8"

    users = load_users(raw_dir)
    assert users["age_group"].tolist() == ["Under 18", "56+"]
    assert users["occupation"].tolist() == ["K-12 student", "self-employed"]
    assert users["zip_code"].tolist() == ["48067", "70072"]  # kept as text

    validate(MovieLens(ratings, movies, users))


def test_load_movies_rejects_titles_without_a_year(tmp_path):
    _write_dat(tmp_path / "movies.dat", ["1::Untitled::Drama"])
    with pytest.raises(ValueError, match="release year"):
        load_movies(tmp_path)


def test_validate_reports_every_broken_assumption(ml):
    bad = ml.ratings.copy()
    bad.loc[0, "rating"] = 6
    bad = pd.concat([bad, bad.iloc[[1]]])  # the same user rating the same movie twice
    movies = ml.movies.copy()
    movies.loc[0, "genres"] = "Action|Space Opera"
    with pytest.raises(ValueError) as error:
        validate(dataclasses.replace(ml, ratings=bad, movies=movies))
    message = str(error.value)
    assert "rated the same movie twice" in message
    assert "outside the 1-5 star scale" in message
    assert "Space Opera" in message


def test_download_refuses_a_payload_with_the_wrong_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "_fetch", lambda url, timeout=120.0: b"not the real archive")
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        data.download_movielens(tmp_path)
    assert not (tmp_path / "ml-1m").exists()


def test_load_movielens_without_download_explains_how_to_get_the_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="movierec download"):
        data.load_movielens(tmp_path / "ml-1m", download=False)

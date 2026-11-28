"""Streamlit front end for the movie recommender.

Run from the repository root:

    pip install -e ".[app]"
    streamlit run app/streamlit_app.py

The first start downloads MovieLens 1M (if needed) and trains the models on all one million
ratings, which takes about half a minute; after that every answer is instant.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from movierec.data import load_movielens
from movierec.service import MovieRecommender

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")

STARTERS = {  # one-click examples (MovieLens movie ids)
    "Sci-fi classics": [260, 541, 1214, 1240],
    "90s crime": [296, 608, 50, 1089],
    "Animated favourites": [1, 588, 364, 595],
    "Romantic comedies": [1307, 539, 597, 2671],
    "Golden-age classics": [912, 923, 904, 910],
    "Horror nights": [1258, 593, 1219, 1997],
}


@st.cache_resource(show_spinner="Training EASE, the similarity model and the taste personas…")
def load_recommender() -> MovieRecommender:
    return MovieRecommender.from_study(load_movielens()).fit()


def persona_card(persona: pd.Series) -> None:
    st.markdown(f"#### Your taste persona: {persona['persona']}")
    left, middle, right = st.columns(3)
    left.metric("Share of all viewers", f"{persona['share_of_users']:.0%}")
    middle.metric("Median ratings per viewer", f"{persona['median_ratings_per_user']:.0f}")
    right.metric("Women in this persona", f"{persona['share_female']:.0%}")
    lifts = ", ".join(
        f"{genre} ×{lift:.1f}"
        for genre, lift in zip(persona["top_genres"], persona["top_genre_lifts"], strict=True)
    )
    st.caption(f"Most over-represented genres compared with all viewers: {lifts}.")
    if persona["signature_movies"]:
        st.caption("Signature movies: " + "; ".join(persona["signature_movies"]) + ".")


def recommendation_table(frame: pd.DataFrame, explain: bool = True) -> None:
    shown = frame.rename(
        columns={"title": "Movie", "genres": "Genres", "because_you_liked": "Because you liked"}
    )
    columns = ["Movie", "Genres"] + (["Because you liked"] if explain else [])
    shown.index = range(1, len(shown) + 1)
    st.dataframe(shown[columns], width="stretch")


rec = load_recommender()
movies = rec.movies_.assign(ratings=rec.counts_)
movies = movies[movies["ratings"] > 0].sort_values("ratings", ascending=False)
label_of = dict(zip(movies["movie_id"], movies["title"], strict=True))

st.title("Movie Recommendation System")
st.write(
    "Trained on the 1,000,209 ratings of **MovieLens 1M**. Recommendations come from **EASE**, "
    "the model that ranked best in an offline test on each viewer's most recent ratings "
    "(NDCG@10 0.123, 35% better than recommending the most popular movies). "
    "Personas come from **K-Means** clustering of 6,040 viewers' taste profiles."
)

mode = st.sidebar.radio(
    "What would you like to do?",
    ["Pick movies I like", "Recommend for a MovieLens viewer", "Find similar movies"],
)
k = st.sidebar.slider("Number of recommendations", 5, 25, 10)
st.sidebar.divider()
st.sidebar.caption(
    "Data: MovieLens 1M, GroupLens Research (Harper and Konstan, 2015, ACM TiiS 5(4):19). "
    "GroupLens does not endorse this project."
)

if mode == "Pick movies I like":
    st.subheader("Tell us a few movies you like")
    starter = st.selectbox("Start from an example (optional)", ["None", *STARTERS])
    default = STARTERS.get(starter, [])
    liked = st.multiselect(
        "Search the catalogue (most-rated first)",
        options=list(movies["movie_id"]),
        default=[m for m in default if m in label_of],
        format_func=lambda m: label_of[m],
        placeholder="Type a title, for example Toy Story",
    )
    if not liked:
        st.info("Pick at least one movie. Until then, these are the most-rated movies:")
        recommendation_table(rec.popular(k), explain=False)
    else:
        recommendation_table(rec.recommend_for_movies(liked, k))
        persona_card(rec.persona_for_movies(liked))

elif mode == "Recommend for a MovieLens viewer":
    st.subheader("Recommendations for an existing viewer")
    user_id = st.number_input("Viewer id (1 to 6,040)", min_value=1, max_value=6040, value=1)
    history, recommendations = st.columns(2)
    with history:
        st.markdown("**Their highest-rated movies**")
        frame = rec.user_history(int(user_id), n=k)
        frame.index = range(1, len(frame) + 1)
        st.dataframe(
            frame[["title", "genres", "rating"]].rename(
                columns={"title": "Movie", "genres": "Genres", "rating": "Stars"}
            ),
            width="stretch",
        )
    with recommendations:
        st.markdown("**Recommended next**")
        recommendation_table(rec.recommend_for_user(int(user_id), k))
    persona_card(rec.persona_for_user(int(user_id)))

else:
    st.subheader("More like this")
    movie = st.selectbox(
        "Movie", options=list(movies["movie_id"]), format_func=lambda m: label_of[m], index=0
    )
    st.caption(
        "Similarity is the cosine between two movies' audiences, shrunk towards zero when few "
        "viewers rated both."
    )
    recommendation_table(rec.similar_movies(int(movie), k), explain=False)

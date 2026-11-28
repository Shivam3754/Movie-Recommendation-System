"""Charts for the notebooks and the README, in matching light and dark themes.

Design rules (kept deliberately strict so every chart reads as one system):

* one categorical palette in a fixed order, validated for colour-vision deficiency;
  scatter plots use at most three hues, otherwise small multiples with one highlighted group;
* single-hue bars, de-emphasised grey for context, no dual axes;
* thin marks, hairline solid grids, text in neutral inks (never in a series colour).

Every public ``fig_*`` function takes the data plus a :class:`Theme` and returns a Figure;
:func:`save` renders it once per theme (``name.png`` and ``name-dark.png``).
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from . import config  # noqa: E402


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink_secondary: str
    grid: str
    axis: str
    muted: str  # de-emphasised marks
    series: tuple[str, ...]
    blue_ramp: tuple[str, ...]  # light -> dark
    orange_ramp: tuple[str, ...]
    neutral: str  # diverging midpoint


LIGHT = Theme(
    name="light",
    surface="#ffffff",
    ink="#191919",
    ink_secondary="#666666",
    grid="#e7e7e7",
    axis="#c2c2c2",
    muted="#c9c9c9",
    series=("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"),
    blue_ramp=("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"),
    orange_ramp=("#fde0cf", "#f9b98f", "#f6925a", "#f47230", "#d95b1c", "#b04812", "#86370d"),
    neutral="#efefef",
)
DARK = Theme(
    name="dark",
    surface="#191919",
    ink="#efefef",
    ink_secondary="#9c9c9c",
    grid="#303030",
    axis="#474747",
    muted="#4a4a4a",
    series=("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"),
    blue_ramp=("#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#519ced", "#84b9f3", "#b6d5f8"),
    orange_ramp=("#5c2a0f", "#86370d", "#b04812", "#e76624", "#f08a54", "#f6ac84", "#fbd0b8"),
    neutral="#383838",
)
THEMES = {"light": LIGHT, "dark": DARK}

LINE = 1.5  # pt, ~2 px
HAIRLINE = 0.75  # pt, ~1 px
MARKER = 6.5  # pt diameter, ~9 px


def _rc(theme: Theme) -> dict:
    return {
        "figure.facecolor": theme.surface,
        "axes.facecolor": theme.surface,
        "savefig.facecolor": theme.surface,
        "axes.edgecolor": theme.axis,
        "axes.linewidth": HAIRLINE,
        "axes.labelcolor": theme.ink_secondary,
        "axes.titlecolor": theme.ink,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": theme.grid,
        "grid.linewidth": HAIRLINE,
        "grid.linestyle": "-",
        "xtick.color": theme.ink_secondary,
        "ytick.color": theme.ink_secondary,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "text.color": theme.ink,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": theme.ink_secondary,
        "lines.linewidth": LINE,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }


def figure(theme: Theme, *args, **kwargs):
    with plt.rc_context(_rc(theme)):
        return plt.subplots(*args, **kwargs)


def headline(fig: Figure, title: str, subtitle: str | None, theme: Theme) -> None:
    """Chart title (the takeaway) and a quieter subtitle, left aligned above the plot."""
    fig.suptitle(
        title,
        x=0.01,
        y=1.0,
        ha="left",
        va="bottom",
        fontsize=13,
        fontweight="bold",
        color=theme.ink,
    )
    if subtitle:
        fig.text(
            0.01, 0.995, subtitle, ha="left", va="top", fontsize=9.5, color=theme.ink_secondary
        )


def _only_axis(ax, axis: str) -> None:
    """Keep the grid on one axis only (value axis), the other axis clean."""
    ax.grid(axis="x" if axis == "y" else "y", visible=False)


def percent(ax, axis: str = "y", decimals: int = 0) -> None:
    fmt = PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def thousands(ax, axis: str = "y") -> None:
    def fmt(x, _):
        return f"{x / 1000:,.0f}K" if abs(x) >= 10_000 else f"{x:,.0f}"

    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(fmt))


def save(
    builder: Callable[[Theme], Figure], name: str, out_dir: Path | None = None, dark: bool = True
) -> list[Path]:
    """Render ``builder`` in the light theme (and the dark theme) and write PNGs."""
    out_dir = Path(out_dir) if out_dir is not None else config.FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for theme in [LIGHT, DARK] if dark else [LIGHT]:
        with plt.rc_context(_rc(theme)):
            fig = builder(theme)
            path = out_dir / (f"{name}.png" if theme is LIGHT else f"{name}-dark.png")
            fig.savefig(
                path, dpi=200, bbox_inches="tight", pad_inches=0.25, facecolor=theme.surface
            )
            plt.close(fig)
        paths.append(path)
    return paths


def show(builder: Callable[[Theme], Figure], theme: Theme = LIGHT, dpi: int = 100):
    """Render ``builder`` for a notebook, styled exactly like :func:`save` (returns a PNG image)."""
    from IPython.display import Image

    buffer = io.BytesIO()
    with plt.rc_context(_rc(theme)):
        fig = builder(theme)
        fig.savefig(
            buffer,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.25,
            facecolor=theme.surface,
        )
        plt.close(fig)
    return Image(buffer.getvalue())


def diverging_cmap(theme: Theme) -> LinearSegmentedColormap:
    """Orange (below average) <- neutral grey -> blue (above average)."""
    if theme is LIGHT:
        colors = [
            theme.orange_ramp[5],
            theme.orange_ramp[2],
            theme.neutral,
            theme.blue_ramp[2],
            theme.blue_ramp[5],
        ]
    else:
        colors = [
            theme.orange_ramp[5],
            theme.orange_ramp[3],
            theme.neutral,
            theme.blue_ramp[3],
            theme.blue_ramp[6],
        ]
    return LinearSegmentedColormap.from_list(f"div-{theme.name}", colors)


# =========================================================================== EDA


def fig_rating_distribution(dist: pd.DataFrame, mean_rating: float, theme: Theme) -> Figure:
    fig, ax = figure(theme, figsize=(6.4, 3.4))
    ax.bar(dist["rating"], dist["share"], width=0.55, color=theme.series[0])
    for x, y in zip(dist["rating"], dist["share"], strict=True):
        ax.text(x, y + 0.008, f"{y:.0%}", ha="center", va="bottom", fontsize=9, color=theme.ink)
    ax.set_xticks(dist["rating"], [f"{int(r)} ★" for r in dist["rating"]])
    percent(ax)
    ax.set_ylabel("Share of all ratings")
    ax.set_ylim(0, dist["share"].max() * 1.18)
    _only_axis(ax, "y")
    headline(fig, "Most ratings are positive: 4 stars is the most common score",
             f"1,000,209 ratings, mean {mean_rating:.2f} stars", theme)  # fmt: skip
    return fig


def fig_long_tail(curve: pd.DataFrame, stats: dict, theme: Theme) -> Figure:
    fig, ax = figure(theme, figsize=(6.4, 3.8))
    x, y = curve["share_of_movies"], curve["share_of_ratings"]
    ax.plot([0, 1], [0, 1], color=theme.axis, linewidth=HAIRLINE)
    ax.fill_between(x, y, x, color=theme.series[0], alpha=0.10, linewidth=0)
    ax.plot(x, y, color=theme.series[0])
    for frac, key in [(0.10, "top_10pct_share"), (0.20, "top_20pct_share")]:
        share = stats[key]
        ax.plot([frac], [share], "o", color=theme.series[0], markersize=MARKER,
                markeredgecolor=theme.surface, markeredgewidth=1.5)  # fmt: skip
        ax.annotate(f"Top {frac:.0%} of movies\n→ {share:.0%} of ratings", (frac, share),
                    xytext=(14, -6), textcoords="offset points", va="top", fontsize=9, color=theme.ink)  # fmt: skip
    ax.text(0.62, 0.5, "equal attention", rotation=35, color=theme.ink_secondary, fontsize=8.5)
    percent(ax, "x")
    percent(ax)
    ax.set_xlabel("Movies, most-rated first")
    ax.set_ylabel("Cumulative share of ratings")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    headline(fig, "A popularity long tail: a few movies collect most of the attention",
             f"Gini coefficient of ratings per movie = {stats['gini']:.2f}; "
             f"median movie has {stats['median_ratings_per_movie']:.0f} ratings", theme)  # fmt: skip
    return fig


def fig_user_activity(
    per_user: pd.Series, stats: dict, monthly: pd.DataFrame, theme: Theme
) -> Figure:
    fig, (left, right) = figure(theme, 1, 2, figsize=(10.5, 3.6), gridspec_kw={"wspace": 0.28})
    bins = np.logspace(np.log10(20), np.log10(per_user.max() + 1), 30)
    left.hist(per_user, bins=bins, color=theme.series[0], edgecolor=theme.surface, linewidth=1.0)
    left.set_xscale("log")
    left.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    median = stats["median_ratings_per_user"]
    left.axvline(median, color=theme.ink_secondary, linewidth=HAIRLINE)
    left.text(
        median * 1.08,
        left.get_ylim()[1] * 0.92,
        f"median {median:.0f}",
        fontsize=9,
        color=theme.ink,
    )
    left.set_xlabel("Ratings per user (log scale)")
    left.set_ylabel("Users")
    left.set_title("Every user rated at least 20 movies")
    _only_axis(left, "y")

    right.fill_between(
        monthly["month"], monthly["ratings"], color=theme.series[0], alpha=0.10, linewidth=0
    )
    right.plot(monthly["month"], monthly["ratings"], color=theme.series[0])
    peak = monthly.loc[monthly["ratings"].idxmax()]
    right.plot([peak["month"]], [peak["ratings"]], "o", color=theme.series[0], markersize=MARKER,
               markeredgecolor=theme.surface, markeredgewidth=1.5)  # fmt: skip
    right.annotate(f"{peak['month']:%b %Y}: {peak['ratings']:,.0f}", (peak["month"], peak["ratings"]),
                   xytext=(10, -2), textcoords="offset points", fontsize=9, color=theme.ink, va="top")  # fmt: skip
    thousands(right)
    right.set_ylabel("Ratings per month")
    right.set_title("Activity is concentrated in 2000, when these users joined")
    _only_axis(right, "y")
    headline(fig, "Users rate in bursts: most rated everything in a single sitting",
             f"{stats['share_users_all_ratings_within_24h']:.0%} of users gave all their ratings within 24 hours", theme)  # fmt: skip
    return fig


def fig_genres(genres: pd.DataFrame, overall_mean: float, theme: Theme) -> Figure:
    data = genres.sort_values("share_of_ratings")
    fig, (left, right) = figure(
        theme, 1, 2, figsize=(10.5, 5.4), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    y = np.arange(len(data))
    left.barh(y, data["share_of_ratings"], height=0.62, color=theme.series[0])
    for yi, v in zip(y, data["share_of_ratings"], strict=True):
        left.text(v + 0.006, yi, f"{v:.0%}", va="center", fontsize=8.5, color=theme.ink)
    left.set_yticks(y, data["genre"])
    percent(left, "x")
    left.set_xlim(0, data["share_of_ratings"].max() * 1.15)
    left.set_title("Share of all ratings")
    _only_axis(left, "x")

    right.axvline(overall_mean, color=theme.axis, linewidth=HAIRLINE)
    right.hlines(y, overall_mean, data["mean_rating"], color=theme.muted, linewidth=LINE)
    right.plot(data["mean_rating"], y, "o", color=theme.series[0], markersize=MARKER,
               markeredgecolor=theme.surface, markeredgewidth=1.5)  # fmt: skip
    right.text(overall_mean, len(data) - 0.3, f"all movies {overall_mean:.2f}", ha="center", fontsize=8.5,
               color=theme.ink_secondary)  # fmt: skip
    right.set_xlim(data["mean_rating"].min() - 0.15, data["mean_rating"].max() + 0.15)
    right.set_title("Mean rating (stars)")
    _only_axis(right, "x")
    best, worst = data.loc[data["mean_rating"].idxmax()], data.loc[data["mean_rating"].idxmin()]
    headline(fig, "Comedy and Drama get the most ratings; niche genres get the best ones",
             f"Highest mean: {best['genre']} ({best['mean_rating']:.2f}); lowest: {worst['genre']} "
             f"({worst['mean_rating']:.2f}). Multi-genre movies count in each genre.", theme)  # fmt: skip
    return fig


def fig_decades(decades: pd.DataFrame, theme: Theme) -> Figure:
    fig, (left, right) = figure(theme, 1, 2, figsize=(10.5, 3.6), gridspec_kw={"wspace": 0.25})
    labels = [("pre-1940" if d == 1930 else f"{d}s") for d in decades["decade"]]
    x = np.arange(len(decades))
    left.bar(x, decades["ratings"], width=0.6, color=theme.series[0])
    left.set_xticks(x, labels)
    thousands(left)
    left.set_title("Ratings by release decade")
    _only_axis(left, "y")
    right.plot(x, decades["mean_rating"], color=theme.series[0], marker="o", markersize=MARKER,
               markeredgecolor=theme.surface, markeredgewidth=1.5)  # fmt: skip
    right.set_xticks(x, labels)
    right.set_title("Mean rating by release decade (stars)")
    _only_axis(right, "y")
    headline(fig, "Old films are rated higher, but recent films get far more ratings",
             "Survivorship bias: only well-regarded old movies are still in the catalogue", theme)  # fmt: skip
    return fig


def fig_gender_gap(gap: pd.DataFrame, theme: Theme) -> Figure:
    data = gap.sort_values("gap_women_minus_men")
    fig, ax = figure(theme, figsize=(6.6, 5.0))
    y = np.arange(len(data))
    colors = [theme.series[0] if v > 0 else theme.series[1] for v in data["gap_women_minus_men"]]
    ax.barh(y, data["gap_women_minus_men"], height=0.62, color=colors)
    ax.axvline(0, color=theme.axis, linewidth=HAIRLINE)
    for yi, v in zip(y, data["gap_women_minus_men"], strict=True):
        ax.text(v + (0.006 if v >= 0 else -0.006), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=theme.ink)  # fmt: skip
    ax.set_yticks(y, data["genre"])
    lim = np.abs(data["gap_women_minus_men"]).max() * 1.35
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Mean rating by women minus mean rating by men (stars)")
    _only_axis(ax, "x")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=theme.series[0]),
        plt.Rectangle((0, 0), 1, 1, color=theme.series[1]),
    ]
    ax.legend(handles, ["Women rate higher", "Men rate higher"], loc="lower right")
    headline(fig, "Women and men agree on most genres, with small, consistent gaps",
             "Gaps are a few tenths of a star at most", theme)  # fmt: skip
    return fig


# =========================================================================== clustering


def fig_k_selection(
    selection: pd.DataFrame, gmm: pd.DataFrame, chosen_k: int, theme: Theme
) -> Figure:
    panels = [
        ("inertia", selection, "Inertia (elbow)", "lower = tighter clusters"),
        ("silhouette", selection, "Silhouette", "higher is better"),
        ("calinski_harabasz", selection, "Calinski-Harabasz", "higher is better"),
        ("davies_bouldin", selection, "Davies-Bouldin", "lower is better"),
        ("ari_mean", selection, "Bootstrap stability (ARI)", "higher = more reproducible"),
        ("bic", gmm, "Gaussian-mixture BIC", "lower is better"),
    ]
    fig, axes = figure(theme, 2, 3, figsize=(11, 6.0), gridspec_kw={"hspace": 0.55, "wspace": 0.3})
    for ax, (column, frame, title, hint) in zip(axes.ravel(), panels, strict=True):
        ax.axvline(chosen_k, color=theme.axis, linewidth=HAIRLINE)
        ax.plot(frame["k"], frame[column], color=theme.series[0], marker="o", markersize=4.5,
                markeredgecolor=theme.surface, markeredgewidth=1.0)  # fmt: skip
        chosen = frame.loc[frame["k"] == chosen_k, column]
        if len(chosen):
            ax.plot([chosen_k], chosen, "o", color=theme.series[0], markersize=MARKER + 1.5,
                    markeredgecolor=theme.surface, markeredgewidth=1.5)  # fmt: skip
        ax.set_title(title)
        ax.text(
            0, 1.0, hint, transform=ax.transAxes, fontsize=8, color=theme.ink_secondary, va="bottom"
        )
        ax.set_xticks(frame["k"])
        ax.set_xlabel("k (number of clusters)")
        if column in {"inertia", "calinski_harabasz", "bic"}:
            thousands(ax)
        _only_axis(ax, "y")
    headline(fig, f"Choosing the number of taste personas: k = {chosen_k}",
             f"k = {chosen_k} has the best average rank across silhouette, Calinski-Harabasz, "
             "Davies-Bouldin and stability. No criterion shows a sharp optimum: taste is a continuum.",
             theme)  # fmt: skip
    return fig


def fig_persona_heatmap(genre_lift: pd.DataFrame, theme: Theme) -> Figure:
    data = np.log2(genre_lift.clip(lower=1 / 8))
    fig, ax = figure(theme, figsize=(11, 0.55 * len(data) + 2.2))
    cmap = diverging_cmap(theme)
    image = ax.imshow(data.to_numpy(), cmap=cmap, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(np.arange(data.shape[1]), data.columns, rotation=40, ha="right")
    ax.set_yticks(np.arange(data.shape[0]), data.index)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, data.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, data.shape[0]), minor=True)
    ax.grid(which="minor", color=theme.surface, linewidth=2)
    ax.tick_params(which="minor", length=0)
    # label only the strongest over-representation per persona (selective labels)
    for row in range(data.shape[0]):
        col = int(np.argmax(data.to_numpy()[row]))
        value = genre_lift.to_numpy()[row, col]
        ax.text(col, row, f"×{value:.1f}", ha="center", va="center", fontsize=8.5, color="#ffffff")
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.015, ticks=[-2, -1, 0, 1, 2])
    bar.ax.set_yticklabels(["×¼", "×½", "×1", "×2", "×4"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=theme.ink_secondary)
    headline(fig, "What each persona watches more (blue) or less (orange) than the average user",
             "Share of a persona's ratings in each genre ÷ share across all users", theme)  # fmt: skip
    return fig


def fig_persona_map(
    embedding: np.ndarray, labels: np.ndarray, names: Sequence[str], theme: Theme
) -> Figure:
    k = len(names)
    cols = 3 if k > 4 else k
    rows = int(np.ceil(k / cols))
    fig, axes = figure(theme, rows, cols, figsize=(3.6 * cols, 3.2 * rows), sharex=True, sharey=True,
                       gridspec_kw={"hspace": 0.35, "wspace": 0.08})  # fmt: skip
    axes = np.atleast_1d(axes).ravel()
    rng = np.random.default_rng(0)
    order = rng.permutation(len(embedding))
    for c, ax in enumerate(axes):
        if c >= k:
            ax.set_visible(False)
            continue
        ax.scatter(
            embedding[order, 0],
            embedding[order, 1],
            s=3,
            color=theme.muted,
            linewidths=0,
            alpha=0.6,
        )
        mine = labels == c
        ax.scatter(
            embedding[mine, 0],
            embedding[mine, 1],
            s=4,
            color=theme.series[0],
            linewidths=0,
            alpha=0.85,
        )
        ax.set_title(f"{names[c]}  ·  {mine.mean():.0%}", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    headline(fig, "The personas are regions of one continuous taste space",
             "Each user plotted on the first two principal components of their taste features; "
             "one persona highlighted per panel", theme)  # fmt: skip
    return fig


def fig_persona_scorecard(profile: pd.DataFrame, overall_female: float, theme: Theme) -> Figure:
    data = profile.iloc[::-1]
    y = np.arange(len(data))
    fig, axes = figure(theme, 1, 3, figsize=(11.5, 0.45 * len(data) + 1.9), sharey=True,
                       gridspec_kw={"wspace": 0.1})  # fmt: skip
    specs = [
        ("share_of_users", "Share of users", True, None),
        ("share_female", "Share of women", True, overall_female),
        ("median_ratings_per_user", "Median ratings per user", False, None),
    ]
    for ax, (column, title, is_share, reference) in zip(axes, specs, strict=True):
        ax.barh(y, data[column], height=0.6, color=theme.series[0])
        for yi, v in zip(y, data[column], strict=True):
            ax.text(v * 1.02 + (0.004 if is_share else 1.0), yi, f"{v:.0%}" if is_share else f"{v:.0f}",
                    va="center", fontsize=8.5, color=theme.ink)  # fmt: skip
        if reference is not None:
            ax.axvline(reference, color=theme.ink_secondary, linewidth=HAIRLINE)
            ax.text(reference, len(data) - 0.35, f"all users {reference:.0%}", fontsize=8, ha="center",
                    color=theme.ink_secondary)  # fmt: skip
        ax.set_xlim(0, data[column].max() * 1.25)
        if is_share:
            percent(ax, "x")
        ax.set_title(title)
        _only_axis(ax, "x")
    axes[0].set_yticks(y, data["persona"])
    headline(fig, "Personas differ in size, audience and appetite",
             "Demographics are associated with taste but do not determine it (see Cramér's V)", theme)  # fmt: skip
    return fig


def fig_movie_clusters(
    coords: np.ndarray, labels: np.ndarray, profile: pd.DataFrame, theme: Theme
) -> Figure:
    k = len(profile)
    cols = 4
    rows = int(np.ceil(k / cols))
    fig, axes = figure(theme, rows, cols, figsize=(12, 3.0 * rows), sharex=True, sharey=True,
                       gridspec_kw={"hspace": 0.55, "wspace": 0.06})  # fmt: skip
    axes = axes.ravel()
    for c, ax in enumerate(axes):
        if c >= k:
            ax.set_visible(False)
            continue
        row = profile.iloc[c]
        ax.scatter(coords[:, 0], coords[:, 1], s=2.5, color=theme.muted, linewidths=0, alpha=0.6)
        mine = labels == c
        ax.scatter(coords[mine, 0], coords[mine, 1], s=4, color=theme.series[0], linewidths=0)
        title = f"{row['name']}" if "name" in profile else " · ".join(row["top_genres"][:2])
        ax.set_title(title, fontsize=9.5)
        examples = "\n".join(_short(t) for t in row["examples"][:2])
        ax.text(0.02, 0.02, f"{examples}\n{row['movies']} movies · ★{row['mean_rating']:.2f}",
                transform=ax.transAxes, fontsize=7.5, color=theme.ink_secondary, va="bottom")  # fmt: skip
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    headline(fig, "Movie clusters: films loved by the same people end up together",
             "t-SNE map of movie embeddings learned from ratings (movies with 50+ ratings); "
             "one cluster highlighted per panel", theme)  # fmt: skip
    return fig


def _short(title: str, width: int = 34) -> str:
    return title if len(title) <= width else title[: width - 1] + "…"


# =========================================================================== models


def fig_ranking(summary: pd.DataFrame, k: int, theme: Theme) -> Figure:
    data = summary.sort_values("ndcg")
    fig, ax = figure(theme, figsize=(8.8, 0.48 * len(data) + 1.8))
    y = np.arange(len(data))
    is_baseline = data["family"].eq("Baseline").to_numpy()
    colors = [theme.muted if b else theme.series[0] for b in is_baseline]
    ax.barh(y, data["ndcg"], height=0.6, color=colors)
    ax.errorbar(data["ndcg"], y, xerr=[data["ndcg"] - data["ndcg_ci_low"], data["ndcg_ci_high"] - data["ndcg"]],
                fmt="none", ecolor=theme.ink_secondary, elinewidth=HAIRLINE, capsize=2.5)  # fmt: skip
    for yi, v, hi in zip(y, data["ndcg"], data["ndcg_ci_high"], strict=True):
        ax.text(hi + 0.002, yi, f"{v:.3f}", va="center", fontsize=8.5, color=theme.ink)
    ax.set_yticks(y, data["model"])
    ax.set_xlim(0, data["ndcg_ci_high"].max() * 1.15)
    ax.set_xlabel(f"NDCG@{k} on held-out ratings (95% bootstrap CI)")
    _only_axis(ax, "x")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=theme.series[0]),
        plt.Rectangle((0, 0), 1, 1, color=theme.muted),
    ]
    ax.legend(handles, ["Personalised", "Same list for everyone"], loc="lower right")
    best = data.iloc[-1]
    pop = summary.loc[summary["model"] == "Most popular", "ndcg"].iloc[0]
    headline(fig, f"{best['model'].split(' (')[0]} gives the best top-{k} recommendations",
             f"NDCG@{k} {best['ndcg']:.3f} vs {pop:.3f} for the most-popular list "
             f"(+{best['ndcg'] / pop - 1:.0%}); every user ranks the full catalogue", theme)  # fmt: skip
    return fig


def fig_tradeoff(summary: pd.DataFrame, k: int, theme: Theme) -> Figure:
    fig, ax = figure(theme, figsize=(7.6, 4.6))
    is_baseline = summary["family"].eq("Baseline").to_numpy()
    ax.scatter(summary["coverage"], summary["ndcg"], s=60,
               color=[theme.muted if b else theme.series[0] for b in is_baseline],
               edgecolors=theme.surface, linewidths=1.5, zorder=3)  # fmt: skip
    for _, row in summary.iterrows():
        ax.annotate(row["model"].split(" (")[0], (row["coverage"], row["ndcg"]), xytext=(7, 3),
                    textcoords="offset points", fontsize=8.5, color=theme.ink)  # fmt: skip
    percent(ax, "x")
    ax.set_xlabel("Catalogue coverage (share of movies recommended to at least one user)")
    ax.set_ylabel(f"NDCG@{k}")
    ax.set_xlim(-0.02, min(1.0, summary["coverage"].max() * 1.25))
    headline(fig, "Accuracy vs. variety: popular lists are accurate but repetitive",
             "Collaborative models reach more of the catalogue and stay accurate", theme)  # fmt: skip
    return fig


def fig_rating(summary: pd.DataFrame, theme: Theme) -> Figure:
    data = summary.sort_values("rmse", ascending=False)
    fig, ax = figure(theme, figsize=(8.0, 0.5 * len(data) + 1.7))
    y = np.arange(len(data))
    colors = [theme.muted if f == "Baseline" else theme.series[0] for f in data["family"]]
    ax.barh(y, data["rmse"], height=0.6, color=colors)
    for yi, v in zip(y, data["rmse"], strict=True):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=8.5, color=theme.ink)
    ax.set_yticks(y, data["model"])
    ax.set_xlim(0, data["rmse"].max() * 1.12)
    ax.set_xlabel("RMSE on held-out ratings (stars, lower is better)")
    _only_axis(ax, "x")
    best = data.iloc[-1]
    headline(fig, f"Rating prediction: {best['model']} is most accurate",
             f"RMSE {best['rmse']:.3f} stars vs {data.iloc[0]['rmse']:.3f} for always predicting the mean",
             theme)  # fmt: skip
    return fig


def fig_tuning(tuning: pd.DataFrame, param_of: dict[str, str], theme: Theme) -> Figure:
    models = [m for m in param_of if m in set(tuning["model"])]
    cols = 3
    rows = int(np.ceil(len(models) / cols))
    fig, axes = figure(
        theme, rows, cols, figsize=(11, 3.1 * rows), gridspec_kw={"hspace": 0.6, "wspace": 0.3}
    )
    axes = np.atleast_1d(axes).ravel()
    for ax, model in zip(axes, models, strict=False):
        part = tuning[tuning["model"] == model]
        param = param_of[model]
        x = part["params"].map(lambda p, param=param: p[param]).to_numpy(dtype=float)
        order = np.argsort(x)
        x, yv = x[order], part["val_ndcg"].to_numpy()[order]
        ax.plot(x, yv, color=theme.series[0], marker="o", markersize=4.5, markeredgecolor=theme.surface,
                markeredgewidth=1.0)  # fmt: skip
        best = int(np.argmax(yv))
        ax.plot([x[best]], [yv[best]], "o", color=theme.series[0], markersize=MARKER + 1.5,
                markeredgecolor=theme.surface, markeredgewidth=1.5)  # fmt: skip
        ax.annotate(f"best {param} = {x[best]:g}", (x[best], yv[best]), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8.5, color=theme.ink)  # fmt: skip
        if x.max() / max(x.min(), 1e-9) > 20:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(model.split(" (")[0])
        ax.set_xlabel(param)
        ax.set_ylim(
            yv.min() - (yv.max() - yv.min()) * 0.2, yv.max() + (yv.max() - yv.min()) * 0.35 + 1e-4
        )
        _only_axis(ax, "y")
    for ax in axes[len(models) :]:
        ax.set_visible(False)
    headline(fig, "Hyperparameters were tuned on a validation split, never on the test set",
             "Validation NDCG@10 for each setting; the highlighted point was used for the final test run", theme)  # fmt: skip
    return fig


def fig_cold_start(cold: pd.DataFrame, theme: Theme) -> Figure:
    fig, ax = figure(theme, figsize=(8.6, 4.6))
    models = list(dict.fromkeys(cold["model"]))
    palette = {m: theme.series[i] for i, m in enumerate(models) if m != "Most popular"}
    palette["Most popular"] = theme.ink_secondary
    for model in models:
        part = cold[cold["model"] == model].sort_values("onboarding_ratings")
        x, y = part["onboarding_ratings"], part["ndcg"]
        color = palette[model]
        ax.fill_between(
            x, part["ndcg_ci_low"], part["ndcg_ci_high"], color=color, alpha=0.10, linewidth=0
        )
        ax.plot(x, y, color=color, marker="o", markersize=5, markeredgecolor=theme.surface, markeredgewidth=1.2,
                label=model.split(" (")[0])  # fmt: skip
    ax.set_xscale("log")
    ticks = sorted(cold["onboarding_ratings"].unique())
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Ratings the new user has given so far (log scale)")
    ax.set_ylabel("NDCG@10 on their later ratings")
    _only_axis(ax, "y")
    ax.legend(loc="upper left", ncol=1)
    headline(fig, "Cold start: how fast do recommendations improve for a new user?",
             "Users unseen during training reveal their first n ratings; shaded bands are 95% bootstrap CIs",
             theme)  # fmt: skip
    return fig

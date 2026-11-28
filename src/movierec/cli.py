"""Command line entry point: ``python -m movierec <command>``."""

from __future__ import annotations

import argparse
import sys

import pandas as pd


def _download(args: argparse.Namespace) -> None:
    from .data import download_movielens

    path = download_movielens(force=args.force)
    print(f"MovieLens 1M is ready in {path}")


def _report(args: argparse.Namespace) -> None:
    from .report import build_report

    build_report()


def _export_web(args: argparse.Namespace) -> None:
    from .webexport import export_web_data

    export_web_data(out_dir=args.out)


def _serve_web(args: argparse.Namespace) -> None:
    from .webexport import serve_web

    serve_web(port=args.port)


def _build_site(args: argparse.Namespace) -> None:
    from .webexport import build_site

    out = build_site(out_dir=args.out, site_url=args.url)
    print(f"Static site written to {out}. Publish it with: npx vercel deploy {out} --prod")


def _service():
    from .data import load_movielens
    from .service import MovieRecommender

    return MovieRecommender.from_study(load_movielens()).fit()


def _print(frame: pd.DataFrame) -> None:
    with pd.option_context("display.max_colwidth", 60, "display.width", 160):
        print(frame.to_string(index=False))


def _recommend(args: argparse.Namespace) -> None:
    service = _service()
    if args.user is not None:
        persona = service.persona_for_user(args.user)
        print(f"User {args.user} - persona: {persona['persona']}\n\nTop-rated history:")
        _print(service.user_history(args.user, 5))
        print("\nRecommendations:")
        _print(service.recommend_for_user(args.user, args.k).drop(columns="score"))
        return
    liked = []
    for query in args.likes:
        hits = service.search(query, 1)
        if hits.empty:
            sys.exit(f"No movie title contains {query!r}")
        liked.append(int(hits["movie_id"].iloc[0]))
    print("You like: " + "; ".join(service.title(m) for m in liked))
    print(f"Closest persona: {service.persona_for_movies(liked)['persona']}\n")
    _print(service.recommend_for_movies(liked, args.k).drop(columns="score"))


def _similar(args: argparse.Namespace) -> None:
    service = _service()
    hits = service.search(args.title, 1)
    if hits.empty:
        sys.exit(f"No movie title contains {args.title!r}")
    movie_id = int(hits["movie_id"].iloc[0])
    print(f"Movies similar to {service.title(movie_id)}:\n")
    _print(service.similar_movies(movie_id, args.k).drop(columns=["score", "because_you_liked"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="movierec", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download and verify MovieLens 1M")
    download.add_argument("--force", action="store_true", help="download again even if present")
    download.set_defaults(func=_download)

    report = commands.add_parser("report", help="run the full study and write reports/")
    report.set_defaults(func=_report)

    export = commands.add_parser("export-web", help="export the trained models for the web demo")
    export.add_argument("--out", default=None, help="output folder (default: web/data)")
    export.set_defaults(func=_export_web)

    serve = commands.add_parser("serve-web", help="open the web demo locally (after export-web)")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_serve_web)

    site = commands.add_parser(
        "build-site", help="write the web demo as a static site for any host (after export-web)"
    )
    site.add_argument("--out", default=None, help="output folder (default: site/)")
    site.add_argument(
        "--url", default=None, help="the site's public URL, for link previews and canonical tags"
    )
    site.set_defaults(func=_build_site)

    recommend = commands.add_parser(
        "recommend", help="recommend movies for a user or a few liked titles"
    )
    group = recommend.add_mutually_exclusive_group(required=True)
    group.add_argument("--user", type=int, help="an existing MovieLens user id (1-6040)")
    group.add_argument(
        "--likes", nargs="+", metavar="TITLE", help="titles (or parts of titles) you like"
    )
    recommend.add_argument("-k", type=int, default=10, help="number of recommendations")
    recommend.set_defaults(func=_recommend)

    similar = commands.add_parser("similar", help="movies similar to a title")
    similar.add_argument("title", help="a title or part of one, e.g. 'Toy Story'")
    similar.add_argument("-k", type=int, default=10)
    similar.set_defaults(func=_similar)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

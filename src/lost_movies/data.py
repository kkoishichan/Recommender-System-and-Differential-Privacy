"""Load a fixed film catalog and split MovieLens events in time."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
import re
import shutil
from tarfile import open as open_tar
from tempfile import NamedTemporaryFile
import unicodedata
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


MOVIELENS = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
CMU_SUMMARIES = "https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz"
PLOT_WORDS = 180
USER_SPLITS = {
    "legacy": {"calibration": 0, "test": 5},
    "revised": {"calibration": 0, "confirmation": 1},
}


@dataclass(frozen=True)
class Film:
    movie_id: int
    title: str
    year: int
    genres: tuple[str, ...]


@dataclass(frozen=True)
class Rating:
    item: int
    stars: int
    timestamp: int


@dataclass(frozen=True)
class Profile:
    user_id: int
    anchor: int
    history: tuple[Rating, ...]
    seen: frozenset[int]
    future: dict[int, Rating]


@dataclass(frozen=True)
class Dataset:
    films: tuple[Film, ...]
    profiles: tuple[Profile, ...]
    heat: np.ndarray
    training_users: int


def download(url: str, destination: Path) -> None:
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        with urlopen(url, timeout=60) as response:
            with partial.open("wb") as output:
                shutil.copyfileobj(response, output)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def prepare(data_dir: Path) -> None:
    download(MOVIELENS, data_dir / "ml-1m.zip")
    download(CMU_SUMMARIES, data_dir / "MovieSummaries.tar.gz")


def format_date(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()


def bounded_histogram(ratings_by_user: dict[int, set[int]], size: int) -> np.ndarray:
    heat = np.zeros(size, dtype=np.float64)
    for movies in ratings_by_user.values():
        if movies:
            heat[list(movies)] += 1 / len(movies)
    return heat


def profile_from_ratings(user_id: int, ratings: list[Rating], cutoff: int) -> Profile | None:
    ordered = sorted(ratings, key=lambda rating: (rating.timestamp, rating.item))
    likes = [rating for rating in ordered if rating.stars >= 4]
    if len(likes) < 11:
        return None
    anchor = max(cutoff - 1, likes[9].timestamp)
    seen = frozenset(rating.item for rating in ordered if rating.timestamp <= anchor)
    history = tuple(rating for rating in likes if rating.timestamp <= anchor)[-5:]
    future = {rating.item: rating for rating in likes if rating.timestamp > anchor and rating.item not in seen}
    if not future:
        return None
    return Profile(user_id, anchor, history, seen, future)


def _load_films(archive: ZipFile, before_year: int) -> tuple[Film, ...]:
    films = []
    for raw in archive.read("ml-1m/movies.dat").decode("latin-1").splitlines():
        movie_id, full_title, genres = raw.split("::")
        match = re.fullmatch(r"(.+?)\s*\((\d{4})\)\s*", full_title)
        if match and int(match[2]) < before_year:
            films.append(Film(int(movie_id), match[1], int(match[2]), tuple(genres.split("|"))))
    return tuple(sorted(films, key=lambda film: film.movie_id))


def load_dataset(
    archive_path: Path, cutoff_date: date, split: str, *, protocol: str = "legacy"
) -> Dataset:
    evaluation_tails = USER_SPLITS.get(protocol)
    if evaluation_tails is None or split not in evaluation_tails:
        raise ValueError(f"Unknown split {split} for protocol {protocol}")
    cutoff = int(datetime.combine(cutoff_date, time.min, tzinfo=timezone.utc).timestamp())
    evaluation_tail = evaluation_tails[split]
    reserved_tails = set(evaluation_tails.values())
    training = defaultdict(set)
    evaluation = defaultdict(list)
    with ZipFile(archive_path) as archive:
        films = _load_films(archive, min(cutoff_date.year, 2000))
        positions = {film.movie_id: index for index, film in enumerate(films)}
        with archive.open("ml-1m/ratings.dat") as ratings:
            for row in ratings:
                user_id, movie_id, stars, timestamp = map(int, row.split(b"::"))
                item = positions.get(movie_id)
                if item is None:
                    continue
                tail = user_id % 10
                if tail not in reserved_tails:
                    if stars >= 4 and timestamp < cutoff:
                        training[user_id].add(item)
                elif tail == evaluation_tail:
                    evaluation[user_id].append(Rating(item, stars, timestamp))
    profiles = []
    for user_id, ratings in sorted(evaluation.items()):
        profile = profile_from_ratings(user_id, ratings, cutoff)
        if profile is not None:
            profiles.append(profile)
    if not training or not profiles:
        raise ValueError("No eligible training or evaluation users. Check the cutoff and split.")
    return Dataset(films, tuple(profiles), bounded_histogram(training, len(films)), len(training))


def normalize_title(title: str) -> str:
    match = re.fullmatch(r"(.+),\s*(the|a|an)", title, flags=re.IGNORECASE)
    if match:
        title = f"{match[2]} {match[1]}"
    title = unicodedata.normalize("NFKD", title.casefold())
    title = "".join(char for char in title if not unicodedata.combining(char))
    return " ".join("".join(char if char.isalnum() else " " for char in title).split())


def load_plots(films: tuple[Film, ...], archive_path: Path) -> tuple[str, ...]:
    with open_tar(archive_path, "r:gz") as archive:
        metadata = archive.extractfile("MovieSummaries/movie.metadata.tsv")
        summaries = archive.extractfile("MovieSummaries/plot_summaries.txt")
        titles = defaultdict(set)
        for line in metadata:
            movie_id, _, name, released, *_ = line.decode("utf-8").rstrip("\n").split("\t")
            if released[:4].isdigit():
                titles[normalize_title(name), int(released[:4])].add(movie_id)

        matches = []
        for film in films:
            options = titles.get((normalize_title(film.title), film.year), set())
            if not options and " (" in film.title:
                main_title = film.title.split(" (", maxsplit=1)[0]
                options = titles.get((normalize_title(main_title), film.year), set())
            matches.append(next(iter(options)) if len(options) == 1 else None)

        counts = Counter(matches)
        unique_matches = {match for match in counts if match is not None and counts[match] == 1}
        plots = {}
        for line in summaries:
            movie_id, plot = line.decode("utf-8").split("\t", maxsplit=1)
            if movie_id in unique_matches:
                plots[movie_id] = " ".join(plot.split()[:PLOT_WORDS])
    return tuple(plots.get(match, "") for match in matches)


def movie_documents(films: tuple[Film, ...], plots: tuple[str, ...]) -> list[str]:
    return [
        f"{film.title} ({film.year}). Genres: {', '.join(film.genres)}. {plot}".strip()
        for film, plot in zip(films, plots, strict=True)
    ]

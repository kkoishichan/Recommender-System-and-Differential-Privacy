"""Select calibration examples and write a self-contained offline replay."""

from importlib.resources import files
import json

import numpy as np

from .data import Dataset, format_date
from .experiment import Slates, Study, log_popularity, supplement_score


DEMO_TITLES = {
    519: "机械战警 3",
    1393: "甜心先生",
    1527: "第五元素",
    1240: "终结者",
    1036: "虎胆龙威",
    2985: "机械战警",
    2986: "机械战警 2",
    1265: "土拨鼠之日",
    2692: "罗拉快跑",
    3471: "第三类接触",
}


def film_title(dataset: Dataset, item: int) -> str:
    film = dataset.films[item]
    if film.movie_id in DEMO_TITLES:
        return DEMO_TITLES[film.movie_id]
    name, separator, article = film.title.rpartition(", ")
    return f"{article} {name}" if separator and article in ("The", "A", "An") else film.title


def _names(dataset: Dataset, items: np.ndarray) -> list[str]:
    return [film_title(dataset, int(item)) for item in np.flatnonzero(items)]


def snapshot(study: Study, row: int, slate: Slates, reference: Slates, focus: list[int]) -> dict:
    dataset = study.dataset
    relevant = study.positive[row]
    hot = slate.masks["hot"][row]
    lost = reference.masks["hot"][row] & ~hot & relevant
    order = slate.popularity_order
    eligible = order[~study.seen[row, order]]
    heat_rank = {item: rank for rank, item in enumerate(eligible, start=1)}
    unused = np.flatnonzero(~(hot | study.seen[row]))
    arms = {}
    for arm, all_ranks in slate.ranked.items():
        ranks = all_ranks[row]
        mask = slate.masks[arm][row]
        final_rank = {item: rank for rank, item in enumerate(ranks, start=1)}
        extra_rank = {}
        if arm != "hot":
            scores = supplement_score(log_popularity(slate.heat), study.affinity[arm][row])
            sorted_extras = unused[np.argsort(-scores[unused], kind="stable")]
            extra_rank = {item: rank for rank, item in enumerate(sorted_extras, start=1)}
        arms[arm] = {
            "films": [
                {
                    "heat": heat_rank[item],
                    "supplement": extra_rank.get(item),
                    "rank": final_rank.get(item),
                    "blocked": bool(slate.locked_above_home[row, item]) and bool(lost[item]),
                }
                for item in focus
            ],
            "hits100": int((mask & relevant).sum()),
            "hits10": int(relevant[ranks[:10]].sum()),
            "restored": _names(dataset, lost & mask),
            "added": _names(dataset, ~hot & mask & relevant),
            "displaced": _names(dataset, hot & ~mask & relevant),
            "home": [film_title(dataset, int(item)) for item in ranks[:10]],
        }
    return {"arms": arms, "lost": _names(dataset, lost)}


def _make_case(
    study: Study,
    row: int,
    focus: list[int],
    title: str,
    epsilon: float,
    reference: Slates,
    draws: dict[float, Slates],
    semantic: np.ndarray | None,
    plots: tuple[str, ...],
) -> dict:
    dataset = study.dataset
    profile = dataset.profiles[row]
    films = []
    for item in focus:
        future = profile.future[item]
        film = dataset.films[item]
        match = None
        if semantic is not None and plots[item]:
            with_plots = [rating.item for rating in profile.history if plots[rating.item]]
            if with_plots:
                closest = max(with_plots, key=lambda past: float(semantic[past] @ semantic[item]))
                match = {"name": film_title(dataset, closest), "plot": plots[closest]}
        films.append({
            "name": film_title(dataset, item),
            "year": film.year,
            "genres": list(film.genres),
            "rating": future.stars,
            "date": format_date(future.timestamp),
            "plot": plots[item],
            "closest_plot": match,
        })
    return {
        "title": title,
        "anchor": format_date(profile.anchor),
        "epsilon": epsilon,
        "future_count": len(profile.future),
        "history": [{"name": film_title(dataset, rating.item), "stars": rating.stars} for rating in profile.history],
        "films": films,
        "reference": snapshot(study, row, reference, reference, focus),
        "draws": [
            {"epsilon": value, **snapshot(study, row, slate, reference, focus)}
            for value, slate in draws.items()
        ],
    }


def _examples(study: Study, reference: Slates, draws: dict[float, Slates]) -> list[tuple]:
    epsilon = 1.0 if 1.0 in draws else next(iter(draws))
    slate = draws[epsilon]
    lost = study.lost(reference, slate)
    arrived = study.positive & ~reference.masks["hot"] & slate.masks["hot"]
    ids = {film.movie_id: index for index, film in enumerate(study.dataset.films)}
    res = []
    if {1393, 1527} <= ids.keys():
        jerry, element = ids[1393], ids[1527]
        for row in np.flatnonzero(lost[:, jerry] & arrived[:, element]):
            future = study.dataset.profiles[row].future
            if future[jerry].stars == future[element].stars == 5 and lost[row].sum() == arrived[row].sum():
                res.append((int(row), [element, jerry], "两张五星牌", epsilon))
                break
    if not res:
        for row, hits in enumerate(lost):
            if hits.any():
                pair = [int(np.flatnonzero(hits)[0])]
                if arrived[row].any():
                    pair.append(int(np.flatnonzero(arrived[row])[0]))
                res.append((row, pair, "加噪前后", epsilon))
                break

    if study.methods:
        method = next(name for name in ("qwen", "tfidf", "genre") if name in study.methods)
        best = None
        best_score = (-1, -1)
        for eps, private in draws.items():
            restored = study.lost(reference, private) & private.masks[method]
            for row, item in zip(*np.nonzero(restored)):
                if any(row == r and item in focus for r, focus, _, _ in res):
                    continue
                competitors = [name for name in study.methods if name != method]
                unique = all(not private.masks[name][row, item] for name in competitors)
                on_home = item in private.ranked[method][row, :10]
                score = (int(unique), int(on_home))
                if score > best_score:
                    best_score, best = score, (int(row), [int(item)], "一部电影的补位过程", eps)
        if best is not None:
            res.append(best)
    if not res:
        res.append((0, [next(iter(study.dataset.profiles[0].future))], "一次推荐回放", epsilon))
    return res


def render_replay(
    study: Study,
    results: dict,
    reference: Slates,
    draws: dict[float, Slates],
    semantic: np.ndarray | None,
    plots: tuple[str, ...],
) -> str:
    payload = {
        "summary": results,
        "cases": [
            _make_case(study, row, focus, title, epsilon, reference, draws, semantic, plots)
            for row, focus, title, epsilon in _examples(study, reference, draws)
        ],
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = files("lost_movies").joinpath("demo.html").read_text(encoding="utf-8")
    return template.replace("<!-- DATA -->", encoded, 1)

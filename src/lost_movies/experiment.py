"""Paired comparisons of retrieval and ranking on the same noise releases."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from .data import Dataset
from .embeddings import profile_affinity


CANDIDATES = 100
SUPPLEMENT = 20
DISPLAY = 10
CONTENT_WEIGHT = 2
SEAT_QUANTILE = 0.95
HOME_METRICS = ("ndcg10", "restored_per_100", "hits_per_100")
BOOTSTRAP_SEED = 33893
BOOTSTRAP_REPEATS = 1000
HOME_BOOTSTRAP_REPEATS = 1500


def log_popularity(heat: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(heat, 0))


def supplement_score(log_heat: np.ndarray, affinity: np.ndarray) -> np.ndarray:
    return log_heat + CONTENT_WEIGHT * affinity


@dataclass
class Slates:
    heat: np.ndarray
    popularity_order: np.ndarray
    ranked: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    locked_above_home: np.ndarray


class SingleSeatRanker:
    """Promote one candidate using affinities computed from pre-anchor history."""

    def __init__(
        self, seen: np.ndarray, tfidf: np.ndarray, qwen: np.ndarray, *, margin: float = 0.0,
        require_agreement: bool = False,
    ) -> None:
        seen_count = seen.sum(axis=1, keepdims=True)
        unseen_span = seen.shape[1] - seen_count - 1
        percentiles = []
        for affinity in (tfidf, qwen):
            ranks = rankdata(np.where(seen, -np.inf, affinity), axis=1, method="average")
            percentiles.append((ranks - seen_count - 1) / unseen_span)
        self.signal_scores = tuple(percentiles)
        self.require_agreement = require_agreement
        self.score = (percentiles[0] + percentiles[1]) / 2
        self.threshold = np.nanquantile(np.where(seen, np.nan, self.score), SEAT_QUANTILE, axis=1)
        self.margin = margin

    def challenger(self, ranked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the best challenger and its eligible score advantage for each user."""
        remaining = ranked[:, DISPLAY:]
        scores = np.take_along_axis(self.score, remaining, axis=1)
        rows = np.arange(len(ranked))
        # argmax breaks score ties in the order of the original ranking.
        challenger = remaining[rows, scores.argmax(axis=1)]
        challenger_score = self.score[rows, challenger]
        incumbent_score = self.score[rows, ranked[:, DISPLAY - 1]]
        gain = np.where(challenger_score >= self.threshold, challenger_score - incumbent_score, -np.inf)
        if self.require_agreement:
            incumbent = ranked[:, DISPLAY - 1]
            agreed = np.logical_and.reduce([
                signal[rows, challenger] > signal[rows, incumbent] for signal in self.signal_scores
            ])
            gain = np.where(agreed, gain, -np.inf)
        return challenger, gain

    def homepage(self, ranked: np.ndarray) -> np.ndarray:
        challenger, gain = self.challenger(ranked)
        home = ranked[:, :DISPLAY].copy()
        promote = gain > self.margin
        home[promote, -1] = challenger[promote]
        return home


class Study:
    def __init__(self, dataset: Dataset, features: dict, methods: list[str]) -> None:
        self.dataset = dataset
        self.methods = methods
        self.affinity = {
            name: profile_affinity(dataset.profiles, items) for name, items in features.items()
        }
        size = (len(dataset.profiles), len(dataset.films))
        self.seen = np.zeros(size, dtype=bool)
        self.positive = np.zeros(size, dtype=bool)
        for row, profile in enumerate(dataset.profiles):
            self.seen[row, list(profile.seen)] = True
            self.positive[row, list(profile.future)] = True
        self.rows = np.arange(size[0])[:, None]
        if np.any((~self.seen).sum(axis=1) < CANDIDATES + SUPPLEMENT):
            raise ValueError("Each evaluation user needs at least 120 unseen films in the catalog.")
        self.relevant = self.positive.sum(axis=1)
        self.discount = 1 / np.log2(np.arange(2, DISPLAY + 2))
        self.ideal = self.discount.cumsum()[np.minimum(self.relevant, DISPLAY) - 1]

    def rank(self, heat: np.ndarray) -> Slates:
        order = np.argsort(-heat, kind="stable")
        eligible = ~self.seen[:, order]
        in_pool = eligible & (eligible.cumsum(axis=1) <= CANDIDATES)
        hot = np.broadcast_to(order, self.seen.shape)[in_pool].reshape(len(self.rows), CANDIDATES)
        hot_mask = np.zeros_like(self.seen)
        hot_mask[self.rows, hot] = True
        excluded = self.seen | hot_mask
        log_heat = log_popularity(heat)
        fixed_ranker = log_heat + self.affinity["genre"]
        locked = hot[:, :CANDIDATES - SUPPLEMENT]
        locked_order = np.lexsort((locked, -fixed_ranker[self.rows, locked]), axis=1)
        tenth_locked = np.take_along_axis(locked, locked_order[:, DISPLAY - 1:DISPLAY], axis=1)
        home_gate = fixed_ranker[self.rows, tenth_locked]
        # These items trail at least ten retained films, regardless of the other supplement choices.
        locked_above_home = (fixed_ranker < home_gate) | (
            (fixed_ranker == home_gate) & (np.arange(heat.size) > tenth_locked)
        )
        pools = {"hot": hot}
        for method in self.methods:
            scores = supplement_score(log_heat, self.affinity[method])
            scores[excluded] = -np.inf
            extras = np.argsort(-scores, axis=1, kind="stable")[:, :SUPPLEMENT]
            pools[method] = np.concatenate((hot[:, :CANDIDATES - SUPPLEMENT], extras), axis=1)

        ranked = {}
        masks = {}
        for arm, candidates in pools.items():
            mask = np.zeros_like(self.seen)
            mask[self.rows, candidates] = True
            scores = fixed_ranker[self.rows, candidates]
            order_within_pool = np.lexsort((candidates, -scores), axis=1)
            ranked[arm] = np.take_along_axis(candidates, order_within_pool, axis=1)
            masks[arm] = mask
        return Slates(heat, order, ranked, masks, locked_above_home)

    def homepage_quality(self, home: np.ndarray) -> dict[str, np.ndarray]:
        in_top10 = self.positive[self.rows, home]
        return {
            "ndcg10": (in_top10 @ self.discount) / self.ideal,
            "hits10": in_top10.sum(axis=1),
        }

    def quality(self, slate: Slates, arm: str) -> dict[str, np.ndarray]:
        return {
            "recall100": (self.positive & slate.masks[arm]).sum(axis=1) / self.relevant,
            **self.homepage_quality(slate.ranked[arm][:, :DISPLAY]),
        }

    def lost(self, reference: Slates, noisy: Slates) -> np.ndarray:
        return self.positive & reference.masks["hot"] & ~noisy.masks["hot"]

    def trace(self, reference: Slates, noisy: Slates, arm: str) -> dict[str, np.ndarray]:
        lost = self.lost(reference, noisy)
        kept = noisy.masks[arm]
        hot = noisy.masks["hot"]
        added = (self.positive & ~hot & kept).sum(axis=1)
        displaced = (self.positive & hot & ~kept).sum(axis=1)
        return {
            "restored": (lost & kept).sum(axis=1),
            "restored_top10": lost[self.rows, noisy.ranked[arm][:, :DISPLAY]].sum(axis=1),
            "added": added,
            "displaced": displaced,
            "net": added - displaced,
        }


def _means(records: list[dict[str, np.ndarray]]) -> dict[str, float]:
    return {name: float(np.mean([row[name] for row in records])) for name in records[0]}


def paired_resamples(
    draws: int, users: int, repeats: int, *, seed: int = BOOTSTRAP_SEED,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Resample evaluation users and whole noise draws, holding the training data fixed."""
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        yield rng.integers(draws, size=draws), rng.integers(users, size=users)


def paired_interval(values: np.ndarray, repeats: int = BOOTSTRAP_REPEATS) -> list[float]:
    draws, users = values.shape
    samples = [
        values[by_draw[:, None], by_user].mean()
        for by_draw, by_user in paired_resamples(draws, users, repeats)
    ]
    return np.quantile(samples, [0.025, 0.975]).tolist()


def homepage_record(
    study: Study, home: np.ndarray, original: np.ndarray, lost: np.ndarray
) -> dict[str, np.ndarray]:
    quality = study.homepage_quality(home)
    swapped = home[:, -1] != original[:, -1]
    rows = study.rows.ravel()
    return {
        "ndcg10": quality["ndcg10"],
        "restored_per_100": 100 * lost[study.rows, home].sum(axis=1),
        "hits_per_100": 100 * quality["hits10"],
        "swapped": swapped,
        "promoted_high": swapped & study.positive[rows, home[:, -1]],
        "displaced_high": swapped & study.positive[rows, original[:, -1]],
    }


def _homepage_delta(treatment: dict[str, np.ndarray], baseline: dict[str, np.ndarray]) -> dict:
    result = {}
    for metric in HOME_METRICS:
        delta = treatment[metric] - baseline[metric]
        result[metric] = {
            "delta": float(delta.mean()),
            "ci_95": paired_interval(delta, repeats=HOME_BOOTSTRAP_REPEATS),
        }
    return result


def _summarize_homepages(records: dict[tuple[str, str], list[dict[str, np.ndarray]]]) -> dict:
    samples = {
        cell: {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        for cell, rows in records.items()
    }
    baseline = samples["hot", "original"]
    results = {}
    for (arm, ranker), sample in samples.items():
        restored = sample["restored_per_100"]
        summary = {
            **{metric: float(sample[metric].mean()) for metric in HOME_METRICS},
            "restored_count": int(restored.sum() // 100),
            "restored_per_100_ci_95": paired_interval(restored, repeats=HOME_BOOTSTRAP_REPEATS),
            "vs_hot_original": _homepage_delta(sample, baseline),
        }
        if ranker == "single_seat":
            summary["vs_own_original"] = _homepage_delta(sample, samples[arm, "original"])
            summary["last_seat"] = {
                "swaps": int(sample["swapped"].sum()),
                "swap_rate": float(sample["swapped"].mean()),
                "promoted_high_per_100": 100 * float(sample["promoted_high"].mean()),
                "displaced_high_per_100": 100 * float(sample["displaced_high"].mean()),
            }
        results.setdefault(arm, {})[ranker] = summary
    comparison = {"requests": int(baseline["ndcg10"].size), "arms": results}
    if {"qwen", "tfidf"} <= results.keys():
        comparison["qwen_vs_tfidf"] = {
            ranker: _homepage_delta(samples["qwen", ranker], samples["tfidf", ranker])
            for ranker in ("original", "single_seat")
        }
    return comparison


def noisy_slates(study: Study, epsilon: float, draws: int, seed: int) -> Iterator[Slates]:
    """Yield one shared popularity release per simulated draw."""
    for rep in range(draws):
        noise = np.random.default_rng(seed + rep).laplace(0, 1 / epsilon, size=study.dataset.heat.shape)
        yield study.rank(study.dataset.heat + noise)


def run_experiment(
    study: Study, epsilons: list[float], draws: int, seed: int, *, seat_ranker: SingleSeatRanker | None = None
) -> tuple[dict, Slates, dict[float, Slates]]:
    reference = study.rank(study.dataset.heat)
    arms = ("hot", *study.methods)
    clean = {arm: study.quality(reference, arm) for arm in arms}
    summary = {"reference": {arm: _means([clean[arm]]) for arm in arms}, "by_epsilon": []}
    first_draws = {}
    for epsilon in epsilons:
        quality = {arm: [] for arm in arms}
        traces = {arm: [] for arm in study.methods}
        homes = {(arm, ranker): [] for arm in arms for ranker in ("original", "single_seat")}
        losses = []
        for rep, noisy in enumerate(noisy_slates(study, epsilon, draws, seed)):
            if rep == 0:
                first_draws[epsilon] = noisy
            lost = study.lost(reference, noisy)
            left = reference.masks["hot"] & ~noisy.masks["hot"]
            arrived = ~reference.masks["hot"] & noisy.masks["hot"]
            losses.append({
                "replaced": left.sum(axis=1),
                "lost_high": lost.sum(axis=1),
                "new_high": (study.positive & arrived).sum(axis=1),
                "users_losing_high": lost.any(axis=1),
                "lost_blocked_from_home": (lost & noisy.locked_above_home).sum(axis=1),
            })
            for arm in arms:
                quality[arm].append(study.quality(noisy, arm))
                if seat_ranker is not None:
                    original = noisy.ranked[arm][:, :DISPLAY]
                    home = seat_ranker.homepage(noisy.ranked[arm])
                    homes[arm, "original"].append(homepage_record(study, original, original, lost))
                    homes[arm, "single_seat"].append(homepage_record(study, home, original, lost))
            for arm in study.methods:
                traces[arm].append(study.trace(reference, noisy, arm))

        loss = _means(losses)
        loss["lost_blocked_fraction"] = (
            loss["lost_blocked_from_home"] / loss["lost_high"] if loss["lost_high"] else None
        )
        noisy_hot = np.stack([data["recall100"] for data in quality["hot"]])
        recall_loss = clean["hot"]["recall100"] - noisy_hot
        loss["recall_drop"] = float(recall_loss.mean())
        loss["recall_drop_ci"] = paired_interval(recall_loss)
        result = {"epsilon": epsilon, "loss": loss, "hot": _means(quality["hot"]), "arms": {}}
        for arm in study.methods:
            recovery = _means(traces[arm])
            recovery["restored_fraction"] = recovery["restored"] / loss["lost_high"] if loss["lost_high"] else None
            noisy_arm = np.stack([data["recall100"] for data in quality[arm]])
            gain = noisy_arm - noisy_hot
            interaction = gain - (clean[arm]["recall100"] - clean["hot"]["recall100"])
            result["arms"][arm] = {
                **_means(quality[arm]),
                "audit": recovery,
                "recall_gain": float(gain.mean()),
                "recall_gain_ci": paired_interval(gain),
                "interaction": float(interaction.mean()),
                "interaction_ci": paired_interval(interaction),
            }
        if "qwen" in study.methods and "tfidf" in study.methods:
            semantic = np.stack([data["recall100"] for data in quality["qwen"]])
            lexical = np.stack([data["recall100"] for data in quality["tfidf"]])
            contrast = semantic - lexical
            result["qwen_vs_tfidf"] = {
                "recall_gain": float(contrast.mean()),
                "recall_gain_ci": paired_interval(contrast),
                "restored_delta": result["arms"]["qwen"]["audit"]["restored"]
                - result["arms"]["tfidf"]["audit"]["restored"],
            }
        if seat_ranker is not None:
            result["home_comparison"] = _summarize_homepages(homes)
        summary["by_epsilon"].append(result)
        print(
            f"ε={epsilon:g}  Recall@100 {result['hot']['recall100']:.2%}  "
            f"candidate replacements {loss['replaced']:.1f}  "
            f"future likes lost {loss['lost_high']:.2f}/user",
            flush=True,
        )
    return summary, reference, first_draws

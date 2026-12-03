"""Fixed-policy calibration diagnostics, with paired user/noise uncertainty."""

from pathlib import Path

import numpy as np

from .experiment import (
    BOOTSTRAP_SEED, DISPLAY, HOME_BOOTSTRAP_REPEATS, SingleSeatRanker, Study, homepage_record,
    noisy_slates, paired_resamples,
)


POLICIES = {
    "hot_original": "Popularity / original",
    "tfidf_original": "TF-IDF retrieval / original",
    "qwen_original": "Qwen retrieval / original",
    "tfidf_joint20": "TF-IDF retrieval / joint 0.20",
    "qwen_lexical20": "TF-IDF signal / 0.20",
    "qwen_semantic20": "Qwen signal / 0.20",
    "qwen_joint20": "Joint signals / 0.20",
    "qwen_joint35": "Joint signals / 0.35",
    "qwen_random": "Random choice / matched swaps",
    "qwen_oracle": "Label-informed recovery bound",
}


def record(study: Study, home: np.ndarray, original: np.ndarray, lost: np.ndarray) -> dict:
    result = homepage_record(study, home, original, lost)
    rows = study.rows.ravel()
    before = study.positive[rows, original[:, -1]]
    after = study.positive[rows, home[:, -1]]
    swap = result["swapped"]
    return {
        "ndcg10": result["ndcg10"],
        "restored_per_100": result["restored_per_100"],
        "hits_per_100": result["hits_per_100"],
        "swaps_per_100": 100 * swap,
        "gained_hit_per_100": 100 * (swap & ~before & after),
        "lost_hit_per_100": 100 * (swap & before & ~after),
        "both_high_per_100": 100 * (swap & before & after),
        "neither_high_per_100": 100 * (swap & ~before & ~after),
    }


def expected_random_record(
    study: Study, ranked: np.ndarray, swap: np.ndarray, lost: np.ndarray,
) -> dict:
    """Exact expectation over uniform positions 11--100 on the same swap events."""
    original = ranked[:, :DISPLAY]
    result = record(study, original, original, lost)
    rows = study.rows.ravel()
    before = study.positive[rows, original[:, -1]].astype(float)
    probability = study.positive[study.rows, ranked[:, DISPLAY:]].mean(axis=1)
    lost_probability = lost[study.rows, ranked[:, DISPLAY:]].mean(axis=1)
    before_lost = lost[rows, original[:, -1]]
    change = swap * (probability - before)
    result.update({
        "ndcg10": result["ndcg10"] + change * study.discount[-1] / study.ideal,
        "hits_per_100": result["hits_per_100"] + 100 * change,
        "restored_per_100": result["restored_per_100"] + 100 * swap * (lost_probability - before_lost),
        "swaps_per_100": 100 * swap,
        "gained_hit_per_100": 100 * swap * (1 - before) * probability,
        "lost_hit_per_100": 100 * swap * before * (1 - probability),
        "both_high_per_100": 100 * swap * before * probability,
        "neither_high_per_100": 100 * swap * (1 - before) * (1 - probability),
    })
    return result


def recovery_oracle(ranked: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """Non-deployable recovery bound using labels; keep the original first nine."""
    home = ranked[:, :DISPLAY].copy()
    remaining = ranked[:, DISPLAY - 1:]
    rows = np.arange(len(ranked))
    possible = lost[rows[:, None], remaining]
    replace = possible.any(axis=1)
    home[replace, -1] = remaining[rows, possible.argmax(axis=1)][replace]
    return home


def summarize_arrays(
    arrays: dict[str, np.ndarray], *, repeats: int = HOME_BOOTSTRAP_REPEATS, seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Batch the same crossed paired bootstrap used by the primary experiment."""
    names = list(arrays)
    values = np.stack([arrays[name] for name in names]).astype(float)
    metrics, draws, users = values.shape
    draw_weights = np.empty((repeats, draws))
    user_weights = np.empty((repeats, users))
    for index, (by_draw, by_user) in enumerate(paired_resamples(draws, users, repeats, seed=seed)):
        draw_weights[index] = np.bincount(by_draw, minlength=draws)
        user_weights[index] = np.bincount(by_user, minlength=users)
    # Bound intermediate memory when many policy outcomes are summarized together.
    bounds = []
    for start in range(0, metrics, 16):
        by_user = np.einsum("mdu,bu->bmd", values[start:start + 16], user_weights, optimize=True)
        samples = np.einsum("bmd,bd->bm", by_user, draw_weights) / (draws * users)
        bounds.append(np.quantile(samples, [0.025, 0.975], axis=0))
    intervals = np.concatenate(bounds, axis=1)
    return {
        name: {"mean": float(values[index].mean()), "ci_95": intervals[:, index].tolist()}
        for index, name in enumerate(names)
    }


def collect_samples(study: Study, epsilon: float, draws: int, seed: int) -> dict[str, np.ndarray]:
    rankers = {
        "qwen_lexical20": SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["tfidf"], margin=.2),
        "qwen_semantic20": SingleSeatRanker(study.seen, study.affinity["qwen"], study.affinity["qwen"], margin=.2),
        "qwen_joint20": SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["qwen"], margin=.2),
        "qwen_joint35": SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["qwen"], margin=.35),
    }
    reference = study.rank(study.dataset.heat)
    clean_recall = {arm: study.quality(reference, arm)["recall100"] for arm in ("hot", "tfidf", "qwen")}
    records = {}

    def append(prefix: str, values: dict) -> None:
        for metric, value in values.items():
            records.setdefault(f"{prefix}__{metric}", []).append(value)

    for index, slate in enumerate(noisy_slates(study, epsilon, draws, seed)):
        lost = study.lost(reference, slate)
        ranked = slate.ranked["qwen"]
        original = ranked[:, :DISPLAY]
        homes = {name: ranker.homepage(ranked) for name, ranker in rankers.items()}
        homes.update({f"{arm}_original": slate.ranked[arm][:, :DISPLAY] for arm in ("hot", "tfidf", "qwen")})
        homes["tfidf_joint20"] = rankers["qwen_joint20"].homepage(slate.ranked["tfidf"])
        homes["qwen_oracle"] = recovery_oracle(ranked, lost)
        for policy, home in homes.items():
            arm = "tfidf" if policy.startswith("tfidf") else "hot" if policy.startswith("hot") else "qwen"
            append(policy, record(study, home, slate.ranked[arm][:, :DISPLAY], lost))
        swapped = homes["qwen_joint20"][:, -1] != original[:, -1]
        append("qwen_random", expected_random_record(study, ranked, swapped, lost))
        append("pipeline", {
            "lost_per_100": 100 * lost.sum(axis=1),
            "candidate_restored_per_100": 100 * (lost & slate.masks["qwen"]).sum(axis=1),
            "blocked_per_100": 100 * (lost & slate.locked_above_home).sum(axis=1),
        })
        noisy_recall = {arm: study.quality(slate, arm)["recall100"] for arm in clean_recall}
        for arm in ("tfidf", "qwen"):
            clean_gain = clean_recall[arm] - clean_recall["hot"]
            noisy_gain = noisy_recall[arm] - noisy_recall["hot"]
            append(f"recall_{arm}", {
                "clean_gain_pp": 100 * clean_gain,
                "noisy_gain_pp": 100 * noisy_gain,
                "interaction_pp": 100 * (noisy_gain - clean_gain),
            })
        if (index + 1) % 20 == 0 or index + 1 == draws:
            print(f"Evidence epsilon={epsilon:g}: {index + 1}/{draws} shared noise releases", flush=True)
    return {name: np.stack(values) for name, values in records.items()}


def summarize_block(arrays: dict[str, np.ndarray], start: int, stop: int) -> dict:
    values = {key: value[start:stop] for key, value in arrays.items()}
    for policy in POLICIES:
        for metric in ("ndcg10", "restored_per_100", "hits_per_100"):
            values[f"{policy}__delta_{metric}"] = values[f"{policy}__{metric}"] - values[f"hot_original__{metric}"]
    for baseline in ("qwen_random", "qwen_lexical20", "qwen_semantic20", "tfidf_joint20"):
        for metric in ("ndcg10", "restored_per_100", "hits_per_100"):
            values[f"joint20_vs_{baseline}__{metric}"] = values[f"qwen_joint20__{metric}"] - values[f"{baseline}__{metric}"]
    stats = summarize_arrays(values)
    grouped = {}
    for key, result in stats.items():
        group, metric = key.split("__")
        grouped.setdefault(group, {})[metric] = result
    restored = values["qwen_joint20__restored_per_100"]
    return {
        "draws": stop - start,
        "users": restored.shape[1],
        "primary_recovery_events": int(round(restored.sum() / 100)),
        "primary_users_with_any_recovery": int((restored > 0).any(axis=0).sum()),
        "statistics": grouped,
    }


def build_evidence(study: Study, epsilons: list[float], draws: int, seed: int, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    results = {
        "format_version": 1,
        "confirmation_evaluated": False,
        "policy_labels": POLICIES,
        "fixed_margins": [.2, .35],
        "oracle_uses_future_labels": True,
        "random_control": "Exact expectation of uniform positions 11--100; same joint-0.20 swap mask.",
        "interval_scope": "Crossed paired bootstrap of users and whole noise releases, conditional on training data.",
        "limitations": "Calibration users reused. Extra noise releases are not user-level confirmation. Exploratory comparisons have no multiplicity correction.",
        "by_epsilon": [],
    }
    for epsilon in epsilons:
        samples = collect_samples(study, epsilon, draws, seed)
        np.savez_compressed(
            output / f"samples-epsilon-{epsilon:g}.npz", **samples,
            user_ids=np.array([profile.user_id for profile in study.dataset.profiles]),
            noise_seeds=np.arange(seed, seed + draws),
        )
        blocks = {"all": summarize_block(samples, 0, draws)}
        if draws > 20:
            blocks["original20"] = summarize_block(samples, 0, 20)
            blocks["additional"] = summarize_block(samples, 20, draws)
        results["by_epsilon"].append({"epsilon": epsilon, "blocks": blocks})
        if epsilon == .5:
            diagnostics = {
                "ndcg10_delta": samples["qwen_joint20__ndcg10"] - samples["hot_original__ndcg10"],
                "restored_per_100": samples["qwen_joint20__restored_per_100"],
            }
            results["interval_monte_carlo_check"] = {
                "purpose": "Post hoc numerical-stability diagnostic. Primary 1500-resample intervals remain unchanged.",
                "repeats_per_seed": 10000,
                "runs": [
                    {"seed": bootstrap_seed, **summarize_arrays(diagnostics, repeats=10000, seed=bootstrap_seed)}
                    for bootstrap_seed in range(BOOTSTRAP_SEED, BOOTSTRAP_SEED + 5)
                ],
            }
        print(f"Summarized epsilon={epsilon:g}, fixed policies and paired differences", flush=True)
    return results

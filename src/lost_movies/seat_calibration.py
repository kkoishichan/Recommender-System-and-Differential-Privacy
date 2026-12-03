"""Calibrate the minimum score advantage for swapping the last homepage seat."""

import numpy as np

from .experiment import (
    DISPLAY, HOME_BOOTSTRAP_REPEATS, HOME_METRICS, SingleSeatRanker, Study,
    homepage_record, noisy_slates, paired_interval, paired_resamples,
)


REPORT_MARGINS = np.arange(0, 101, 5) / 100
MIN_RESTORED_PER_100 = 1.0
MIN_NDCG_LOWER_BOUND = -0.003


def _gated_sums(base: float, increments: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return base + np.concatenate(([0], np.cumsum(increments)))[counts]


def sweep_seat_margins(
    study: Study, ranker: SingleSeatRanker, epsilon: float, draws: int, seed: int
) -> dict:
    reference = study.rank(study.dataset.heat)
    records = {role: [] for role in ("hot", "original", "proposed")}
    gains = []
    for slate in noisy_slates(study, epsilon, draws, seed):
        hot = slate.ranked["hot"][:, :DISPLAY]
        ranked = slate.ranked["qwen"]
        original = ranked[:, :DISPLAY]
        challenger, gain = ranker.challenger(ranked)
        proposed = original.copy()
        proposed[:, -1] = challenger
        lost = study.lost(reference, slate)
        records["hot"].append(homepage_record(study, hot, hot, lost))
        records["original"].append(homepage_record(study, original, original, lost))
        records["proposed"].append(homepage_record(study, proposed, original, lost))
        gains.append(gain)

    advantage = np.stack(gains)
    positive = np.flatnonzero(advantage.ravel() > 0)
    order = positive[np.argsort(-advantage.ravel()[positive], kind="stable")]
    sorted_gains = advantage.ravel()[order]
    margins = np.union1d(REPORT_MARGINS, sorted_gains)
    # Each threshold keeps the same prefix until it reaches an observed gain.
    counts = np.searchsorted(-sorted_gains, -margins, side="left")
    hot, original, proposed = (
        {metric: np.stack([row[metric] for row in records[role]]) for metric in HOME_METRICS}
        for role in ("hot", "original", "proposed")
    )
    requests = advantage.size

    base = {
        "ndcg10": original["ndcg10"] - hot["ndcg10"],
        "hits_per_100": original["hits_per_100"] - hot["hits_per_100"],
        "restored_per_100": original["restored_per_100"],
    }
    change = {metric: proposed[metric] - original[metric] for metric in HOME_METRICS}
    means = {
        metric: _gated_sums(base[metric].sum(), change[metric].ravel()[order], counts) / requests
        for metric in HOME_METRICS
    }

    # Draw and user multiplicities give the exact same means as a paired resample.
    # The prefix sums evaluate all distinct gate decisions on each resample.
    bootstrap = np.empty((HOME_BOOTSTRAP_REPEATS, len(margins)))
    _, users = advantage.shape
    ndcg_before = base["ndcg10"].ravel()
    ndcg_swaps = change["ndcg10"].ravel()[order]
    for i, (by_draw, by_user) in enumerate(paired_resamples(draws, users, HOME_BOOTSTRAP_REPEATS)):
        weights = np.outer(np.bincount(by_draw, minlength=draws), np.bincount(by_user, minlength=users)).ravel()
        bootstrap[i] = _gated_sums(weights @ ndcg_before, weights[order] * ndcg_swaps, counts) / requests
    bounds = np.quantile(bootstrap, [0.025, 0.975], axis=0)

    meets_recovery = means["restored_per_100"] >= MIN_RESTORED_PER_100
    meets_quality = bounds[0] >= MIN_NDCG_LOWER_BOUND
    passes = np.flatnonzero(meets_recovery & meets_quality & (counts < counts[0]))

    def result(index: int) -> dict:
        margin = margins[index]
        restored = original["restored_per_100"] + change["restored_per_100"] * (advantage > margin)
        return {
            "minimum_margin": float(margin),
            "swaps": int(counts[index]),
            "swap_rate": float(counts[index] / requests),
            "restored_count": int(restored.sum() // 100),
            "restored_per_100": float(means["restored_per_100"][index]),
            "restored_per_100_ci_95": paired_interval(restored, repeats=HOME_BOOTSTRAP_REPEATS),
            "ndcg10_delta": float(means["ndcg10"][index]),
            "ndcg10_delta_ci_95": bounds[:, index].tolist(),
            "hits_per_100_delta": float(means["hits_per_100"][index]),
        }

    recovery = np.flatnonzero(meets_recovery)
    quality = np.flatnonzero(meets_quality)
    # Use the smallest margin giving the strictest passing swap policy.
    strictest = passes[np.argmin(counts[passes])] if passes.size else None
    return {
        "epsilon": epsilon,
        "requests": requests,
        "baseline": {"candidate_method": "hot", "ranking": "original", "ndcg10": float(hot["ndcg10"].mean())},
        "candidate_method": "qwen",
        "targets": {
            "min_restored_per_100": MIN_RESTORED_PER_100,
            "min_ndcg10_delta_ci_lower": MIN_NDCG_LOWER_BOUND,
        },
        "distinct_swap_policies": int(np.unique(counts).size),
        "policies_meeting_recovery": int(np.unique(counts[meets_recovery]).size),
        "policies_meeting_both_with_fewer_swaps": int(np.unique(counts[passes]).size),
        "threshold_grid": [result(index) for index in np.searchsorted(margins, REPORT_MARGINS)],
        "best_quality_at_target_recovery": result(recovery[bounds[0, recovery].argmax()]) if recovery.size else None,
        "best_recovery_at_target_quality": result(quality[means["restored_per_100"][quality].argmax()]) if quality.size else None,
        "strictest_passing_policy": result(strictest) if strictest is not None else None,
    }

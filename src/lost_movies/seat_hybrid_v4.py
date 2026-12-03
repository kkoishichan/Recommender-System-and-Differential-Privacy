"""Frozen calibration-only hybrid-prior experiment; no model encoding or UI writes.

Decision functions receive public noisy scores and pre-anchor content scores only.
Saved candidate traces allow offline reconstruction of decisions and all metrics.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import rankdata

from .data import load_dataset, load_plots, movie_documents
from .embeddings import genre_vectors, lexical_vectors
from .evidence import record, summarize_arrays
from .experiment import Study, log_popularity, noisy_slates
from .seat_audit_v2 import history_geometry
from .seat_gate_v2 import METRICS as FROZEN_METRICS
from .seat_history_v3 import make_rankers, validate_calibration, verify_hashes, digest, write_json

SCOPE = "Calibration v4 hybrid-prior exploration"
V1, V3 = "qwen_joint20", "qwen_top2_joint20"
BASELINES = ("hot_original", "qwen_original", V1, V3)
ALPHAS = {"seat10_a3": .3, "seat10_a5": .5, "seat10_a7": .7, "top10_a3": .3}
PRIMARY = "seat10_a3"
POLICIES = (*BASELINES, *ALPHAS)
METRICS = ("ndcg10", "restored_per_100", "hits_per_100", "swaps_per_100",
           "replacement_films_per_100", "changed_positions_per_100", "first9_changed_per_100",
           "added_high_films_per_100", "removed_high_films_per_100")
CONTRAST_METRICS = ("ndcg10", "restored_per_100", "hits_per_100", "swaps_per_100",
                    "replacement_films_per_100", "first9_changed_per_100")
SPECIFICATION = {
    "scope": SCOPE, "confirmation_evaluated": False, "protocol": "revised", "split": "calibration",
    "evaluation_users": 117, "evaluation_user_tail": 0, "cutoff": "2001-01-01",
    "history_length": 5, "top_k": 2, "candidate_count": 100, "eligibility_quantile": .95,
    "noise_seeds": list(range(1627, 1727)), "epsilons": [.5, 1., 2.], "primary_epsilon": .5,
    "candidates": "Original Qwen 80+20 pool and original ordering, using mean-history retrieval affinity",
    "semantic_signal": "v3 joint_top2: mean of original TF-IDF unseen-catalog percentile and top-2 Qwen percentile",
    "q95": "v3 95th percentile of joint_top2 over the entire unseen catalog; equality qualifies",
    "fixed_ranker": "log1p(max(published_noisy_heat, 0)) + pre-anchor genre_affinity",
    "cand_pct_fixed": "(average rank of fixed_ranker within the 100 candidates - 1) / 99; ascending ranks",
    "hybrid": "alpha * cand_pct_fixed + (1-alpha) * joint_top2",
    "alphas": ALPHAS, "primary_policy": PRIMARY,
    "single_seat": "Keep original first 9. Among original positions 11..100 satisfying q95, take maximum hybrid; swap only if strictly above original slot-10 hybrid. No additional margin.",
    "tie_rule": "Equal challenger or full-ranking hybrid scores keep original candidate order; equal incumbent/challenger scores do not swap",
    "full_home_control": "top10_a3: stable descending hybrid over all 100 candidates, take 10; no q95 gate and no locked seats",
    "control_interpretation": "Full-home control compares a complete reranking strategy, not an isolated causal effect of locking nine seats; eligibility also differs",
    "bootstrap": {"repeats": 1500, "seed": 33893, "unit": "crossed users x whole shared-noise releases, paired"},
    "targets": {"restored_per_100_min": 1., "delta_ndcg10_ci_low_min": -.003},
    "history_groups": {"low_lt": .3729036748409271, "high_ge": .3927643299102783,
                       "definition": "Same v1/v3 groups from v2 epsilon=0.5 swap-weighted quintiles; low Q1-Q2, high Q4-Q5"},
    "swaps_per_100": "Requests whose ordered homepage differs from same-candidate qwen_original, times 100; for top10 includes reordering without membership change",
    "replacement_films_per_100": "Films newly entering the homepage relative to qwen_original, times 100",
    "high_rating_changes": "Added/removed high-rated films count set differences separately, including both-high replacements; not v1's exclusive swap outcome classes",
    "evaluation_labels": "Future high ratings and clean-reference lost flags are used only after ranking, saved as evaluation-only trace fields",
    "after_results": "Run once; report all alphas and epsilons; no selection, retuning or confirmation inference",
}


def candidate_percentiles(fixed: np.ndarray) -> np.ndarray:
    if fixed.shape[-1] != 100 or not np.isfinite(fixed).all():
        raise ValueError("Expected exactly 100 finite candidate fixed scores.")
    return (rankdata(fixed, method="average", axis=-1) - 1) / 99


def hybrid_positions(fixed: np.ndarray, joint: np.ndarray, q95: np.ndarray, policy: str) -> np.ndarray:
    """Return positions within an originally ranked candidate list; no labels accepted."""
    if fixed.shape != joint.shape or q95.shape != joint.shape[:-1] or not np.isfinite(joint).all():
        raise ValueError("Candidate score/qualification shapes or values are invalid.")
    if not np.isfinite(q95).all():
        raise ValueError("Nonfinite content qualification threshold.")
    alpha = ALPHAS[policy]
    hybrid = alpha * candidate_percentiles(fixed) + (1 - alpha) * joint
    if policy == "top10_a3":
        return np.argsort(-hybrid, axis=-1, kind="stable")[..., :10]
    eligible = joint[..., 10:] >= q95[..., None]
    available = np.where(eligible, hybrid[..., 10:], -np.inf)
    position = available.argmax(axis=-1) + 10
    challenger = np.take_along_axis(hybrid, position[..., None], axis=-1)[..., 0]
    promote = eligible.any(axis=-1) & (challenger > hybrid[..., 9])
    home = np.broadcast_to(np.arange(10), (*fixed.shape[:-1], 10)).copy()
    home[..., 9] = np.where(promote, position, 9)
    return home


def trace_metrics(home_ids: np.ndarray, high: np.ndarray, lost: np.ndarray,
                  original_ids: np.ndarray, original_high: np.ndarray, ideal: np.ndarray) -> dict:
    """Metrics valid for one-seat swaps AND arbitrary full-home permutations."""
    if home_ids.shape != high.shape or home_ids.shape != lost.shape or home_ids.shape[-1] != 10:
        raise ValueError("Invalid homepage trace shape.")
    if not np.all(np.diff(np.sort(home_ids, axis=-1), axis=-1) > 0):
        raise ValueError("Homepage contains duplicate movies.")
    added = ~(home_ids[..., :, None] == original_ids[..., None, :]).any(axis=-1)
    removed = ~(original_ids[..., :, None] == home_ids[..., None, :]).any(axis=-1)
    changed = home_ids != original_ids
    discounts = 1 / np.log2(np.arange(2, 12))
    return {
        "ndcg10": (high @ discounts) / ideal,
        "restored_per_100": 100 * lost.sum(axis=-1), "hits_per_100": 100 * high.sum(axis=-1),
        "swaps_per_100": 100 * changed.any(axis=-1),
        "replacement_films_per_100": 100 * added.sum(axis=-1),
        "changed_positions_per_100": 100 * changed.sum(axis=-1),
        "first9_changed_per_100": 100 * changed[..., :9].any(axis=-1),
        "added_high_films_per_100": 100 * (added & high).sum(axis=-1),
        "removed_high_films_per_100": 100 * (removed & original_high).sum(axis=-1),
    }


def check_grid(users: np.ndarray, seeds: np.ndarray, saved: dict) -> None:
    if len(np.unique(users)) != len(users) or not np.all(users % 10 == 0):
        raise ValueError("Only distinct tail-0 calibration users are allowed.")
    if not len(seeds) or not np.array_equal(seeds, np.arange(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("Noise seeds must be consecutive.")
    if not (np.array_equal(users, saved["user_ids"]) and np.array_equal(seeds, saved["noise_seeds"])):
        raise ValueError("Archived baseline user/noise grid differs.")


def collect(study: Study, vectors: np.ndarray, epsilon: float, seeds: np.ndarray,
            evidence: dict, history: dict) -> tuple[dict, dict]:
    users = np.array([p.user_id for p in study.dataset.profiles])
    check_grid(users, seeds, evidence)
    check_grid(users, seeds, history)
    rankers = make_rankers(study, vectors)
    top2 = rankers[V3]
    original_affinity = study.affinity["qwen"].copy()
    reference = study.rank(study.dataset.heat)
    movie_ids = np.array([film.movie_id for film in study.dataset.films])
    records: dict[str, list] = {}
    errors = {name: 0. for name in BASELINES}

    def append(key, value):
        records.setdefault(key, []).append(np.asarray(value))

    for index, slate in enumerate(noisy_slates(study, epsilon, len(seeds), int(seeds[0]))):
        ranked = slate.ranked["qwen"]
        fixed = log_popularity(slate.heat)[ranked] + study.affinity["genre"][study.rows, ranked]
        joint = top2.score[study.rows, ranked]
        homes = {"hot_original": slate.ranked["hot"][:, :10], "qwen_original": ranked[:, :10],
                 **{p: r.homepage(ranked) for p, r in rankers.items()}}
        for policy in ALPHAS:
            positions = hybrid_positions(fixed, joint, top2.threshold, policy)
            home = np.take_along_axis(ranked, positions, axis=1)
            if policy != "top10_a3" and not np.array_equal(home[:, :9], ranked[:, :9]):
                raise ValueError("Single-seat method changed the first nine seats.")
            homes[policy] = home
        # All decisions are complete before consulting future ratings or clean-reference lost flags.
        lost = study.lost(reference, slate)
        append("candidate_movie_ids", movie_ids[ranked])
        append("candidate_fixed", fixed)
        append("candidate_joint_top2", joint)
        append("evaluation_candidate_high", study.positive[study.rows, ranked])
        append("evaluation_candidate_lost", lost[study.rows, ranked])
        original_ids = movie_ids[homes["qwen_original"]]
        original_high = study.positive[study.rows, homes["qwen_original"]]
        for policy, home in homes.items():
            ids, high, recovered = movie_ids[home], study.positive[study.rows, home], lost[study.rows, home]
            append(f"{policy}__home_movie_ids", ids)
            append(f"{policy}__home_high", high)
            append(f"{policy}__home_lost", recovered)
            for metric, values in trace_metrics(ids, high, recovered, original_ids, original_high, study.ideal).items():
                append(f"{policy}__{metric}", values)
            if policy in BASELINES:
                archive = history if policy == V3 else evidence
                arm = "hot" if policy == "hot_original" else "qwen"
                for metric, value in record(study, home, slate.ranked[arm][:, :10], lost).items():
                    error = float(np.max(np.abs(value - archive[f"{policy}__{metric}"][index])))
                    if not np.isfinite(error) or error >= 1e-12:
                        raise ValueError(f"Baseline mismatch: epsilon={epsilon:g}, draw={index}, {policy}/{metric}")
                    errors[policy] = max(errors[policy], error)
                    append(f"replay_{policy}__{metric}", value)
        if (index + 1) % 20 == 0 or index + 1 == len(seeds):
            print(f"v4 epsilon={epsilon:g}: {index + 1}/{len(seeds)} releases; baseline error={max(errors.values()):g}", flush=True)
    if not np.array_equal(study.affinity["qwen"], original_affinity):
        raise ValueError("Candidate-generating Qwen representation changed.")
    arrays = {key: np.stack(parts) for key, parts in records.items()}
    arrays.update(user_ids=users, noise_seeds=seeds, joint_q95=top2.threshold,
                  ideal_dcg=study.ideal, history_coherence=history_geometry(study, vectors)[0],
                  confirmation_evaluated=np.array(False), scope=np.array(SCOPE))
    return arrays, errors


def derived_arrays(samples: dict) -> dict:
    values = {f"{p}__{m}": samples[f"{p}__{m}"] for p in POLICIES for m in METRICS}
    for policy in POLICIES:
        for metric in ("ndcg10", "restored_per_100", "hits_per_100"):
            values[f"{policy}__delta_{metric}"] = samples[f"{policy}__{metric}"] - samples[f"hot_original__{metric}"]
    for policy in ALPHAS:
        for baseline in (V1, V3):
            for metric in CONTRAST_METRICS:
                values[f"{policy}_vs_{baseline}__{metric}"] = samples[f"{policy}__{metric}"] - samples[f"{baseline}__{metric}"]
    for metric in CONTRAST_METRICS:
        values[f"top10_a3_vs_seat10_a3__{metric}"] = samples[f"top10_a3__{metric}"] - samples[f"seat10_a3__{metric}"]
    return values


def history_groups(samples: dict) -> dict:
    coherence = samples["history_coherence"]
    limits = SPECIFICATION["history_groups"]
    masks = {"low_Q1_Q2": coherence < limits["low_lt"], "high_Q4_Q5": coherence >= limits["high_ge"]}
    result = {}
    for group, mask in masks.items():
        policies = {}
        for policy in (V1, V3, *ALPHAS):
            policies[policy] = {"recovery_events": int(round(samples[f"{policy}__restored_per_100"][:, mask].sum() / 100)),
                "net_high_hits_vs_hot": int(round((samples[f"{policy}__hits_per_100"][:, mask] - samples["hot_original__hits_per_100"][:, mask]).sum() / 100)),
                "net_high_hits_vs_same_candidates": int(round((samples[f"{policy}__hits_per_100"][:, mask] - samples["qwen_original__hits_per_100"][:, mask]).sum() / 100))}
        result[group] = {"users": int(mask.sum()), "requests": int(mask.sum() * len(samples["noise_seeds"])), "policies": policies}
    return result


def numerical_verdicts(statistics: dict) -> dict:
    result = {}
    for policy in ALPHAS:
        recovery = statistics[policy]["restored_per_100"]["mean"] >= 1.
        quality = statistics[policy]["delta_ndcg10"]["ci_95"][0] >= -.003
        result[policy] = {"recovery_target_met": bool(recovery), "quality_target_met": bool(quality),
                          "joint_target_met": bool(recovery and quality)}
    return result


def summarize(samples: dict, epsilon: float) -> dict:
    statistics = {}
    boot = SPECIFICATION["bootstrap"]
    for key, value in summarize_arrays(derived_arrays(samples), repeats=boot["repeats"], seed=boot["seed"]).items():
        group, metric = key.split("__")
        statistics.setdefault(group, {})[metric] = value
    return {"scope": SCOPE, "confirmation_evaluated": False, "epsilon": epsilon,
            "statistics": statistics, "history_groups": history_groups(samples), "verdicts": numerical_verdicts(statistics)}


def audit_samples(samples: dict, evidence: dict, history: dict, *, production=True) -> dict:
    """Reconstruct decisions and metrics from archived traces, without raw data/model."""
    users, seeds = samples["user_ids"], samples["noise_seeds"]
    check_grid(users, seeds, evidence)
    check_grid(users, seeds, history)
    if production:
        validate_calibration({"confirmation_evaluated": False, "split": "calibration", "protocol": "revised"}, users, seeds)
    if samples["confirmation_evaluated"].item() is not False or samples["scope"].item() != SCOPE:
        raise ValueError("v4 archived scope must be calibration-only.")
    count, maximum = 0, 0.

    def compare(actual, expected, label):
        nonlocal count, maximum
        if np.shape(actual) != np.shape(expected):
            raise ValueError(f"Wrong trace shape: {label}")
        error = float(np.max(np.abs(np.asarray(actual, dtype=float) - np.asarray(expected, dtype=float))))
        if not np.isfinite(error) or error >= 1e-12:
            raise ValueError(f"Archived trace differs: {label}: {error}")
        maximum = max(maximum, error)
        count += np.size(actual)

    candidates = samples["candidate_movie_ids"]
    if candidates.shape != (len(seeds), len(users), 100):
        raise ValueError("Candidate trace has wrong dimensions.")
    compare(samples["qwen_original__home_movie_ids"], candidates[..., :10], "original candidate order")
    compare(samples["history_coherence"], history["history_coherence"], "history coherence")
    for policy in ("qwen_original", V1, V3):
        home = samples[f"{policy}__home_movie_ids"]
        compare(home[..., :9], candidates[..., :9], f"{policy}/baseline first nine")
        compare(home[..., -1], history[f"{policy}__seat10_movie_id"], f"{policy}/baseline seat identity")
        membership = home[..., :, None] == candidates[..., None, :]
        if not np.all(membership.sum(axis=-1) == 1):
            raise ValueError("Baseline homepage is outside the unique candidate pool.")
        positions = membership.argmax(axis=-1)
        for suffix, values in (("home_high", samples["evaluation_candidate_high"]),
                               ("home_lost", samples["evaluation_candidate_lost"])):
            compare(samples[f"{policy}__{suffix}"], np.take_along_axis(values, positions, axis=-1), f"{policy}/{suffix}")
    thresholds = np.broadcast_to(samples["joint_q95"], candidates.shape[:-1])
    for policy in ALPHAS:
        positions = hybrid_positions(samples["candidate_fixed"], samples["candidate_joint_top2"], thresholds, policy)
        for suffix, values in (("home_movie_ids", candidates), ("home_high", samples["evaluation_candidate_high"]),
                               ("home_lost", samples["evaluation_candidate_lost"])):
            compare(samples[f"{policy}__{suffix}"], np.take_along_axis(values, positions, axis=-1), f"{policy}/{suffix}")
    for policy in POLICIES:
        recomputed = trace_metrics(samples[f"{policy}__home_movie_ids"], samples[f"{policy}__home_high"],
            samples[f"{policy}__home_lost"], samples["qwen_original__home_movie_ids"],
            samples["qwen_original__home_high"], samples["ideal_dcg"])
        for metric in METRICS:
            compare(samples[f"{policy}__{metric}"], recomputed[metric], f"{policy}/{metric}")
        if policy in ("seat10_a3", "seat10_a5", "seat10_a7"):
            compare(samples[f"{policy}__home_movie_ids"][..., :9], candidates[..., :9], f"{policy}/first nine")
        if policy in BASELINES:
            saved = history if policy == V3 else evidence
            for metric in FROZEN_METRICS:
                compare(samples[f"replay_{policy}__{metric}"], saved[f"{policy}__{metric}"], f"{policy}/baseline/{metric}")
            for metric in ("ndcg10", "restored_per_100", "hits_per_100"):
                compare(samples[f"{policy}__{metric}"], saved[f"{policy}__{metric}"], f"{policy}/core/{metric}")
        # Conserved high-rating balance, also for multi-seat replacements.
        compare(samples[f"{policy}__hits_per_100"] - samples["qwen_original__hits_per_100"],
                samples[f"{policy}__added_high_films_per_100"] - samples[f"{policy}__removed_high_films_per_100"],
                f"{policy}/high-rating balance")
    return {"elements_recomputed": int(count), "max_absolute_error": maximum}


def summary_markdown(result: dict) -> str:
    lines = ["# v4：先验融合与 top-2 多兴趣语义（技术实验）", "",
             f"`scope: {SCOPE}` · `confirmation_evaluated: false`", "",
             "主配置固定为 seat10_a3。所有 α 与 ε 完整报告，不按结果择优。",
             "cand_pct_fixed = (候选内平均秩 − 1) / 99；单席挑战者须先满足 q95，再比较 hybrid，严格大于原第十席才换。",
             "top10_a3 对全部 100 候选直接取 hybrid 前十，无 q95 筛选；它比较整套重排策略，不能单独归因于锁席。",
             "区间来自 1,500 次用户 × 整次共享噪声交叉配对 bootstrap。净命中与 ΔnDCG 相对 hot_original。", "",
             "## 全部方法与预算", "",
             "| ε | 方法 | 恢复/百次 [95%] | ΔnDCG@10 [95%] | 净命中/百次 [95%] | 首页变更请求/百次 | 换入影片/百次 | 前九席变更请求/百次 |",
             "|---|---|---|---|---|---:|---:|---:|"]
    fmt = lambda s, n: f"{s['mean']:+.{n}f} [{s['ci_95'][0]:+.{n}f}, {s['ci_95'][1]:+.{n}f}]"
    for entry in result["by_epsilon"]:
        for policy in POLICIES:
            s = entry["statistics"][policy]
            lines.append(f"| {entry['epsilon']:g} | {policy} | {fmt(s['restored_per_100'],3)} | {fmt(s['delta_ndcg10'],6)} | "
                         f"{fmt(s['delta_hits_per_100'],3)} | {s['swaps_per_100']['mean']:.3f} | "
                         f"{s['replacement_films_per_100']['mean']:.3f} | {s['first9_changed_per_100']['mean']:.3f} |")
    lines += ["", "首页变更含只改顺序而未换入影片的请求；因此全首页对照另报换入影片数和前九席变更率。", "",
              "## 相对 v1 / v3 的配对差", "", "| ε | 对比 | 恢复差/百次 [95%] | nDCG@10 差 [95%] | 高分命中差/百次 [95%] |",
              "|---|---|---|---|---|"]
    for entry in result["by_epsilon"]:
        comparisons = [f"{p}_vs_{b}" for p in ALPHAS for b in (V1,V3)] + ["top10_a3_vs_seat10_a3"]
        for name in comparisons:
            s = entry["statistics"][name]
            lines.append(f"| {entry['epsilon']:g} | {name} | {fmt(s['restored_per_100'],3)} | {fmt(s['ndcg10'],6)} | {fmt(s['hits_per_100'],3)} |")
    lines += ["", "## 固定历史分组（与 v1/v3 同口径）", "",
              "| ε | 分组 | 用户/请求 | 方法 | 恢复事件 | 净高分命中 vs hot | 净高分命中 vs 同候选原排序 |",
              "|---|---|---|---|---:|---:|---:|"]
    for entry in result["by_epsilon"]:
        for name, group in entry["history_groups"].items():
            for policy, values in group["policies"].items():
                lines.append(f"| {entry['epsilon']:g} | {name} | {group['users']}/{group['requests']} | {policy} | "
                    f"{values['recovery_events']} | {values['net_high_hits_vs_hot']:+d} | {values['net_high_hits_vs_same_candidates']:+d} |")
    lines += ["", "## 预定校准目标判定", "", "恢复均值 ≥ 1/百次，且 ΔnDCG@10 区间下界 ≥ −0.003。", ""]
    for entry in result["by_epsilon"]:
        for policy, verdict in entry["verdicts"].items():
            lines.append(f"- ε={entry['epsilon']:g}, {policy}: 恢复={verdict['recovery_target_met']}, 质量={verdict['quality_target_met']}, 联合={verdict['joint_target_met']}")
    lines += ["", "这是在已经查看过的校准用户上的探索，不是独立确认。α 与预算的多重比较未经校正；以预先固定的主配置为主。",
              "未观测未来高分不代表不喜欢；历史分组是描述性关联，不能解释为因果效果。", ""]
    return "\n".join(lines)


def plot_pareto(result: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {V1: "v1 joint 0.20", V3: "v3 top-2", "seat10_a3": "seat10 α=.3 (primary)",
             "seat10_a5": "seat10 α=.5", "seat10_a7": "seat10 α=.7", "top10_a3": "top10 α=.3"}
    colors = ["#35597A", "#6E4E7C", "#1F5442", "#B66A1E", "#8A8F86", "#B0413E"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "lost-movies-hybrid-v4",
                         "axes.facecolor": "#FBF8F1", "figure.facecolor": "#FBF8F1", "axes.edgecolor": "#C9BFAE"}):
        figure, axes = plt.subplots(1, 3, figsize=(15, 5.8))
        for axis, entry in zip(axes, result["by_epsilon"]):
            for (policy, label), color in zip(names.items(), colors):
                s = entry["statistics"][policy]; x, y = s["restored_per_100"], s["delta_ndcg10"]
                axis.errorbar(x["mean"], y["mean"], xerr=[[x["mean"]-x["ci_95"][0]], [x["ci_95"][1]-x["mean"]]],
                    yerr=[[y["mean"]-y["ci_95"][0]], [y["ci_95"][1]-y["mean"]]],
                    fmt="s" if policy == "top10_a3" else "o", color=color, mfc=color if policy == PRIMARY else "white",
                    ms=6, capsize=3, label=label)
            axis.axvline(1, ls="--", color="#5C645D", lw=.8)
            axis.axhline(-.003, ls="--", color="#5C645D", lw=.8)
            axis.axhline(0, color="#C9BFAE", lw=.8)
            axis.set_title(f"ε = {entry['epsilon']:g}" + (" · primary" if entry['epsilon']==.5 else ""))
            axis.set_xlabel("Recovered high-rated films / 100 requests")
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("ΔnDCG@10 vs noisy popularity / original")
        figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.10), ncol=3, frameon=False)
        figure.suptitle("Hybrid prior + top-2 interests: recovery–quality trade-off", fontsize=15)
        figure.text(.5,.025, f"{SCOPE} · confirmation_evaluated: false\n"
                    "117 users × 100 shared releases; 95% crossed paired bootstrap intervals. Dashed: recovery ≥ 1; quality CI lower bound ≥ −0.003.",
                    ha="center", fontsize=9, color="#5C645D")
        figure.tight_layout(rect=(0,.22,1,.94))
        for suffix in ("png", "pdf", "svg"):
            metadata = {"Title": SCOPE}
            metadata.update({"Subject": "confirmation_evaluated: false", "CreationDate": None, "ModDate": None} if suffix=="pdf"
                            else {"Description": "confirmation_evaluated: false", **({"Date":None} if suffix=="svg" else {})})
            path = output / f"01-hybrid-pareto.{suffix}"
            figure.savefig(path, dpi=200, metadata=metadata)
            if suffix == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        plt.close(figure)


def preflight(root: Path, data_dir: Path, protocol: dict) -> tuple[dict, np.ndarray]:
    if protocol.get("specification") != SPECIFICATION or protocol.get("confirmation_evaluated") is not False or protocol.get("scope") != SCOPE:
        raise ValueError("v4 protocol differs from its frozen calibration specification.")
    verify_hashes(root, protocol["read_only_sha256"])
    verify_hashes(root, protocol["source_sha256"])
    verify_hashes(root, protocol["evidence_sha256"])
    for name in ("results/calibration/evidence/results.json", "results/exploration/seat-history-v3/results.json"):
        meta = json.loads((root / name).read_text())
        if meta.get("confirmation_evaluated") is not False:
            raise ValueError("Confirmation metadata cannot be used for v4.")
    evidence = json.loads((root / "results/calibration/evidence/results.json").read_text())
    if evidence.get("split") != "calibration" or evidence.get("protocol") != "revised":
        raise ValueError("Only revised calibration evidence is permitted.")
    verify_hashes(data_dir, protocol["input_sha256"])
    vector = data_dir / "embeddings" / protocol["vector_file"]
    verify_hashes(vector.parent, {vector.name: protocol["vector_file_sha256"]})
    vectors = np.load(vector, allow_pickle=False)
    if sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest() != protocol["semantic_vectors_sha256"]:
        raise ValueError("Frozen Qwen array differs. Re-encoding is forbidden.")
    return evidence, vectors


def run(root: Path, data_dir: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("v4 refuses to overwrite an existing run directory.")
    protocol_path = root / "protocols/seat-hybrid-v4.json"
    protocol = json.loads(protocol_path.read_text())
    evidence_meta, vectors = preflight(root, data_dir, protocol)
    frozen_paths = ["protocols/seat-hybrid-v4.json", "src/lost_movies/seat_hybrid_v4.py", "tests/test_seat_v4.py"]
    for name in frozen_paths:
        committed = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=root)
        if committed != (root / name).read_bytes():
            raise ValueError(f"Commit frozen code/tests/protocol before running: {name}")
    dataset = load_dataset(data_dir / "ml-1m.zip", date.fromisoformat(SPECIFICATION["cutoff"]), "calibration", protocol="revised")
    users = np.array([p.user_id for p in dataset.profiles]); seeds = np.array(SPECIFICATION["noise_seeds"])
    validate_calibration(evidence_meta, users, seeds)
    if sha256(users.tobytes()).hexdigest() != protocol["user_ids_sha256"]:
        raise ValueError("Calibration user order differs from the frozen baseline.")
    if len(vectors) != len(dataset.films):
        raise ValueError("Frozen vector/catalog length differs.")
    plots = load_plots(dataset.films, data_dir / "MovieSummaries.tar.gz")
    study = Study(dataset, {"genre": genre_vectors(dataset.films),
        "tfidf": lexical_vectors(movie_documents(dataset.films, plots)), "qwen": vectors}, ["tfidf", "qwen"])
    output.mkdir(parents=True, exist_ok=False)
    execution = subprocess.check_output(["git","rev-parse","HEAD"], cwd=root,text=True).strip()
    status = {"scope":SCOPE,"confirmation_evaluated":False,"status":"started","protocol_sha256":digest(protocol_path),
              "freeze_commit":subprocess.check_output(["git","log","-1","--format=%H","--",*frozen_paths],cwd=root,text=True).strip(),
              "execution_commit":execution,"started_utc":datetime.now(timezone.utc).isoformat()}
    write_json(output / "run-status.json", status)
    result = {"scope":SCOPE,"confirmation_evaluated":False,"specification":SPECIFICATION,"protocol_sha256":digest(protocol_path),
              "freeze_commit":status["freeze_commit"],"by_epsilon":[],"baseline_max_absolute_error":{},"trace_audit":{}}
    for epsilon in SPECIFICATION["epsilons"]:
        name=f"samples-epsilon-{epsilon:g}.npz"
        with np.load(root / "results/calibration/evidence" / name, allow_pickle=False) as file: evidence=dict(file)
        with np.load(root / "results/exploration/seat-history-v3" / name, allow_pickle=False) as file: history=dict(file)
        samples, errors = collect(study,vectors,epsilon,seeds,evidence,history)
        result["baseline_max_absolute_error"][str(epsilon)] = errors
        result["trace_audit"][str(epsilon)] = audit_samples(samples,evidence,history)
        np.savez_compressed(output / name, **samples)
        result["by_epsilon"].append(summarize(samples,epsilon))
    write_json(output / "results.json",result)
    (output / "summary.md").write_text(summary_markdown(result),encoding="utf-8")
    plot_pareto(result,output)
    status.update(status="complete",results_sha256=digest(output / "results.json"),completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "run-status.json",status)
    write_json(output / "manifest.json", {
        "scope":SCOPE,"confirmation_evaluated":False,"protocol_sha256":digest(protocol_path),
        **{key:protocol[key] for key in ("source_sha256","read_only_sha256","evidence_sha256","input_sha256","vector_file","vector_file_sha256","semantic_vectors_sha256")},
        "runtime_packages":{name:version(name) for name in ("numpy","scipy","scikit-learn","matplotlib")},
        "output_sha256":{p.name:digest(p) for p in sorted(output.iterdir())},
    })
    print(f"Saved one fixed v4 run to {output}",flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("data"))
    parser.add_argument("--output-dir",type=Path,default=Path("results/exploration/seat-hybrid-v4"))
    args=parser.parse_args(argv)
    run(Path(__file__).resolve().parents[2],args.data_dir,args.output_dir)


if __name__ == "__main__":
    main()

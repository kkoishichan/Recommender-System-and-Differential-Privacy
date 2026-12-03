"""Pre-registered veto gates for the slot-10 swap (calibration v2 exploration).

A gate may only cancel a swap made by the saved joint-0.20 rule; it never chooses another
challenger, never touches the first nine seats and never changes candidates. Each request's
outcome is therefore exact from saved arrays: keep the swap -> ``qwen_joint20``; cancel it ->
``qwen_original`` (same Qwen candidates, original ranking). Pure popularity is used only as the
common reference for Delta nDCG@10.

Decisions read only ``features.csv`` (pre-recommendation features). The evaluator reads the
saved outcome arrays separately. Gates and their parameters below were written down before any
gate result existed; they are not tuned in this module.

    python -m lost_movies.seat_gate_v2 --features results/exploration/seat-audit-v2/features.csv
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path

import numpy as np

from .evidence import summarize_arrays


FORMAT_VERSION = 1
# --- Pre-registered on 2026-11-28, before features.csv or any gate outcome was available. ---
PREREGISTRATION = {
    "registered_before_results": True,
    "base_policy": "qwen_joint20 (Qwen candidates, joint percentile challenger, margin 0.20)",
    "cancel_fallback": "qwen_original (same candidates, original ranking)",
    "gates": {
        "G1_incumbent_lead": {
            "hypothesis": "The joint text score ignores the incumbent's popularity/genre prior (root cause 1).",
            "rule": "cancel the swap if fixed_ranker_gap > ln 2 (incumbent leads on log1p(heat)+genre by "
                    "more than doubling the heat term)",
            "parameter": log(2),
        },
        "G2_near_boundary": {
            "hypothesis": "Films lost to Laplace noise sit just below the cut; deep-tail challengers are "
                          "rarely lost films (root cause 2).",
            "rule": "cancel the swap unless challenger_noisy_heat_rank <= 300 on the published noisy heat",
            "parameter": 300,
        },
        "G3_confident_incumbent": {
            "hypothesis": "An incumbent that already matches the user's text profile well is costly to "
                          "displace (root cause 1, text side).",
            "rule": "cancel the swap if incumbent_joint >= 0.70",
            "parameter": 0.70,
        },
    },
    "targets": {"restored_per_100_at_least": 1.0, "delta_ndcg10_ci_low_at_least": -0.003},
    "primary_epsilon": 0.5,
    "bootstrap": "crossed user x whole-noise-release paired resampling, 1500 repeats, seed 33893",
    "forbidden": "No threshold sweep, no confirmation users, no future labels or noise-free heat in decisions.",
}
GATES = tuple(PREREGISTRATION["gates"])
METRICS = ("ndcg10", "restored_per_100", "hits_per_100", "swaps_per_100",
           "gained_hit_per_100", "lost_hit_per_100", "both_high_per_100", "neither_high_per_100")


def decide(features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return keep-swap masks per gate. Uses pre-recommendation features only."""
    gates = PREREGISTRATION["gates"]
    base = features["base_swap"].astype(bool)
    return {
        "G1_incumbent_lead": base & ~(features["fixed_ranker_gap"] > gates["G1_incumbent_lead"]["parameter"]),
        "G2_near_boundary": base & (features["challenger_noisy_heat_rank"] <= gates["G2_near_boundary"]["parameter"]),
        "G3_confident_incumbent": base & ~(features["incumbent_joint"] >= gates["G3_confident_incumbent"]["parameter"]),
    }


def align(features: dict[str, np.ndarray], epsilon: float, saved: dict[str, np.ndarray]) -> np.ndarray:
    """Map the feature rows of one epsilon onto the saved (draw, user) grid; strict 1-to-1 keys."""
    mask = features["epsilon"] == epsilon
    seeds, users = saved["noise_seeds"], saved["user_ids"]
    seed_index = {int(seed): i for i, seed in enumerate(seeds)}
    user_index = {int(user): j for j, user in enumerate(users)}
    position = np.full((len(seeds), len(users)), -1)
    for row in np.flatnonzero(mask):
        seed, user = int(features["noise_seed"][row]), int(features["user_id"][row])
        if seed not in seed_index or user not in user_index:
            raise ValueError(f"Feature key ({epsilon:g}, {seed}, {user}) is not in the saved arrays.")
        cell = seed_index[seed], user_index[user]
        if position[cell] != -1:
            raise ValueError(f"Duplicate feature key ({epsilon:g}, {seed}, {user}).")
        position[cell] = row
    if (position < 0).any():
        raise ValueError(f"Feature rows for epsilon={epsilon:g} do not cover every saved user and noise seed.")
    return position


def gated_outcomes(keep: np.ndarray, saved: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Exact outcome of cancelling some of the saved joint-0.20 swaps."""
    return {metric: np.where(keep, saved[f"qwen_joint20__{metric}"], saved[f"qwen_original__{metric}"])
            for metric in METRICS}


def evaluate_epsilon(
    features: dict[str, np.ndarray], epsilon: float, saved: dict[str, np.ndarray],
    agreement: dict[str, np.ndarray] | None = None, *, repeats: int = 1500,
) -> tuple[dict, dict[str, np.ndarray]]:
    position = align(features, epsilon, saved)
    base_swap = features["base_swap"][position].astype(bool)
    if not np.array_equal(base_swap, saved["qwen_joint20__swaps_per_100"] > 0):
        raise ValueError("base_swap in features.csv disagrees with the saved joint-0.20 swaps.")
    if np.any(saved["qwen_original__swaps_per_100"]):
        raise ValueError("The cancel fallback must contain no swaps.")
    keeps = {name: mask[position] for name, mask in decide(features).items()}
    policies = {"no_swap": saved_policy(saved, "qwen_original"), "joint20": saved_policy(saved, "qwen_joint20")}
    if agreement is not None:
        if not (np.array_equal(agreement["user_ids"], saved["user_ids"])
                and np.array_equal(agreement["noise_seeds"], saved["noise_seeds"])):
            raise ValueError("Agreement arrays are not aligned with the evidence arrays.")
        policies["agreement20"] = {metric: agreement[f"agreement20__{metric}"] for metric in METRICS}
    for name, keep in keeps.items():
        policies[name] = gated_outcomes(keep, saved)
    arrays = {}
    for policy, values in policies.items():
        for metric in METRICS:
            arrays[f"{policy}__{metric}"] = values[metric]
        for metric in ("ndcg10", "hits_per_100", "restored_per_100"):
            arrays[f"{policy}__delta_{metric}"] = values[metric] - saved[f"hot_original__{metric}"]
    for name, keep in keeps.items():
        blocked = base_swap & ~keep
        for metric in ("ndcg10", "restored_per_100", "hits_per_100", "swaps_per_100"):
            arrays[f"{name}_vs_joint20__{metric}"] = policies[name][metric] - policies["joint20"][metric]
        arrays[f"{name}_blocked__swaps_per_100"] = 100 * blocked
        arrays[f"{name}_blocked__recovery_per_100"] = blocked * saved["qwen_joint20__restored_per_100"] - (
            blocked * saved["qwen_original__restored_per_100"])
        arrays[f"{name}_blocked__observed_gain_per_100"] = blocked * saved["qwen_joint20__gained_hit_per_100"]
        arrays[f"{name}_blocked__observed_loss_per_100"] = blocked * saved["qwen_joint20__lost_hit_per_100"]
    statistics = {}
    for key, stat in summarize_arrays(arrays, repeats=repeats).items():
        group, metric = key.split("__")
        statistics.setdefault(group, {})[metric] = stat
    targets = PREREGISTRATION["targets"]
    verdicts = {}
    for policy in policies:
        restored = statistics[policy]["restored_per_100"]["mean"]
        low = statistics[policy]["delta_ndcg10"]["ci_95"][0]
        verdicts[policy] = {
            "recovery_target_met": restored >= targets["restored_per_100_at_least"],
            "quality_target_met": low >= targets["delta_ndcg10_ci_low_at_least"],
        }
        verdicts[policy]["joint_target_met"] = all(verdicts[policy].values())
    entry = {"epsilon": epsilon, "users": int(len(saved["user_ids"])), "draws": int(len(saved["noise_seeds"])),
             "statistics": statistics, "verdicts": verdicts}
    return entry, keeps


def saved_policy(saved: dict[str, np.ndarray], name: str) -> dict[str, np.ndarray]:
    return {metric: saved[f"{name}__{metric}"] for metric in METRICS}


def plot_tradeoff(results: dict, stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"no_swap": "#8A8F86", "joint20": "#35597A", "agreement20": "#6E4E7C",
              "G1_incumbent_lead": "#1F5442", "G2_near_boundary": "#B66A1E", "G3_confident_incumbent": "#B0413E"}
    labels = {"no_swap": "No swap", "joint20": "Joint 0.20 (v1)", "agreement20": "Agreement gate",
              "G1_incumbent_lead": "G1 incumbent lead", "G2_near_boundary": "G2 near boundary",
              "G3_confident_incumbent": "G3 confident incumbent"}
    targets = PREREGISTRATION["targets"]
    entries = results["by_epsilon"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.facecolor": "#FBF8F1",
                         "figure.facecolor": "#FBF8F1", "axes.edgecolor": "#C9BFAE"}):
        figure, axes = plt.subplots(1, len(entries), figsize=(4.6 * len(entries), 4.2), squeeze=False)
        for axis, entry in zip(axes[0], entries):
            for policy, stat in ((p, entry["statistics"][p]) for p in colors if p in entry["statistics"]):
                x, y = stat["restored_per_100"], stat["delta_ndcg10"]
                axis.errorbar(x["mean"], y["mean"],
                              xerr=[[x["mean"] - x["ci_95"][0]], [x["ci_95"][1] - x["mean"]]],
                              yerr=[[y["mean"] - y["ci_95"][0]], [y["ci_95"][1] - y["mean"]]],
                              fmt="o", mfc="white", color=colors[policy], capsize=3, label=labels[policy])
            axis.axvline(targets["restored_per_100_at_least"], color="#1E2822", lw=.8, ls="--")
            axis.axhline(targets["delta_ndcg10_ci_low_at_least"], color="#1E2822", lw=.8, ls="--")
            axis.axhline(0, color="#C9BFAE", lw=.8)
            axis.set_title(f"ε = {entry['epsilon']:g}" + (" (primary)" if entry["epsilon"] == .5 else ""))
            axis.set_xlabel("Lost high-rated films restored to the homepage / 100 requests")
            axis.spines[["top", "right"]].set_visible(False)
        axes[0][0].set_ylabel("ΔnDCG@10 vs popularity / original (95% paired CI)")
        axes[0][0].legend(fontsize=8, frameon=False, loc="lower left")
        figure.suptitle("Calibration v2 exploration · pre-registered veto gates (dashed: project targets)",
                        fontsize=10.5)
        figure.tight_layout()
        for suffix in (".png", ".pdf", ".svg"):
            figure.savefig(stem.with_suffix(suffix), dpi=200, bbox_inches="tight",
                           metadata={"Date": None} if suffix in (".pdf", ".svg") else None)
        plt.close(figure)


def summary_markdown(results: dict) -> str:
    lines = ["# 第十席否决门控 v2（校准探索）", "",
             "规则在结果出现前写定（见 `results.json` 的 `preregistration`）。只允许取消 v1 联合门槛 0.20 的换位，"
             "取消时回退到同候选原排序。下表相对加噪纯热度原排序；区间为用户 × 整次噪声交叉配对重采样。", ""]
    for entry in results["by_epsilon"]:
        lines += [f"## ε = {entry['epsilon']:g}", "",
                  "| 规则 | 恢复/百次 [95%] | ΔnDCG@10 [95%] | 净命中/百次 | 换位/百次 | 联合目标 |",
                  "| --- | --- | --- | ---: | ---: | --- |"]
        for policy, stat in entry["statistics"].items():
            if policy not in entry["verdicts"]:
                continue
            r, d = stat["restored_per_100"], stat["delta_ndcg10"]
            lines.append(
                f"| {policy} | {r['mean']:.3f} [{r['ci_95'][0]:.3f}, {r['ci_95'][1]:.3f}] | "
                f"{d['mean']:+.6f} [{d['ci_95'][0]:+.6f}, {d['ci_95'][1]:+.6f}] | "
                f"{stat['delta_hits_per_100']['mean']:+.3f} | {stat['swaps_per_100']['mean']:.2f} | "
                f"{'达到' if entry['verdicts'][policy]['joint_target_met'] else '未达到'} |")
        lines.append("")
    lines += ["校准集上达到目标不等于通过独立验证；确认集已在 v1 使用，不能用于挑选 v2 门控。", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from .seat_audit_v2 import read_csv

    parser = argparse.ArgumentParser(description="Evaluate the pre-registered slot-10 veto gates (calibration v2).")
    parser.add_argument("--features", type=Path, default=Path("results/exploration/seat-audit-v2/features.csv"))
    parser.add_argument("--evidence-dir", type=Path, default=Path("results/calibration/evidence"))
    parser.add_argument("--agreement-dir", type=Path, default=Path("results/calibration/agreement"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/exploration/seat-gate-v2"))
    args = parser.parse_args(argv)
    if not args.features.is_file():
        parser.error(f"{args.features} is missing. Run python -m lost_movies.seat_audit_v2 first.")
    features = read_csv(args.features)
    results = {"format_version": FORMAT_VERSION, "confirmation_evaluated": False,
               "scope": "Calibration v2 exploration on previously inspected users and noise seeds.",
               "preregistration": PREREGISTRATION,
               "preregistration_sha256": sha256(json.dumps(PREREGISTRATION, sort_keys=True).encode()).hexdigest(),
               "features_sha256": sha256(args.features.read_bytes()).hexdigest(), "by_epsilon": []}
    decisions = []
    for epsilon in sorted(np.unique(features["epsilon"]).tolist()):
        with np.load(args.evidence_dir / f"samples-epsilon-{epsilon:g}.npz", allow_pickle=False) as archive:
            saved = {name: archive[name] for name in archive.files}
        agreement = None
        agreement_path = args.agreement_dir / f"samples-epsilon-{epsilon:g}.npz"
        if agreement_path.is_file():
            with np.load(agreement_path, allow_pickle=False) as archive:
                agreement = {name: archive[name] for name in archive.files}
        entry, keeps = evaluate_epsilon(features, epsilon, saved, agreement)
        results["by_epsilon"].append(entry)
        users, seeds = np.meshgrid(saved["user_ids"], saved["noise_seeds"])
        decisions.append(np.column_stack([np.full(users.size, epsilon), seeds.ravel(), users.ravel(),
                                          (saved["qwen_joint20__swaps_per_100"] > 0).ravel(),
                                          *(keeps[name].ravel() for name in GATES)]))
        print(f"Evaluated gates at epsilon={epsilon:g}", flush=True)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    header = "epsilon,noise_seed,user_id,base_swap," + ",".join(f"keep_{name}" for name in GATES)
    rows = np.concatenate(decisions)
    with (output / "decisions.csv").open("w", encoding="utf-8") as handle:
        handle.write(header + "\n")
        for row in rows:
            handle.write(f"{row[0]:g},{int(row[1])},{int(row[2])}," + ",".join(str(int(v)) for v in row[3:]) + "\n")
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (output / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
    plot_tradeoff(results, output / "01-gate-tradeoff")
    print(f"Saved gate results in {output}")


if __name__ == "__main__":
    main()

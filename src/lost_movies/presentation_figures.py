"""Presentation-only copies of plotting functions; frozen experiment sources stay unchanged."""

from pathlib import Path

import numpy as np

from . import figure_style

from .seat_audit_v2 import DIAGNOSTIC_FEATURES, OUTCOMES

from .seat_gate_v2 import PREREGISTRATION



def plot_diagnostics(report: dict, path_stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = next(entry for entry in report["by_epsilon"] if entry["epsilon"] == .5)
    colors = {"gained": "#1F6E4A", "lost": "#C1121F", "both": "#7FA7CC", "neither": "#B9B6AC"}
    labels = {"gained": "Only challenger rated high", "lost": "Only incumbent rated high",
              "both": "Both rated high", "neither": "Neither observed high"}
    titles = {"fixed_ranker_gap": "Incumbent lead on original ranker", "challenger_noisy_heat_rank":
              "Challenger rank on published noisy heat", "incumbent_joint": "Incumbent joint text percentile",
              "history_coherence": "History coherence (Qwen cosine)"}
    with plt.rc_context({"font.family": figure_style.family(), "font.size": 9, "axes.facecolor": "#F3EAD6",
                         "figure.facecolor": "#F3EAD6", "axes.edgecolor": "#B9B6AC"}):
        figure, axes = plt.subplots(1, len(DIAGNOSTIC_FEATURES), figsize=(14, 3.8), sharey=True)
        for axis, feature in zip(axes, DIAGNOSTIC_FEATURES):
            bins = primary["features"][feature]
            bottom = np.zeros(len(bins))
            for name in OUTCOMES:
                share = np.array([b[name] / b["swaps"] if b["swaps"] else 0 for b in bins])
                axis.bar(range(len(bins)), share, bottom=bottom, color=colors[name], label=labels[name], width=.72)
                bottom += share
            axis.set_xticks(range(len(bins)), [f"Q{i + 1}\nn={b['swaps']}\nu={b['users']}" for i, b in enumerate(bins)])
            axis.set_title(titles[feature], fontsize=9.5)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Share of actual swaps (ε = 0.5)")
        axes[0].legend(loc="upper center", bbox_to_anchor=(2.3, -0.32), ncol=4, frameon=False)
        figure.suptitle("Outcome of each slot-10 swap, by feature quintile", fontsize=10.5)
        figure.subplots_adjust(left=.05, right=.99, top=.84, bottom=.3, wspace=.12)
        for suffix in (".png", ".pdf", ".svg"):
            figure.savefig(path_stem.with_suffix(suffix), dpi=200, bbox_inches="tight",
                           metadata={"Date": None} if suffix in (".pdf", ".svg") else None)
        plt.close(figure)



def plot_tradeoff(results: dict, stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"no_swap": "#9A978E", "joint20": "#0B4F8A", "agreement20": "#55554F",
              "G1_incumbent_lead": "#1F6E4A", "G2_near_boundary": "#7FA7CC", "G3_confident_incumbent": "#C1121F"}
    labels = {"no_swap": "No swap", "joint20": "Joint 0.20 (v1)", "agreement20": "Agreement gate",
              "G1_incumbent_lead": "G1 incumbent lead", "G2_near_boundary": "G2 near boundary",
              "G3_confident_incumbent": "G3 confident incumbent"}
    targets = PREREGISTRATION["targets"]
    entries = results["by_epsilon"]
    with plt.rc_context({"font.family": figure_style.family(), "font.size": 9, "axes.facecolor": "#F3EAD6",
                         "figure.facecolor": "#F3EAD6", "axes.edgecolor": "#B9B6AC"}):
        figure, axes = plt.subplots(1, len(entries), figsize=(4.6 * len(entries), 4.2), squeeze=False)
        for axis, entry in zip(axes[0], entries):
            for policy, stat in ((p, entry["statistics"][p]) for p in colors if p in entry["statistics"]):
                x, y = stat["restored_per_100"], stat["delta_ndcg10"]
                axis.errorbar(x["mean"], y["mean"],
                              xerr=[[x["mean"] - x["ci_95"][0]], [x["ci_95"][1] - x["mean"]]],
                              yerr=[[y["mean"] - y["ci_95"][0]], [y["ci_95"][1] - y["mean"]]],
                              fmt="o", mfc="white", color=colors[policy], capsize=3, label=labels[policy])
            axis.axvline(targets["restored_per_100_at_least"], color="#111111", lw=.8, ls="--")
            axis.axhline(targets["delta_ndcg10_ci_low_at_least"], color="#111111", lw=.8, ls="--")
            axis.axhline(0, color="#B9B6AC", lw=.8)
            axis.set_title(f"ε = {entry['epsilon']:g}" + (" (primary)" if entry["epsilon"] == .5 else ""))
            axis.set_xlabel("Lost high-rated films restored to the homepage / 100 requests")
            axis.spines[["top", "right"]].set_visible(False)
        axes[0][0].set_ylabel("ΔnDCG@10 vs popularity / original (95% paired CI)")
        axes[0][0].legend(fontsize=8, frameon=False, loc="lower left")
        figure.suptitle("Veto gates on the slot-10 swap (dashed lines: project targets)",
                        fontsize=10.5)
        figure.tight_layout()
        for suffix in (".png", ".pdf", ".svg"):
            figure.savefig(stem.with_suffix(suffix), dpi=200, bbox_inches="tight",
                           metadata={"Date": None} if suffix in (".pdf", ".svg") else None)
        plt.close(figure)



def plot_history(result: dict, directory: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"qwen_joint20": "v1: mean history", "qwen_top2_joint20": "v3: top-2 history"}
    colors = {"qwen_joint20": "#0B4F8A", "qwen_top2_joint20": "#1F6E4A"}
    with plt.rc_context({"font.family": figure_style.family(), "font.size": 10, "svg.hashsalt": "lost-movies-history-v3",
                         "axes.facecolor": "#F3EAD6", "figure.facecolor": "#F3EAD6", "axes.edgecolor": "#B9B6AC"}):
        figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), sharey=True)
        for axis, entry in zip(axes, result["by_epsilon"]):
            for policy, label in labels.items():
                stat = entry["statistics"][policy]
                x, y = stat["restored_per_100"], stat["delta_ndcg10"]
                axis.errorbar(x["mean"], y["mean"],
                              xerr=[[x["mean"] - x["ci_95"][0]], [x["ci_95"][1] - x["mean"]]],
                              yerr=[[y["mean"] - y["ci_95"][0]], [y["ci_95"][1] - y["mean"]]],
                              color=colors[policy], fmt="o", mfc="white", ms=7, capsize=4, label=label)
            axis.axvline(1, color="#111111", ls="--", lw=.8)
            axis.axhline(-.003, color="#111111", ls="--", lw=.8)
            axis.axhline(0, color="#B9B6AC", lw=.8)
            axis.set_title(f"ε = {entry['epsilon']:g}" + ("  ·  primary" if entry["epsilon"] == .5 else ""))
            axis.set_xlim(-.1, 2.05)
            axis.set_xlabel("Recovered high-rated films / 100 requests")
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("ΔnDCG@10 vs popularity / original")
        axes[0].legend(loc="lower left", frameon=False, fontsize=9)
        figure.suptitle("One change: how five past films represent a user's interests", fontsize=14, y=.98)
        if figure_style.FOOTNOTES:
          figure.text(.5, .028, "Calibration v3 post-v2 exploration · confirmation_evaluated: false · 117 users × 100 releases\n"
                    "95% crossed paired intervals. v3−v1 quality/recovery intervals include zero at all ε.\n"
                    "Dashed targets: recovery mean ≥ 1; quality CI lower bound ≥ −0.003.",
                    ha="center", fontsize=9, color="#6A6A66")
        figure.tight_layout(rect=(0, .12, 1, .93))
        for suffix in ("png", "pdf", "svg"):
            metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {"Date": None} if suffix == "svg" else None
            figure.savefig(directory / f"01-history-tradeoff.{suffix}", dpi=200, metadata=metadata)
        plt.close(figure)



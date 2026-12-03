"""Descriptive user outcomes from saved calibration arrays; no new recommendations."""

from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from . import figure_style


TOLERANCE = 1e-12
POLICY = "qwen_joint20"
BASELINE = "hot_original"
PAPER_BG = "#F3EAD6"
INK = "#111111"
MUTED = "#6A6A66"
GRID = "#E8E6DC"
FOREST = "#1F6E4A"
CRIMSON = "#C1121F"
AMBER = "#7FA7CC"


def quality_counts(delta: np.ndarray) -> dict[str, int]:
    return {
        "higher": int((delta > TOLERANCE).sum()),
        "lower": int((delta < -TOLERANCE).sum()),
        "unchanged": int((np.abs(delta) <= TOLERANCE).sum()),
    }


def analyze_users(samples: dict[str, np.ndarray], epsilon: float) -> dict:
    users = np.asarray(samples["user_ids"])
    seeds = np.asarray(samples["noise_seeds"])
    shape = (len(seeds), len(users))
    if not all(shape) or len(np.unique(users)) != len(users) or len(np.unique(seeds)) != len(seeds):
        raise ValueError("Expected nonempty, unique users and noise seeds.")
    needed = [f"{POLICY}__{metric}" for metric in (
        "ndcg10", "restored_per_100", "hits_per_100", "swaps_per_100",
        "gained_hit_per_100", "lost_hit_per_100",
    )] + [f"{arm}__{metric}" for arm in (BASELINE, "qwen_original") for metric in ("ndcg10", "hits_per_100")]
    for name in needed:
        if samples[name].shape != shape or not np.isfinite(samples[name]).all():
            raise ValueError(f"Invalid shape or values for {name}; expected noise x user = {shape}.")
    recovery_samples = samples[f"{POLICY}__restored_per_100"]
    delta_samples = samples[f"{POLICY}__ndcg10"] - samples[f"{BASELINE}__ndcg10"]
    rerank_delta = samples[f"{POLICY}__ndcg10"] - samples["qwen_original__ndcg10"]
    delta = delta_samples.mean(axis=0)
    recovery = recovery_samples.mean(axis=0)
    has_recovery = (recovery_samples > 0).any(axis=0)
    totals = recovery_samples.sum(axis=0) / 100
    events = totals.sum()
    metrics = {
        "restored_per_100": recovery,
        "delta_ndcg10": delta,
        "rerank_delta_ndcg10": rerank_delta.mean(axis=0),
        "delta_hits_per_100": (samples[f"{POLICY}__hits_per_100"] - samples[f"{BASELINE}__hits_per_100"]).mean(axis=0),
        "swaps_per_100": samples[f"{POLICY}__swaps_per_100"].mean(axis=0),
        "gained_hit_per_100": samples[f"{POLICY}__gained_hit_per_100"].mean(axis=0),
        "lost_hit_per_100": samples[f"{POLICY}__lost_hit_per_100"].mean(axis=0),
    }
    return {
        "epsilon": float(epsilon), "users": len(users), "draws": len(seeds),
        "quality_counts": quality_counts(delta),
        "rerank_quality_counts": quality_counts(rerank_delta.mean(axis=0)),
        "recovery_users": int(has_recovery.sum()),
        "recovery_events": int(round(events)),
        "quality_with_recovery": quality_counts(delta[has_recovery]),
        "quality_without_recovery": quality_counts(delta[~has_recovery]),
        "top_three_recovery_event_share": float(np.sort(totals)[-3:].sum() / events) if events else 0.0,
        "median_delta_ndcg10": float(np.median(delta)),
        "pooled_means": {name: float(values.mean()) for name, values in metrics.items()},
        "per_user": [
            {"user_id": int(user), "recovery_events": int(round(totals[index])),
             **{name: float(values[index]) for name, values in metrics.items()}}
            for index, user in enumerate(users)
        ],
    }


def build_user_audit(evidence_dir: Path) -> dict:
    source = evidence_dir / "results.json"
    evidence = json.loads(source.read_text(encoding="utf-8"))
    if evidence["confirmation_evaluated"] or evidence["split"] != "calibration":
        raise ValueError("This descriptive audit expects the saved calibration run.")
    entries, hashes = [], {"results.json": sha256(source.read_bytes()).hexdigest()}
    reference_users = None
    for entry in evidence["by_epsilon"]:
        epsilon = entry["epsilon"]
        path = evidence_dir / f"samples-epsilon-{epsilon:g}.npz"
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            samples = {name: archive[name] for name in archive.files}
        if not np.array_equal(samples["noise_seeds"], evidence["noise_seeds"]):
            raise ValueError(f"Noise seeds do not match results.json for epsilon {epsilon}.")
        if reference_users is not None and not np.array_equal(samples["user_ids"], reference_users):
            raise ValueError("User order differs between epsilon files.")
        reference_users = samples["user_ids"]
        if not np.all(reference_users % 10 == evidence["evaluation_user_tail"]):
            raise ValueError("Unexpected user split in the saved arrays.")
        audit = analyze_users(samples, epsilon)
        if (audit["users"], audit["draws"]) != (evidence["evaluation_users"], evidence["draws"]):
            raise ValueError("Array dimensions disagree with results.json.")
        expected = entry["blocks"]["all"]["statistics"][POLICY]
        for metric in ("restored_per_100", "delta_ndcg10", "delta_hits_per_100", "swaps_per_100"):
            if not np.isclose(audit["pooled_means"][metric], expected[metric]["mean"], rtol=0, atol=TOLERANCE):
                raise ValueError(f"Saved point estimate disagrees for {metric} at epsilon {epsilon}.")
        entries.append(audit)
    return {
        "format_version": 1, "analysis": "descriptive_user_outcomes", "confirmation_evaluated": False,
        "policy": POLICY, "baseline": BASELINE, "same_candidate_baseline": "qwen_original",
        "quality_sign_tolerance": TOLERANCE,
        "interpretation": (
            "Signs classify each user's mean observed offline quality across shared noise draws; "
            "they are not significance tests or causal welfare estimates. Recovery groups are outcome-defined. "
            "A movie without an observed future high rating is unknown, not disliked."
        ),
        "source_sha256": hashes,
        "analysis_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "by_epsilon": entries,
    }


def plot_user_audit(bundle: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = next(entry for entry in bundle["by_epsilon"] if entry["epsilon"] == .5)
    rows = sorted(primary["per_user"], key=lambda row: (row["delta_ndcg10"], row["user_id"]))
    delta = np.array([row["delta_ndcg10"] for row in rows])
    recovery = np.array([row["recovery_events"] > 0 for row in rows])
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": figure_style.family(), "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": "#B9B6AC", "axes.facecolor": PAPER_BG, "figure.facecolor": PAPER_BG,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .9,
        "grid.color": GRID, "grid.alpha": .75, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "lost-movies-user-audit",
    }):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.95), gridspec_kw={"width_ratios": [1.28, 1]})
        x = np.arange(1, len(rows) + 1)
        axes[0].vlines(x, 0, delta, color="#DAD7CE", linewidth=.9, zorder=1)
        axes[0].scatter(x[~recovery], delta[~recovery], color="#8A8880", s=16, alpha=.85, label="No recovery event (101 users)", zorder=2)
        axes[0].scatter(
            x[recovery], delta[recovery], facecolors=PAPER_BG, edgecolors=AMBER,
            s=44, linewidth=1.8, label="At least one recovery (16 users)", zorder=4,
        )
        axes[0].axhline(0, color=INK, linewidth=.95, zorder=3)
        axes[0].set_title("(a) Per-user mean ranking shift across 100 draws", loc="left", pad=10)
        axes[0].set(
            xlabel="117 calibration users (sorted by mean quality change)",
            ylabel=r"Mean $\Delta$ nDCG@10 vs. noisy popularity", xlim=(0, len(rows) + 2),
        )
        axes[0].legend(fontsize=8.3, frameon=False, loc="upper left")
        axes[0].grid(axis="y")

        groups = (primary["quality_with_recovery"], primary["quality_without_recovery"])
        left = np.zeros(2)
        for key, label, color in (
            ("higher", "Higher mean quality", FOREST),
            ("lower", "Lower mean quality", CRIMSON),
            ("unchanged", "Unchanged", "#CFCCC3"),
        ):
            counts = np.array([group[key] for group in groups])
            axes[1].barh([0, 1], counts, left=left, height=.42, color=color, alpha=.82, edgecolor=PAPER_BG, linewidth=1.2, label=label)
            for y, value in enumerate(counts):
                if value >= 4:
                    axes[1].text(
                        left[y] + value / 2, y, str(value), ha="center", va="center",
                        fontsize=9, fontweight="bold", color="white" if key != "unchanged" else INK,
                    )
            left += counts
        axes[1].set_title("(b) Recovery coexists with swap cost", loc="left", pad=10)
        axes[1].set(
            xlabel="Number of calibration users",
            yticks=[0, 1], yticklabels=["Users with\nrecovery (16)", "Users without\nrecovery (101)"], ylim=(1.6, -.65),
        )
        axes[1].legend(loc="lower right", frameon=False, fontsize=8.3)
        fig.tight_layout(rect=(0, .21, .99, .97), w_pad=2.4)
        fig.lines.append(plt.Line2D([.025, .975], [.185, .185], transform=fig.transFigure, color=GRID, linewidth=.9))
        counts = primary["quality_counts"]
        if figure_style.FOOTNOTES:
          fig.text(
            .025, .032,
            f"Epsilon = 0.5; joint margin 0.20. {primary['users']} calibration users averaged over {primary['draws']} shared noise draws.\n"
            f"Overall mean signs: {counts['higher']} higher, {counts['lower']} lower, {counts['unchanged']} unchanged; top 3 users account for 51.3% of all 117 recovery events.\n"
            "Descriptive summary only (not per-user hypothesis tests). Unobserved future ratings denote unknown preference, not dislike.",
            fontsize=8.5, color=MUTED, va="bottom", linespacing=1.4,
        )
        for suffix in ("png", "pdf", "svg"):
            metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {"Date": None} if suffix == "svg" else None
            fig.savefig(output / f"01-user-outcomes.{suffix}", dpi=240, facecolor=PAPER_BG, metadata=metadata)
        plt.close(fig)


def user_audit_section(bundle: dict, output: Path) -> str:
    primary = next(entry for entry in bundle["by_epsilon"] if entry["epsilon"] == .5)
    counts = primary["quality_counts"]
    image = b64encode((output / "01-user-outcomes.png").read_bytes()).decode()
    return f'''<section class="panel" id="user-audit" aria-labelledby="user-audit-title">
    <div class="section-kicker">ACT V · AUDIENCE PORTRAIT · 谁在受益，谁在买单？</div>
    <h2 id="user-audit-title">平均“每百次找回 1 部”背后，具体落到了哪些观众头上？</h2>
    <p>把统计镜头拉近到每一位真实观众：在 ε＝0.5、联合门槛 0.20 的 {primary['draws']} 次回放里，{primary['users']} 名校准用户中有
    <strong>{primary['recovery_users']} 人真正迎回过掉榜电影</strong>（其中前 3 名活跃影迷贡献了 51.3% 的恢复次数）；但即便在这 {primary['recovery_users']} 位幸运儿里，也有
    <strong>{primary['quality_with_recovery']['lower']} 人的平均首页质量反而下降</strong>——因为其余噪声轮次里的空欢喜换位抵消了收益。</p>
    <p class="small">全体 117 人按平均 ΔnDCG@10 符号归类：{counts['higher']} 人上升、{counts['lower']} 人下降、{counts['unchanged']} 人持平。此图仅作群体异质性素描，不作逐人显著性推断。</p>
    <figure class="figure"><img src="data:image/png;base64,{image}" alt="117 名用户的平均质量变化，以及出现恢复和未出现恢复两组的质量人数分布" loading="lazy">
    <figcaption>左图每根垂线代表一位观众在 100 次共享噪声下的平均质量变化，琥珀色圆环标记曾找回过遗珠的 16 位观众；右图展示两组观众的净质量增减分布。</figcaption></figure>
    </section>'''


def render_user_audit(bundle: dict, output: Path) -> str:
    plot_user_audit(bundle, output)
    section = user_audit_section(bundle, output)
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>消失的电影 · 观众获益与代价素描</title><style>
    *{{box-sizing:border-box}}body{{font:16px/1.72 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;max-width:1200px;margin:36px auto;padding:0 24px;color:#111111;background:#F5EFE4}}
    section{{padding:32px;background:#F3EAD6;border:1px solid #D8CEBE;box-shadow:0 10px 30px rgba(30,40,34,.05)}}
    h2{{font:700 24px/1.32 "Noto Serif CJK SC","Songti SC",Georgia,serif;margin:6px 0 12px}}
    .section-kicker{{color:#8A5A22;letter-spacing:.14em;font-size:12px;font-weight:700}}
    #user-audit > p{{margin-top:10px}}
    img{{width:100%;height:auto;border:1px solid #E5DDD0}}figure{{margin:22px 0 0}}figcaption,.small{{font-size:13.5px;color:#6A6A66}}
    strong{{color:#1F6E4A}}</style>{section}</html>'''

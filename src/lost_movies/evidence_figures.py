"""Publication-style figures generated from the saved calibration statistics."""

from base64 import b64encode
from html import escape
from pathlib import Path

import numpy as np
from . import figure_style


PAPER_BG = "#F3EAD6"
INK = "#111111"
MUTED = "#6A6A66"
GRID = "#E8E6DC"
FOREST = "#1F6E4A"
CRIMSON = "#C1121F"
INDIGO = "#0B4F8A"
AMBER = "#7FA7CC"
PLUM = "#55554F"
SLATE = "#7A7A72"

FIGURES = (
    (
        "01-pipeline",
        "图谱 01 · 电影究竟在哪一环失去了被看见的机会？",
        "三栏按各自量纲展示每 100 次请求中的高分片流向：加噪跌出前百 → Qwen 凭公开剧情捞回候选池 → 最终真正挤进首页前十。注意第三栏灰色方块恒为 0：不改排序，补回候选池的电影一部也进不了首页。",
    ),
    (
        "02-ablation",
        "图谱 02 · 决定成败的是“换多少次”，还是“换谁上来”？",
        "固定同一批 Qwen 候选池，拆解关键词与语义两路信号。随机对照严格复用联合规则的换位时机，对第 11～100 名取均匀抽样的精确期望；绿色阴影与虚线标出预定目标区（恢复 ≥ 1，ΔnDCG 下界 ≥ −0.003）。",
    ),
    (
        "03-noise-stability",
        "图谱 03 · 换一批拉普拉斯噪声，校准结论会推翻吗？",
        "Original 为最初 20 次噪声，Extra 为固定门槛后新跑的 80 次噪声，All 为合并的 100 次结果。由于始终面对同一批 117 名校准用户，这项检验只回答“噪声随机性稳不稳”，不能替代新用户确认。",
    ),
    (
        "04-cost-and-bound",
        "图谱 04 · 换位代价流向了哪里？候选池还藏着多少潜力？",
        "左图把全部请求拆成五种互斥结局（合计 100%）：约 57% 的换位落入双方均无后续高分记录的未知地带。右图用事后真实标签给出不可部署的理论单席上限（29.15 部/百次），证明瓶颈在于排序识别而非候选枯竭。",
    ),
    (
        "05-privacy-interaction",
        "图谱 05 · 内容补位的收益，有多少真与隐私噪声有关？",
        "左图比较无噪声与各档 ε 下内容召回相对纯热度的 Recall@100 变化；右图再扣除无噪声时的同类差值。右图正值代表加噪下相对更有帮助，但置信区间跨零说明不能把一般内容特征收益全部归因于隐私补偿。",
    ),
)


def _stat(entry: dict, policy: str, metric: str, block: str = "all") -> dict:
    return entry["blocks"][block]["statistics"][policy][metric]


def _interval(
    ax, position: float, stat: dict, color: str, *, horizontal: bool = False, marker: str = "o", hollow: bool = True,
) -> None:
    low, high = stat["ci_95"]
    face = PAPER_BG if hollow else color
    if horizontal:
        ax.plot([low, high], [position, position], color=color, linewidth=2.0, solid_capstyle="round", zorder=3)
        ax.plot([low, high], [position, position], "|", color=color, markersize=7, markeredgewidth=1.5, zorder=3)
        ax.plot(
            stat["mean"], position, marker, color=color, markerfacecolor=face,
            markeredgewidth=1.8, markersize=6.8, zorder=4,
        )
    else:
        ax.plot([position, position], [low, high], color=color, linewidth=1.7, solid_capstyle="round", zorder=3)
        ax.plot([position, position], [low, high], "_", color=color, markersize=6.5, markeredgewidth=1.4, zorder=3)
        ax.plot(
            position, stat["mean"], marker, color=color, markerfacecolor=face,
            markeredgewidth=1.7, markersize=6.0, zorder=4,
        )


def _finish(fig, output: Path, name: str, footnote: str, *, bottom: float = .18) -> None:
    import matplotlib.pyplot as plt
    fig.tight_layout(rect=(0, bottom, 1, .95), w_pad=2.4)
    fig.lines.append(
        plt.Line2D([.025, .975], [bottom - .025, bottom - .025], transform=fig.transFigure, color=GRID, linewidth=.9)
    )
    if figure_style.FOOTNOTES:
        fig.text(.025, .028, footnote, fontsize=8.6, color=MUTED, va="bottom", linespacing=1.42)
    for suffix in ("png", "pdf", "svg"):
        metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {"Date": None} if suffix == "svg" else None
        fig.savefig(output / f"{name}.{suffix}", dpi=240, facecolor=PAPER_BG, metadata=metadata)
    plt.close(fig)


def plot_figures(bundle: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": figure_style.family(), "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 9.8, "axes.edgecolor": "#B9B6AC", "axes.facecolor": PAPER_BG, "figure.facecolor": PAPER_BG,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .9, "axes.axisbelow": True,
        "grid.color": GRID, "grid.alpha": .75, "grid.linewidth": .7, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "lost-movies-evidence",
    }):
        entries = bundle["by_epsilon"]
        primary = next(entry for entry in entries if entry["epsilon"] == .5)
        epsilons = [f"{entry['epsilon']:g}" for entry in entries]
        count = primary["blocks"]["all"]
        note = (
            f"Calibration dossier: {count['users']} users x {count['draws']} shared Laplace releases "
            f"({count['users'] * count['draws']:,} paired replays). Whiskers denote 95% crossed paired bootstrap CIs."
        )

        # Plate 01: Three-stage exposure funnel
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.55))
        stages = (
            ("pipeline", "lost_per_100", "(a) Lost from Top-100 pool", CRIMSON),
            ("pipeline", "candidate_restored_per_100", "(b) Pulled back into Qwen pool", INDIGO),
            ("qwen_joint20", "restored_per_100", "(c) Reached Top-10 homepage", FOREST),
        )
        for index, (ax, (policy, metric, title, color)) in enumerate(zip(axes, stages)):
            for x, entry in enumerate(entries):
                stat = _stat(entry, policy, metric)
                offset = .16 if index == 2 else 0
                ax.bar(
                    x + offset, stat["mean"], .28 if index == 2 else .46,
                    color=color, alpha=.22, edgecolor=color, linewidth=1.3, zorder=2,
                )
                _interval(ax, x + offset, stat, color, hollow=False)
                ax.annotate(
                    f"{stat['mean']:.2f}", (x + offset, stat["ci_95"][1]),
                    xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=INK,
                )
                if index == 2:
                    original = _stat(entry, "qwen_original", "restored_per_100")
                    _interval(ax, x - .16, original, SLATE, marker="s", hollow=True)
                    ax.annotate(
                        "0.00", (x - .16, 0.04), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=8, color=MUTED,
                    )
            ax.set_title(title, loc="left", pad=10)
            ax.set(
                xticks=range(len(entries)), xticklabels=[rf"$\epsilon={e}$" for e in epsilons],
                xlabel=r"Privacy budget $\epsilon$", ylabel="Occurrences / 100 requests" if index == 0 else "",
            )
            ax.set_ylim(bottom=-.08 if index == 2 else 0, top=ax.get_ylim()[1] * 1.22)
            ax.grid(axis="y")
        axes[-1].plot([], [], "s", color=SLATE, markerfacecolor=PAPER_BG, markeredgewidth=1.6, label="Original ranker (0.00)")
        axes[-1].plot([], [], "o", color=FOREST, label="Single-seat / margin 0.20")
        axes[-1].legend(loc="upper right", fontsize=8.2)
        _finish(
            fig, output, "01-pipeline",
            note + "\nNote distinct y-scales across stages: candidate recovery (b) never translates into homepage exposure (c) under the original ranker.",
        )

        # Plate 02: Signal ablation
        policies = ("qwen_original", "qwen_random", "qwen_lexical20", "qwen_semantic20", "qwen_joint20", "qwen_joint35")
        labels = (
            "Original ranker (no swap)", "Random choice (matched swaps)",
            "TF-IDF signal only / 0.20", "Qwen signal only / 0.20",
            "Joint signals / 0.20 (Primary)", "Joint signals / 0.35 (Conservative)",
        )
        colors = (SLATE, "#9A978E", INDIGO, PLUM, FOREST, AMBER)
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.15), sharey=True)
        axes[0].axvspan(1.0, 2.2, color=FOREST, alpha=.05, zorder=0)
        axes[1].axvspan(-.003, .0035, color=FOREST, alpha=.05, zorder=0)
        for y, policy, color in zip(range(len(policies)), policies, colors):
            if policy == "qwen_joint20":
                for ax in axes:
                    ax.axhspan(y - .38, y + .38, color="#F1F0EA", alpha=.65, zorder=1)
            _interval(axes[0], y, _stat(primary, policy, "restored_per_100"), color, horizontal=True, hollow=(policy != "qwen_joint20"))
            _interval(axes[1], y, _stat(primary, policy, "delta_ndcg10"), color, horizontal=True, hollow=(policy != "qwen_joint20"))
        axes[0].set_title("(a) Exposure recovery on homepage", loc="left", pad=10)
        axes[1].set_title("(b) Net ranking quality shift", loc="left", pad=10)
        axes[0].set(yticks=range(len(policies)), yticklabels=labels, xlabel="Recovered lost films / 100 requests")
        axes[1].set(xlabel=r"Paired $\Delta$ nDCG@10 vs. noisy popularity")
        axes[0].invert_yaxis()
        axes[0].axvline(1, color=FOREST, linestyle="--", linewidth=1.15)
        axes[0].text(1.03, .15, "Target >= 1.0", fontsize=8.2, color=FOREST, va="bottom")
        axes[1].axvline(-.003, color=CRIMSON, linestyle="--", linewidth=1.15)
        axes[1].text(-.0029, .15, "Tolerance -0.003", fontsize=8.2, color=CRIMSON, va="bottom")
        for ax in axes:
            ax.axvline(0, color="#B9B6AC", linewidth=.9)
            ax.grid(axis="x")
            ax.set_ylim(len(policies) - .45, -.55)
        axes[0].set_xlim(left=-.05, right=max(1.95, _stat(primary, "qwen_joint20", "restored_per_100")["ci_95"][1] * 1.15))
        _finish(
            fig, output, "02-ablation",
            note + "\nEpsilon = 0.5; Qwen candidate pool held fixed. Shaded region marks target threshold; quality requires the entire 95% CI to stay right of -0.003.",
        )

        # Plate 03: Noise stability across 20 + 80 = 100 draws
        if all("additional" in entry["blocks"] for entry in entries):
            fig, axes = plt.subplots(2, len(entries), figsize=(12.0, 6.55), squeeze=False, sharey="row")
            blocks = ("original20", "additional", "all")
            for column, entry in enumerate(entries):
                for row, metric in enumerate(("restored_per_100", "delta_ndcg10")):
                    ax = axes[row, column]
                    for policy, color, offset, label in (
                        ("qwen_joint20", FOREST, -.08, "Margin 0.20"),
                        ("qwen_joint35", AMBER, .08, "Margin 0.35"),
                    ):
                        stats = [_stat(entry, policy, metric, block) for block in blocks]
                        ax.plot(np.arange(3) + offset, [stat["mean"] for stat in stats], color=color, linewidth=1.1, alpha=.55, label=label)
                        for x, stat in enumerate(stats):
                            _interval(ax, x + offset, stat, color, hollow=(x < 2))
                    ax.set_xticks(
                        range(3),
                        [f"{label}\n({entry['blocks'][key]['draws']})" for label, key in zip(("Initial", "Extra", "Pooled"), blocks)],
                    )
                    ax.grid(axis="y")
                    ax.axhline(1 if row == 0 else -.003, color=FOREST if row == 0 else CRIMSON, linestyle="--", linewidth=1.05)
                    if row == 0:
                        ax.set_title(rf"Privacy budget $\epsilon = {entry['epsilon']:g}$", loc="left", pad=8)
                        ax.set_ylim(bottom=0)
                    else:
                        ax.axhline(0, color="#B9B6AC", linewidth=.85)
                    if column == 0:
                        ax.set_ylabel("Recovered / 100 req." if row == 0 else r"Paired $\Delta$ nDCG@10")
            axes[0, -1].legend(fontsize=8.4, loc="upper right")
            _finish(
                fig, output, "03-noise-stability",
                f"Same {count['users']} calibration users across Initial (20), Extra (80), and Pooled (100) draws. Solid markers denote pooled 100-draw estimates.\nExtra noise draws verify Monte Carlo stability under fixed margins, NOT generalization to unseen users.",
                bottom=.16,
            )

        # Plate 04: Swap ledger & oracle upper bound
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), gridspec_kw={"width_ratios": [1.3, 1]})
        stats = primary["blocks"]["all"]["statistics"]["qwen_joint20"]
        swap = stats["swaps_per_100"]
        no_swap = {"mean": 100 - swap["mean"], "ci_95": [100 - swap["ci_95"][1], 100 - swap["ci_95"][0]]}
        outcomes = (
            no_swap, stats["gained_hit_per_100"], stats["lost_hit_per_100"],
            stats["both_high_per_100"], stats["neither_high_per_100"],
        )
        names = (
            "Kept original 10th seat", "Swap gained 4-5* hit", "Swap lost 4-5* hit",
            "Both films rated 4-5*", "Neither observed 4-5*",
        )
        palette = (SLATE, FOREST, CRIMSON, INDIGO, "#B4B2A8")
        for y, stat, color in zip(range(5), outcomes, palette):
            axes[0].barh(y, stat["mean"], color=color, alpha=.24, edgecolor=color, linewidth=1.2, height=.48)
            _interval(axes[0], y, stat, color, horizontal=True, hollow=False)
            axes[0].text(stat["ci_95"][1] + .8, y, f"{stat['mean']:.2f}%", va="center", fontsize=8.8, fontweight="bold", color=INK)
        axes[0].set_title("(a) Accounting for every 10th-seat decision", loc="left", pad=10)
        axes[0].set(yticks=range(5), yticklabels=names, ylim=(4.6, -.6), xlabel="Share of requests (%)")
        axes[0].set_xlim(0, max(stat["ci_95"][1] for stat in outcomes) * 1.26)

        for y, policy, color in ((0, "qwen_joint20", FOREST), (1, "qwen_oracle", AMBER)):
            stat = _stat(primary, policy, "restored_per_100")
            axes[1].barh(
                y, stat["mean"], color=color, alpha=.22 if y == 0 else .14,
                edgecolor=color, linewidth=1.3, height=.36, hatch="//" if y else None,
            )
            _interval(axes[1], y, stat, color, horizontal=True, hollow=bool(y))
            axes[1].text(stat["ci_95"][1] + .5, y, f"{stat['mean']:.2f}", va="center", fontsize=9, fontweight="bold", color=INK)
        axes[1].set_title("(b) Headroom inside the same Qwen pool", loc="left", pad=10)
        axes[1].set(
            yticks=(0, 1), yticklabels=("Deployed joint / 0.20", "Hindsight label bound\n(non-deployable)"),
            ylim=(1.6, -.6), xlabel="Recovered lost films / 100 requests",
        )
        axes[1].set_xlim(0, _stat(primary, "qwen_oracle", "restored_per_100")["ci_95"][1] * 1.26)
        for ax in axes:
            ax.grid(axis="x")
        _finish(
            fig, output, "04-cost-and-bound",
            note + "\nEpsilon = 0.5. Hindsight bound peaks at 29.15/100 using future ratings (diagnostic ceiling only). Unobserved ratings are unknown, not dislikes.",
        )

        # Plate 05: Content-privacy interaction
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.75))
        for arm, color, offset, name in (("tfidf", INDIGO, -.15, "TF-IDF plot lexical"), ("qwen", PLUM, .15, "Qwen3-0.6B semantic")):
            gains = [_stat(primary, f"recall_{arm}", "clean_gain_pp")] + [_stat(entry, f"recall_{arm}", "noisy_gain_pp") for entry in entries]
            for x, stat in enumerate(gains):
                axes[0].bar(
                    x + offset, stat["mean"], .26, color=color, alpha=.22,
                    edgecolor=color, linewidth=1.2, label=name if x == 0 else None,
                )
                _interval(axes[0], x + offset, stat, color, hollow=False)
            for x, entry in enumerate(entries):
                _interval(axes[1], x + offset, _stat(entry, f"recall_{arm}", "interaction_pp"), color, hollow=False)
            axes[1].plot([], [], "o", color=color, label=name)
        axes[0].set_title("(a) Candidate Recall@100 minus popularity", loc="left", pad=10)
        axes[1].set_title("(b) Net DP interaction (DP gain minus clean gain)", loc="left", pad=10)
        axes[0].set(
            xticks=range(len(entries) + 1), xticklabels=["Clean"] + [rf"$\epsilon={e}$" for e in epsilons],
            ylabel="Recall@100 shift (percentage points)",
        )
        axes[1].set(
            xticks=range(len(entries)), xticklabels=[rf"$\epsilon={e}$" for e in epsilons],
            xlabel=r"Privacy budget $\epsilon$", ylabel="Interaction (percentage points)",
        )
        for ax in axes:
            ax.axhline(0, color=SLATE, linewidth=.95)
            ax.grid(axis="y")
            ax.legend(fontsize=8.6)
        _finish(
            fig, output, "05-privacy-interaction",
            note + "\nA positive interaction in (b) means larger relative content gain under DP than clean data; CIs spanning zero caution against over-claiming.",
        )


def evidence_section(bundle: dict, output: Path) -> str:
    primary = next(entry for entry in bundle["by_epsilon"] if entry["epsilon"] == .5)
    stats = primary["blocks"]["all"]["statistics"]
    recovery = stats["qwen_joint20"]["restored_per_100"]["mean"]
    delta = stats["qwen_joint20"]["delta_ndcg10"]
    requests = primary["blocks"]["all"]["draws"] * primary["blocks"]["all"]["users"]
    numerical = ""
    if "interval_monte_carlo_check" in bundle:
        lower = [run["ndcg10_delta"]["ci_95"][0] for run in bundle["interval_monte_carlo_check"]["runs"]]
        numerical = (
            f'<p class="small"><strong>数值边界复核：</strong>在同一份结果数组上用 5 个预定种子各重采样 10,000 次，'
            f'质量下界落在 <code>[{min(lower):+.6f}, {max(lower):+.6f}]</code>。主图保留原定 1,500 次区间；'
        )
        if min(lower) < -.003 < max(lower):
            numerical += '由于高重复下界恰好骑在 −0.003 容差线上，校准集不能宣布稳健过线。'
        numerical += '</p>'
    cards = []
    for index, (name, title, caption) in enumerate(FIGURES, start=1):
        path = output / f"{name}.png"
        if not path.exists():
            continue
        encoded = b64encode(path.read_bytes()).decode()
        expanded = " open" if name in ("01-pipeline", "02-ablation", "04-cost-and-bound") else ""
        cards.append(
            f'<details class="research-card"{expanded}>'
            f'<summary><span class="plate-tag">PLATE 0{index}</span><span>{escape(title)}</span></summary>'
            f'<figure class="figure"><img src="data:image/png;base64,{encoded}" alt="{escape(title)}" loading="lazy">'
            f'<figcaption>{escape(caption)}</figcaption></figure></details>'
        )
    return f'''<section class="panel" id="research" aria-labelledby="research-title">
      <div class="section-kicker">ACT IV · MECHANISM PLATES · 机制拆解图谱</div>
      <div class="bar">
        <h2 id="research-title">从两部老电影的命运，走到三万五千次回放的证据</h2>
        <p class="small">{primary['blocks']['all']['users']} 名校准用户 × {primary['blocks']['all']['draws']} 次共享噪声 · {requests:,} 次配对回放</p>
      </div>
      <p>把规则固定下来（ε＝0.5、Qwen 补位、门槛 0.20），在原 20 次之外再加 80 次噪声，共 100 次回放：每 100 次推荐能把 <strong>{recovery:.3f}</strong> 部掉榜高分片送回首页，整体排序质量 ΔnDCG@10 为 <strong>{delta['mean']:+.6f}</strong>，95% 区间 <code>[{delta['ci_95'][0]:+.6f}, {delta['ci_95'][1]:+.6f}]</code>。下面五张图逐一回答：电影在哪一环消失、换谁上来、结论稳不稳、代价流向哪里、收益是否真与隐私有关。</p>
      <p class="small">本节共观测到 {primary['blocks']['all']['primary_recovery_events']} 次首页恢复事件，分布在 {primary['blocks']['all']['primary_users_with_any_recovery']} 位不同用户的回放里。同一批用户被重复回放了 100 次，不要把它读成 11,700 个独立用户。误差线按“用户 × 整次噪声发布”交叉配对重采样。</p>
      {numerical}
      {''.join(cards)}
    </section>'''


def render_evidence(bundle: dict, output: Path) -> str:
    plot_figures(bundle, output)
    section = evidence_section(bundle, output)
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>消失的电影 · 放映室机制图册</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#F5EFE4;color:#111111;font:16px/1.72 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif}}
    main{{max-width:1240px;margin:auto;padding:44px 28px}}
    header{{border-top:3px solid #111111;border-bottom:1px solid #B9B6AC;padding:22px 0 26px;margin-bottom:30px}}
    h1{{font:700 clamp(30px,4vw,50px)/1.18 "Noto Serif CJK SC","Songti SC",Georgia,serif;margin:10px 0 12px}}
    h2{{font:700 24px/1.32 "Noto Serif CJK SC","Songti SC",Georgia,serif;margin:0}}
    .eyebrow,.section-kicker{{color:#8A5A22;letter-spacing:.14em;font-size:12px;font-weight:700;text-transform:uppercase;margin-bottom:6px}}
    .bar{{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:12px}}
    .small,figcaption{{color:#6A6A66;font-size:14px}}
    code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.92em;background:#F1F0EA;padding:1px 6px;border-radius:4px}}
    .panel{{background:#F3EAD6;padding:32px;border:1px solid #D8CEBE;box-shadow:0 10px 30px rgba(30,40,34,.05)}}
    #research > p{{margin-top:12px}}
    details{{border-top:1px solid #D8CEBE;padding:18px 0;margin-top:16px}}
    summary{{cursor:pointer;font-size:18px;font-weight:650;display:flex;align-items:center;gap:12px}}
    .plate-tag{{font:700 11px/1 ui-monospace,monospace;letter-spacing:.1em;padding:5px 8px;background:#F1F0EA;color:#8A5A22;border:1px solid #D8CEBE}}
    figure{{margin:16px 0 0}}img{{display:block;width:100%;height:auto;border:1px solid #E5DDD0}}
    figcaption{{padding:12px 4px 0}}strong{{color:#1F6E4A}}
    footer{{font-size:12.5px;color:#6A6A66;overflow-wrap:anywhere;margin-top:26px;padding-top:16px;border-top:1px solid #D8CEBE}}
    button{{border:1px solid #111111;background:#F3EAD6;color:#111111;padding:8px 16px;cursor:pointer;font:inherit;margin-top:10px}}
    button:hover{{background:#111111;color:#F3EAD6}}
    @media(max-width:640px){{main{{padding:22px 12px}}.panel{{padding:20px 14px}}summary{{font-size:16px;flex-wrap:wrap}}}}
    @media print{{main{{padding:0}}.panel{{border:0;box-shadow:none}}details{{break-inside:avoid}}button{{display:none}}}}
    </style><main><header><p class="eyebrow">LOST MOVIES · ARCHIVAL MECHANISM ATLAS</p><h1>捞回候选池，只是故事的第一章。</h1><p>五张实测机制图谱拆解曝光阻塞、信号消融、噪声稳定性与第十席换位账本。</p><button id="expand" type="button">展开全部图谱</button></header>
    {section}<footer>源码摘要 SHA-256：{escape(bundle['provenance']['source_sha256'])}<br>所有图谱均由仓库内保存的实验 JSON 直接渲染，同目录提供 PDF / SVG 印刷级矢量稿。</footer></main>
    <script>const cards=[...document.querySelectorAll('details')];cards[0].open=true;document.getElementById('expand').onclick=()=>{{const open=cards.some(x=>!x.open);cards.forEach(x=>x.open=open);document.getElementById('expand').textContent=open?'收起全部图谱':'展开全部图谱'}};</script></html>'''

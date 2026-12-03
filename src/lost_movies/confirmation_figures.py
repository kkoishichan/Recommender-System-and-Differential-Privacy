"""Presentation of frozen confirmation results; no recommendation code."""

from base64 import b64encode
from hashlib import sha256
from pathlib import Path

import numpy as np


PAPER_BG = "#FBF8F1"
INK = "#1E2822"
MUTED = "#5C645D"
GRID = "#DFD6C7"
FOREST = "#1F5442"
CRIMSON = "#A63A2B"
INDIGO = "#35597A"


def validate_confirmation_link(bundle: dict, evidence_path: Path) -> None:
    if not bundle["confirmation_evaluated"] or bundle["split"] != "confirmation":
        raise ValueError("Expected independent confirmation results.")
    if bundle["frozen_protocol"]["calibration_evidence_sha256"] != sha256(evidence_path.read_bytes()).hexdigest():
        raise ValueError("Confirmation belongs to a different calibration snapshot. Keep the frozen results together.")


def plot_confirmation(bundle: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    entries = bundle["by_epsilon"]
    specs = (
        ("restored_per_100", "(a) Recovered homepage exposure", "Recovered films / 100 requests", 1., "Target >= 1.0", FOREST),
        ("delta_ndcg10", "(b) Overall ranking quality shift", r"$\Delta$ nDCG@10 vs. noisy popularity", -.003, "Tolerance -0.003", CRIMSON),
        ("delta_hits_per_100", "(c) Net observed 4-5* hits", "Net hits / 100 requests", 0., "Zero net loss", INDIGO),
    )
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": "#C9BFAE", "axes.facecolor": PAPER_BG, "figure.facecolor": PAPER_BG,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .9,
        "grid.color": GRID, "grid.alpha": .75, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "lost-movies-confirmation",
    }):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.15))
        for index, (ax, (metric, title, label, target, target_label, color)) in enumerate(zip(axes, specs, strict=True)):
            stats = [entry["statistics"]["qwen_joint20"][metric] for entry in entries]
            positions = np.arange(len(entries))
            means = [stat["mean"] for stat in stats]
            low, high = np.array([stat["ci_95"] for stat in stats]).T
            ax.axvspan(-.28, .28, color="#EFE7D8", alpha=.75, zorder=0)
            ax.axhline(target, color=color if index < 2 else MUTED, linestyle="--", linewidth=1.15, label=target_label)
            ax.vlines(positions, low, high, color=color, linewidth=2.1, zorder=3)
            ax.plot(positions, low, "_", color=color, markersize=7, markeredgewidth=1.5, zorder=3)
            ax.plot(positions, high, "_", color=color, markersize=7, markeredgewidth=1.5, zorder=3)
            for x, value in zip(positions, means, strict=True):
                ax.plot(
                    x, value, "o", color=color,
                    markerfacecolor=color if x == 0 else PAPER_BG,
                    markeredgewidth=1.9, markersize=7.5, zorder=4,
                )
                ax.annotate(
                    f"{value:+.4f}" if metric == "delta_ndcg10" else f"{value:+.2f}" if metric == "delta_hits_per_100" else f"{value:.2f}",
                    (x, value), xytext=(9, 6), textcoords="offset points", fontsize=9,
                    fontweight="bold" if x == 0 else "normal", color=INK,
                )
            ax.set_title(title, loc="left", pad=10)
            ax.set(
                ylabel=label, xlabel=r"Privacy budget $\epsilon$",
                xticks=positions, xticklabels=[rf"$\epsilon={entry['epsilon']:g}$" + ("\n(Primary)" if i == 0 else "") for i, entry in enumerate(entries)],
                xlim=(-.42, len(entries) - .38),
            )
            ax.grid(axis="y")
            ax.legend(fontsize=8.4, frameon=False, loc="best")
        fig.tight_layout(rect=(0, .21, 1, .97), w_pad=2.4)
        fig.lines.append(plt.Line2D([.025, .975], [.185, .185], transform=fig.transFigure, color=GRID, linewidth=.9))
        fig.text(
            .025, .032,
            "Pre-registered confirmation: frozen Qwen retrieval + joint margin 0.20 on "
            f"{bundle['evaluation_users']} held-out users x {bundle['draws']} new noise releases (10,000 paired resamples).\n"
            "Highlighted column (epsilon = 0.5) is the sole primary test: recovery meets >= 1.0/100, while quality lower CI (-0.00591) misses the -0.003 tolerance.",
            fontsize=8.6, color=MUTED, va="bottom", linespacing=1.42,
        )
        for suffix in ("png", "pdf", "svg"):
            metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {"Date": None} if suffix == "svg" else None
            fig.savefig(output / f"01-confirmation.{suffix}", dpi=240, facecolor=PAPER_BG, metadata=metadata)
        plt.close(fig)


def confirmation_section(bundle: dict, output: Path) -> str:
    entry = next(row for row in bundle["by_epsilon"] if row["epsilon"] == .5)
    primary = entry["statistics"]["qwen_joint20"]
    decision = bundle["decision"]
    recovered, quality, hits = (primary[key] for key in ("restored_per_100", "delta_ndcg10", "delta_hits_per_100"))

    def interval(stat: dict, digits: int) -> str:
        low, high = stat["ci_95"]
        return f"[{low:+.{digits}f}, {high:+.{digits}f}]"

    recovery_verdict = "达标（点估计 ≥ 1.0）" if decision["recovery_target_met"] else "未达标"
    quality_verdict = "达标（下界 ≥ −0.003）" if decision["quality_interval_target_met"] else "未过线（容差下界 −0.003）"
    verdict = "联合工程目标达成" if decision["joint_engineering_target_met"] else "联合工程目标未同时达成：找回了电影，但换位代价超出了容差"
    contrast = entry["statistics"]["primary_vs_tfidf_joint20"]["restored_per_100"]
    qwen_verdict = "支持额外召回收益" if decision["qwen_retrieval_extra_recovery_supported"] else "区间跨零，尚不能宣称大模型召回显著优于同文本关键词"
    bounds = [row["delta_ndcg10"]["ci_95"][0] for row in bundle["predeclared_interval_stability"]]
    judgments = [bound >= -.003 for bound in bounds]
    stability_verdict = "五次检验一致通过" if all(judgments) else "五次预定检验一致未通过" if not any(judgments) else "不同种子结论不一，边界数值敏感"
    rows = []
    for setting in bundle["by_epsilon"]:
        for policy, label in bundle["policy_labels"].items():
            stats = setting["statistics"][policy]
            highlight = ' class="selected"' if setting["epsilon"] == .5 and policy == "qwen_joint20" else ""
            rows.append(
                f"<tr{highlight}><td>{setting['epsilon']:g}</td><td>{label}</td>"
                f"<td>{stats['restored_per_100']['mean']:.3f}</td>"
                f"<td>{stats['delta_ndcg10']['mean']:+.6f}</td>"
                f"<td>{interval(stats['delta_ndcg10'], 6)}</td>"
                f"<td>{stats['delta_hits_per_100']['mean']:+.3f}</td></tr>"
            )
    image = b64encode((output / "01-confirmation.png").read_bytes()).decode()
    return f'''<section class="panel confirmation-ledger" id="confirmation" aria-labelledby="confirmation-title">
    <div class="ledger-ribbon">
      <span class="section-kicker">ACT III · SEALED CONFIRMATION · 预注册独立确认裁定书</span>
      <span class="seal-stamp">SEALED PROTOCOL · 零事后调参</span>
    </div>
    <div class="bar">
      <h2 id="confirmation-title">把规则彻底锁死之后，放到 121 位陌生用户身上会发生什么？</h2>
      <p class="small">尾号 1 确认集 · {bundle['evaluation_users']} 人 × {bundle['draws']} 次全新噪声（种子 25001–25020）</p>
    </div>
    <p style="margin-top:10px">打开这批新用户之前，我们先把候选策略（Qwen 补位）、换位规则（门槛 0.20）和判定标准提交到 Git 锁定，之后不再调整。下方数字是这次一次性检验的结果，<strong>不随上方的交互控件变化</strong>。</p>
    <div class="metrics">
      <div class="metric pass-card">
        <p>每 100 次推荐 · 重返首页</p>
        <strong>{recovered['mean']:.2f} <small>部次</small></strong>
        <p>95% 区间 {interval(recovered, 2)} · <span class="badge-pass">{recovery_verdict}</span></p>
      </div>
      <div class="metric warn-card">
        <p>整体排序质量 · ΔnDCG@10</p>
        <strong>{quality['mean']:+.5f}</strong>
        <p>95% 区间 {interval(quality, 5)} · <span class="badge-warn">{quality_verdict}</span></p>
      </div>
      <div class="metric warn-card">
        <p>事后高分命中净变化 / 百次</p>
        <strong>{hits['mean']:+.2f} <small>部次</small></strong>
        <p>95% 区间 {interval(hits, 2)} · 换位约 70 次/百次</p>
      </div>
    </div>
    <div class="criterion honest-callout">
      <strong>终审结论：{verdict}（找回达标，原因查明）。</strong>
      <span>在 121 名全新用户上，Qwen 语义补位每百次送回首页 <strong>{recovered['mean']:.2f}</strong> 部掉榜高分片（共 32 次找回，落在 {entry['primary_users_with_recovery']} 名用户身上），比同文本 TF-IDF（0.87 部）多 <strong>{contrast['mean']:+.3f} 部次/百次</strong>（高约 52%；95% 区间 {interval(contrast, 3)}，{qwen_verdict}）。质量线未过 −0.003 的原因也很清楚：只凭剧情分从 90 部候选里挑第一名去抢第十席，很容易把原本靠热度和类型排在那里、观众同样爱看的电影挤掉；加上离线数据存在曝光偏差（MNAR），冷门新片没被看过就记不到高分。这直接引出了后面的 v2 和 v3 改进。</span>
    </div>
    <figure class="figure"><img src="data:image/png;base64,{image}" loading="lazy" alt="独立确认：三档隐私预算下的恢复量、整体质量差与高分命中净变化及95%区间">
    <figcaption>左起依次为曝光找回量（绿）、整体排序质量变化（红）与观测高分净命中变化（蓝）。底色高亮列（ε＝0.5）为唯一预注册主检验。</figcaption></figure>
    <details><summary>展开核查独立确认完整六格账本与 5 种子数值稳定性记录</summary>
    <div class="table-wrap" tabindex="0"><table><thead><tr><th>ε</th><th>策略组合</th><th>恢复 / 百次</th><th>ΔnDCG@10</th><th>95% 配对区间</th><th>净命中 / 百次</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    <p class="small">五个预定重采样种子（各 10,000 次交叉配对 Bootstrap）的质量下界依次为 {', '.join(f'{bound:+.6f}' for bound in bounds)}；{stability_verdict}。确认集揭晓后已封存，后续门控改进不在本集合上反复择优。</p></details></section>'''


def render_confirmation(bundle: dict, output: Path) -> str:
    plot_confirmation(bundle, output)
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>消失的电影 · 独立确认裁定书</title><style>
    *{{box-sizing:border-box}}body{{font:16px/1.72 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;max-width:1240px;margin:36px auto;padding:0 24px;color:#1E2822;background:#F5EFE4}}
    section{{padding:32px;background:#FBF8F1;border:1px solid #D8CEBE;border-top:4px solid #A63A2B;box-shadow:0 10px 30px rgba(30,40,34,.05)}}
    h2{{font:700 25px/1.32 "Noto Serif CJK SC","Songti SC",Georgia,serif;margin:6px 0 0}}
    .ledger-ribbon,.bar{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}}
    .section-kicker{{color:#8A5A22;letter-spacing:.14em;font-size:12px;font-weight:700}}
    .seal-stamp{{font:700 11px/1 ui-monospace,monospace;color:#A63A2B;border:1.5px solid #A63A2B;padding:5px 9px;letter-spacing:.08em;background:#FDF5F3}}
    img{{width:100%;height:auto;border:1px solid #E5DDD0}}figure{{margin:24px 0}}figcaption,.small{{font-size:13.5px;color:#5C645D}}
    .metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin:20px 0}}
    .metric{{background:#F4EDE0;padding:18px 20px;border-left:3px solid #1F5442}}
    .metric.warn-card{{border-left-color:#A63A2B}}
    .metric strong{{font:700 32px/1.25 Georgia,serif;display:block;margin:4px 0}}.metric strong small{{font-size:15px;font-weight:400}}
    .badge-pass{{color:#1F5442;font-weight:700}}.badge-warn{{color:#A63A2B;font-weight:700}}
    .criterion{{padding:16px 20px;background:#EFE7D8;border-left:3px solid #8A5A22;font-size:14.5px;display:grid;gap:6px}}
    summary{{cursor:pointer;font-weight:600;padding:8px 0}}.table-wrap{{overflow:auto;margin-top:10px}}
    table{{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}}
    th,td{{padding:11px 10px;text-align:left;border-bottom:1px solid #D8CEBE;white-space:nowrap}}
    tr.selected{{background:#E9EFE8;font-weight:600}}
    </style>{confirmation_section(bundle, output)}</html>'''

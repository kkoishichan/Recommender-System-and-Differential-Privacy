"""Render 100% pure-English NeurIPS-grade figures and monochrome monograph sections (read-only over archived JSONs)."""
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .layout import result_path, results_root


# Monograph palette: matches the page and figure_style (ink, prussian, pine, carmine).
PAPER = "#F3EAD6"
INK = "#111111"
INK2 = "#3A3A3A"
MUTED = "#6A6A66"
GRID = "#E8E6DC"
BLUE = "#0B4F8A"
PINE = "#1F6E4A"
CRIMSON = "#C1121F"
SLATE = "#7A7A72"


def _fig_to_b64(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=220, facecolor=PAPER, bbox_inches="tight", pad_inches=0.18)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return b64encode(buf.getvalue()).decode()


def _img_b64(encoded: str, title: str, takeaway: str, caption: str) -> str:
    return (
        f'<figure class="figure">'
        f'<div class="fig-banner"><span class="fig-banner-title">{title}</span><span class="fig-banner-tag">{takeaway}</span></div>'
        f'<img src="data:image/png;base64,{encoded}" decoding="async" alt="{title} — {caption}"/>'
        f'<figcaption>{caption}</figcaption></figure>'
    )


def _img(path: Path, title: str, takeaway: str, caption: str) -> str:
    encoded = b64encode(path.read_bytes()).decode()
    return _img_b64(encoded, title, takeaway, caption)


_REDRAW_DIR: Path | None = None


def _redraw_archived_figures(outputs: Path) -> Path:
    """Redraw archived figures in the page's house style into a scratch folder; the archives stay untouched."""
    global _REDRAW_DIR
    if _REDRAW_DIR is not None:
        return _REDRAW_DIR
    import atexit, shutil, sys, tempfile
    from . import figure_style

    folder = Path(tempfile.mkdtemp(prefix="lost-movies-page-figures-"))
    atexit.register(shutil.rmtree, folder, True)

    def evidence(out):
        from .evidence_figures import plot_figures
        plot_figures(json.loads((result_path(outputs, "evidence/results.json")).read_text(encoding="utf-8")), out)

    def user_audit(out):
        from .user_audit import plot_user_audit
        plot_user_audit(json.loads((result_path(outputs, "user-audit/results.json")).read_text(encoding="utf-8")), out)

    def history(out):
        from .presentation_figures import plot_history
        plot_history(json.loads((result_path(outputs, "seat-history-v3/results.json")).read_text(encoding="utf-8")), out)

    def gate(out):
        from .presentation_figures import plot_tradeoff
        plot_tradeoff(json.loads((result_path(outputs, "seat-gate-v2/results.json")).read_text(encoding="utf-8")), out / "01-gate-tradeoff")

    def audit(out):
        from .presentation_figures import plot_diagnostics
        plot_diagnostics(json.loads((result_path(outputs, "seat-audit-v2/diagnostics.json")).read_text(encoding="utf-8")), out / "01-swap-outcomes-by-feature")

    figure_style.FOOTNOTES = False
    try:
        for name, draw in (("evidence", evidence), ("user-audit", user_audit), ("seat-history-v3", history),
                           ("seat-gate-v2", gate), ("seat-audit-v2", audit)):
            target = folder / name
            target.mkdir(parents=True, exist_ok=True)
            try:
                draw(target)
            except Exception as error:  # keep the archived image rather than fail the whole page
                print(f"warning: kept the archived {name} figure ({error})", file=sys.stderr)
    finally:
        figure_style.FOOTNOTES = True
    _REDRAW_DIR = folder
    return folder


def _page_image(archived: Path) -> Path:
    fresh = _redraw_archived_figures(results_root(archived)) / archived.parent.name / archived.name
    return fresh if fresh.is_file() else archived


def _ci(stat: dict, digits: int) -> str:
    low, high = stat["ci_95"]
    return f"[{low:+.{digits}f}, {high:+.{digits}f}]"


def _rc():
    from .showcase import figure_font_family

    return {
        "font.family": figure_font_family(),
        "font.size": 12.5,
        "axes.titlesize": 14.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.5,
        "axes.labelweight": "bold",
        "axes.edgecolor": INK,
        "axes.linewidth": 1.3,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }


def _render_confirmation_neurips(bundle: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eps = [row["epsilon"] for row in bundle["by_epsilon"]]
    x = np.arange(len(eps))
    w = 0.28

    def extract(policy, metric):
        means, lo, hi = [], [], []
        for row in bundle["by_epsilon"]:
            s = row["statistics"][policy][metric]
            m, (a, b) = s["mean"], s["ci_95"]
            means.append(m)
            lo.append(max(0.0, m - a))
            hi.append(max(0.0, b - m))
        return np.array(means), np.array([lo, hi])

    with plt.rc_context(_rc()):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5))

        # Panel A: Homepage Recovery
        ax = axes[0]
        m_tf, e_tf = extract("tfidf_joint20", "restored_per_100")
        m_qw, e_qw = extract("qwen_joint20", "restored_per_100")
        ax.bar(x - w / 2, m_tf, w, yerr=e_tf, capsize=4, color="#D6D4CB", edgecolor=INK, linewidth=0.9, error_kw=dict(ecolor=INK2, lw=1.3), label="TF-IDF (Slot-10)")
        ax.bar(x + w / 2, m_qw, w, yerr=e_qw, capsize=4, color=BLUE, edgecolor=INK, linewidth=0.9, error_kw=dict(ecolor=INK, lw=1.4), label="Qwen (Slot-10)")
        for i in range(len(eps)):
            ax.text(x[i] - w / 2, m_tf[i] + e_tf[1, i] + 0.08, f"{m_tf[i]:.2f}", ha="center", va="bottom", fontsize=10, color=INK2, fontweight="bold")
            ax.text(x[i] + w / 2, m_qw[i] + e_qw[1, i] + 0.08, f"{m_qw[i]:.2f}", ha="center", va="bottom", fontsize=10.5, color=BLUE, fontweight="bold")
        ax.axhline(1.0, color=INK, linestyle=":", linewidth=1.2)
        ax.text(2.44, 1.12, "Target ≥ 1.0", ha="right", va="bottom", fontsize=9.8, color=INK2, fontweight="bold")
        ax.set_title("(a) Recovered Lost Films / 100")
        ax.set_xticks(x, [f"ε = {e:g}" for e in eps])
        ax.set_ylim(0, 3.25)
        ax.legend(frameon=False, loc="upper right", fontsize=10)

        # Panel B: Ranking Quality Delta nDCG@10
        ax = axes[1]
        m_hot, e_hot = extract("hot_joint20", "delta_ndcg10")
        m_tf, e_tf = extract("tfidf_joint20", "delta_ndcg10")
        m_qw, e_qw = extract("qwen_joint20", "delta_ndcg10")
        ax.axhspan(-0.0085, -0.003, color=CRIMSON, alpha=0.06)
        ax.axhline(0.0, color=INK, linewidth=1.1)
        ax.axhline(-0.003, color=CRIMSON, linestyle="--", linewidth=1.4)
        ax.text(2.42, -0.00282, "Quality floor (−0.003)", ha="right", va="bottom", fontsize=9.5, color=CRIMSON, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", facecolor=PAPER, edgecolor="none", alpha=0.92), zorder=6)
        ax.errorbar(x - 0.16, m_hot, yerr=e_hot, fmt="s", color=SLATE, markersize=6.5, capsize=4, lw=1.6, label="Popularity")
        ax.errorbar(x, m_tf, yerr=e_tf, fmt="^", color=INK2, markersize=7, capsize=4, lw=1.6, label="TF-IDF")
        ax.errorbar(x + 0.16, m_qw, yerr=e_qw, fmt="o", color=BLUE, markersize=7.5, capsize=4, lw=2.0, label="Qwen")
        ax.set_title("(b) Ranking Quality · ΔnDCG@10")
        ax.set_xticks(x, [f"ε = {e:g}" for e in eps])
        ax.set_ylim(-0.0082, 0.0012)
        ax.legend(frameon=False, loc="lower left", fontsize=9.5, ncol=3)

        # Panel C: Net High-Rating Hits / 100
        ax = axes[2]
        m_tf, e_tf = extract("tfidf_joint20", "delta_hits_per_100")
        m_qw, e_qw = extract("qwen_joint20", "delta_hits_per_100")
        ax.axhline(0.0, color=INK, linewidth=1.1)
        ax.bar(x - w / 2, m_tf, w, yerr=e_tf, capsize=4, color="#D6D4CB", edgecolor=INK, linewidth=0.9, error_kw=dict(ecolor=INK2, lw=1.3), label="TF-IDF")
        ax.bar(x + w / 2, m_qw, w, yerr=e_qw, capsize=4, color=CRIMSON, alpha=0.86, edgecolor=INK, linewidth=0.9, error_kw=dict(ecolor=INK, lw=1.4), label="Qwen")
        for i in range(len(eps)):
            ax.text(x[i] + w / 2, m_qw[i] - e_qw[0, i] - 0.35, f"{m_qw[i]:+.2f}", ha="center", va="top", fontsize=10, color=CRIMSON, fontweight="bold")
        ax.set_title("(c) Net High-Rating Hits / 100")
        ax.set_xticks(x, [f"ε = {e:g}" for e in eps])
        ax.set_ylim(-12.2, 2.2)
        ax.legend(frameon=False, loc="upper left", fontsize=10, ncol=2)

        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=GRID, linewidth=0.9)
            ax.set_axisbelow(True)

        fig.tight_layout(w_pad=2.2)
        return _fig_to_b64(fig)


def _render_v4_evolution_neurips(v4: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specs = [
        ("qwen_joint20", "v1 Mean", SLATE, "s"),
        ("qwen_top2_joint20", "v3 Top-2", BLUE, "D"),
        ("seat10_a3", "v4 Hybrid (α=0.3)", PINE, "o"),
        ("seat10_a5", "v4 Hybrid (α=0.5)", "#55554F", "^"),
        ("seat10_a7", "v4 Hybrid (α=0.7)", "#786238", "v"),
    ]
    with plt.rc_context(_rc()):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6), sharey=True)
        for ax, entry in zip(axes, v4["by_epsilon"], strict=True):
            eps = entry["epsilon"]
            ax.axhspan(0.0, 0.0068, color=PINE, alpha=0.065)
            ax.axhline(0.0, color=INK, linewidth=1.2)
            ax.axhline(-0.003, color=CRIMSON, linestyle="--", linewidth=1.35)
            ax.axvline(1.0, color=MUTED, linestyle=":", linewidth=1.2)
            for key, lbl, col, mk in specs:
                s = entry["statistics"][key]
                rx = s["restored_per_100"]["mean"]
                ny = s["delta_ndcg10"]["mean"]
                lo, hi = s["delta_ndcg10"]["ci_95"]
                ax.errorbar(
                    rx, ny, yerr=[[max(0.0, ny - lo)], [max(0.0, hi - ny)]],
                    fmt=mk, color=col, markersize=8 if key in ("seat10_a3", "qwen_top2_joint20") else 6.5,
                    capsize=4.5, lw=2.0 if key == "seat10_a3" else 1.5,
                    markeredgecolor=PAPER, markeredgewidth=1.0, label=lbl, zorder=4,
                )
            t10 = entry["statistics"]["top10_a3"]
            ax.text(
                0.97, 0.05,
                f"Full Top-10 (no q95; off-scale):\nRec {t10['restored_per_100']['mean']:.2f} | ΔnDCG {t10['delta_ndcg10']['mean']:.3f}\nNet hits {t10['delta_hits_per_100']['mean']:+.1f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9.2,
                color=CRIMSON, bbox=dict(boxstyle="square,pad=0.4", facecolor="#FDF1F1", edgecolor=CRIMSON, lw=1.0),
            )
            ax.set_title(f"ε = {eps:g}" + ("  (Primary)" if eps == 0.5 else ""))
            ax.set_xlabel("Recovered Film Events / 100")
            ax.set_xlim(-0.08, 1.38)
            ax.set_ylim(-0.0056, 0.0064)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color=GRID, linewidth=0.85)
            ax.set_axisbelow(True)

        axes[0].set_ylabel("ΔnDCG@10 vs. Popularity")
        axes[0].text(0.02, 0.94, "Positive mean (ΔnDCG > 0)", transform=axes[0].transAxes, fontsize=9.8, color=PINE, fontweight="bold")
        axes[0].text(0.02, -0.00285, "Quality floor (−0.003)", fontsize=9.2, color=CRIMSON, fontweight="bold")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=5, frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.6)
        return _fig_to_b64(fig)


def _render_funnel_neurips(ev: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row = ev["by_epsilon"][0]["blocks"]["all"]["statistics"]
    p = row["pipeline"]
    stages = [
        "Lost to DP\n(Past #100)",
        "Qwen Recalled\n(Top-100, Δε=0)",
        "Base Ranker\n(Top-10)",
        "Slot-10 Swap\n(v1 Recovered)",
        "Single-Seat\nOracle Bound",
    ]
    vals = [
        p["lost_per_100"]["mean"],
        p["candidate_restored_per_100"]["mean"],
        0.0,
        row["qwen_joint20"]["restored_per_100"]["mean"],
        row["qwen_oracle"]["restored_per_100"]["mean"],
    ]
    cols = [CRIMSON, BLUE, "#B4B2A8", PINE, INK]
    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=(13.6, 5.0))
        y = np.arange(len(stages))[::-1]
        bars = ax.barh(y, vals, height=0.56, color=cols, edgecolor=INK, linewidth=1.0)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(v + 5.5, bar.get_y() + bar.get_height() / 2, f"{v:.2f} / 100", va="center", ha="left", fontsize=13, fontweight="bold", color=INK)
        ax.set_yticks(y, stages)
        ax.set_xlim(0, 345)
        ax.set_xlabel("Future 4–5★ Films per 100 Requests (ε = 0.5)")
        ax.set_title("Two-Stage Exposure Funnel & Homepage Blocking")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)
        fig.tight_layout()
        return _fig_to_b64(fig)


def _render_ablation_neurips(ev: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = ev["by_epsilon"][0]["blocks"]["all"]["statistics"]
    items = [
        ("Popularity · Orig.", "hot_original", SLATE),
        ("Qwen · Orig.", "qwen_original", SLATE),
        ("Qwen · Lexical", "qwen_lexical20", "#8A8880"),
        ("Qwen · Semantic", "qwen_semantic20", "#55554F"),
        ("TF-IDF · Slot-10", "tfidf_joint20", INK2),
        ("Qwen · Margin 0.35", "qwen_joint35", PINE),
        ("Qwen · Margin 0.20", "qwen_joint20", BLUE),
    ]
    y = np.arange(len(items))
    means = [st[k]["restored_per_100"]["mean"] for _, k, _ in items]
    lo = [max(0.0, st[k]["restored_per_100"]["mean"] - st[k]["restored_per_100"]["ci_95"][0]) for _, k, _ in items]
    hi = [max(0.0, st[k]["restored_per_100"]["ci_95"][1] - st[k]["restored_per_100"]["mean"]) for _, k, _ in items]
    cols = [c for _, _, c in items]

    with plt.rc_context(_rc()):
        fig, ax = plt.subplots(figsize=(13.6, 5.0))
        ax.barh(y, means, xerr=[lo, hi], height=0.58, color=cols, edgecolor=INK, linewidth=1.0, capsize=4.5, error_kw=dict(ecolor=INK, lw=1.5))
        ax.axvline(1.0, color=INK, linestyle=":", linewidth=1.3)
        for yi, m, h in zip(y, means, hi, strict=True):
            ax.text(m + h + 0.05, yi, f"{m:.2f}", va="center", ha="left", fontsize=12.5, fontweight="bold", color=INK)
        ax.set_yticks(y, [lbl for lbl, _, _ in items])
        ax.set_xlim(0, 2.15)
        ax.set_xlabel("Recovered Lost 4–5★ Films / 100 Requests (ε = 0.5)")
        ax.set_title("Component Ablation · 117 Users × 100 Draws")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)
        fig.tight_layout()
        return _fig_to_b64(fig)


def confirmation_section_en(bundle: dict, output: Path) -> str:
    entry = next(row for row in bundle["by_epsilon"] if row["epsilon"] == 0.5)
    primary = entry["statistics"]["qwen_joint20"]
    recovered = primary["restored_per_100"]
    quality = primary["delta_ndcg10"]
    hits = primary["delta_hits_per_100"]
    contrast = entry["statistics"]["primary_vs_tfidf_joint20"]["restored_per_100"]
    bounds = [row["delta_ndcg10"]["ci_95"][0] for row in bundle["predeclared_interval_stability"]]
    labels = {
        "hot_original": "Popularity · Original",
        "hot_joint20": "Popularity · Slot-10",
        "tfidf_original": "TF-IDF · Original",
        "tfidf_joint20": "TF-IDF · Slot-10",
        "qwen_original": "Qwen · Original",
        "qwen_joint20": "Qwen · Slot-10 (Primary)",
    }
    rows = []
    for setting in bundle["by_epsilon"]:
        for key in bundle["policy_labels"]:
            s = setting["statistics"][key]
            hl = ' class="selected"' if setting["epsilon"] == 0.5 and key == "qwen_joint20" else ""
            rows.append(
                f"<tr{hl}><td>{setting['epsilon']:g}</td><td>{labels.get(key, key)}</td>"
                f"<td>{s['restored_per_100']['mean']:.3f}</td>"
                f"<td>{s['delta_ndcg10']['mean']:+.6f}</td>"
                f"<td>{_ci(s['delta_ndcg10'], 6)}</td>"
                f"<td>{s['delta_hits_per_100']['mean']:+.3f}</td>"
                f"<td>{s['swaps_per_100']['mean']:.1f}%</td></tr>"
            )
    fig_b64 = _render_confirmation_neurips(bundle)
    return f'''<section class="graph-band" id="confirmation" aria-labelledby="confirmation-title">
      <div class="band-inner">
        <header class="sec-header">
          <span class="sec-num"><b>04</b><span>Held-out audit</span></span>
          <div>
            <h2 class="sec-title" id="confirmation-title">Sealed Audit on <em>{bundle['evaluation_users']} Unseen Users</em></h2>
            <p class="sec-deck">The rules were frozen before this test, then run once on {bundle['evaluation_users']} viewers the model had never seen.</p>
          </div>
        </header>

        <div class="kpi-3" style="margin-top:0;margin-bottom:28px">
          <div>
            <span class="stat-idx">Recovered / 100 (ε = 0.5)</span>
            <strong class="kpi-3-val is-accent">{recovered['mean']:.2f}</strong>
            <span class="muted-note">95% CI [{recovered['ci_95'][0]:.2f}, {recovered['ci_95'][1]:.2f}]</span>
          </div>
          <div>
            <span class="stat-idx">Ranking Quality · ΔnDCG@10</span>
            <strong class="kpi-3-val is-signal">{quality['mean']:+.5f}</strong>
            <span class="muted-note">95% CI {_ci(quality, 5)}; lower bound fails −0.003</span>
          </div>
          <div>
            <span class="stat-idx">Net High-Rating Hits / 100</span>
            <strong class="kpi-3-val is-signal">{hits['mean']:+.2f}</strong>
            <span class="muted-note">95% CI {_ci(hits, 2)}</span>
          </div>
        </div>

        <p class="muted-note">Qwen − TF-IDF recovery: {contrast['mean']:+.3f}/100, paired 95% CI {_ci(contrast, 3)}. The interval includes zero; the observed relative gain is not conclusive evidence of superiority. The quality interval also crosses −0.003: failure to meet the tolerance is not proof that the true loss exceeds it.</p>
        {_img_b64(fig_b64, "Figure 1 · Held-out confirmation on 121 new viewers", "Recovery observed; joint target not met", "Bars show 95% intervals. Frozen v1, 121 users × 20 noise releases; separate from calibration.")}

        <details class="fold">
          <summary>All six policies at three privacy budgets</summary>
          <div class="fold-inner">
            <div class="table-wrap"><table><thead><tr><th>ε</th><th>Policy</th><th>Rec/100</th><th>ΔnDCG@10</th><th>95% CI</th><th>Net Hits</th><th>Swaps</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
          </div>
        </details>
      </div>
    </section>'''


def exploration_section_en(outputs: Path) -> str:
    v3_dir = result_path(outputs, "seat-history-v3")
    if not (v3_dir / "results.json").is_file():
        return ""
    v3 = json.loads((v3_dir / "results.json").read_text(encoding="utf-8"))
    v3_p = v3["by_epsilon"][0]
    ev = v3_p["recovery_events"]
    s_v3 = v3_p["statistics"]["qwen_top2_joint20"]
    v4_dir = result_path(outputs, "seat-hybrid-v4")
    v4 = json.loads((v4_dir / "results.json").read_text(encoding="utf-8"))
    v4_p = v4["by_epsilon"][0]
    s_a3 = v4_p["statistics"]["seat10_a3"]
    s_t10 = v4_p["statistics"]["top10_a3"]

    rows = []
    for entry in v4["by_epsilon"]:
        for policy, label in (
            ("qwen_joint20", "v1 · Pure-Text (5-film mean)"),
            ("qwen_top2_joint20", "v3 · Multi-Interest (Top-2)"),
            ("seat10_a3", "v4 · Prior-Aware Hybrid (α = 0.3)"),
            ("seat10_a5", "v4 · Prior-Aware Hybrid (α = 0.5)"),
            ("seat10_a7", "v4 · Prior-Aware Hybrid (α = 0.7)"),
            ("top10_a3", "Whole-home strategy (α = 0.3; no q95 gate)"),
        ):
            s = entry["statistics"][policy]
            d = s["delta_ndcg10"]
            hl = ' class="selected"' if policy == "seat10_a3" and entry["epsilon"] == 0.5 else ""
            rows.append(
                f"<tr{hl}><td>{entry['epsilon']:g}</td><td>{label}</td>"
                f"<td>{s['restored_per_100']['mean']:.3f}</td>"
                f"<td>{d['mean']:+.5f} {_ci(d, 5)}</td>"
                f"<td>{s['delta_hits_per_100']['mean']:+.2f} {_ci(s['delta_hits_per_100'], 2)}</td>"
                f"<td>{s['swaps_per_100']['mean']:.1f}%</td></tr>"
            )
    groups = []
    for key, label in (("low_Q1_Q2", "Diverse-taste users (Q1–Q2)"), ("high_Q4_Q5", "Focused-taste users (Q4–Q5)")):
        g = v3_p["history_groups"][key]
        b, a = g["policies"]["qwen_joint20"], g["policies"]["qwen_top2_joint20"]
        groups.append(
            f"<li><strong>{label}</strong> ({g['users']} users): recoveries {b['recovery_events']} → {a['recovery_events']}; "
            f"net hits {b['net_high_hits_vs_same_candidates']:+d} → {a['net_high_hits_vs_same_candidates']:+d}.</li>"
        )

    fig_b64 = _render_v4_evolution_neurips(v4)
    return f'''<section class="graph-band" id="exploration" aria-labelledby="exploration-title" data-confirmation-evaluated="false">
      <div class="band-inner">
        <header class="sec-header">
          <span class="sec-num"><b>05</b><span>Evolution</span></span>
          <div>
            <h2 class="sec-title" id="exploration-title">Method Evolution: <em>v1 → v3 Top-2 → v4 Hybrid</em></h2>
            <p class="sec-deck">Two hypotheses explored on 117 calibration viewers only: match each film to the two closest favourites, then blend in the released noisy popularity and genre prior. No independent confirmation of v3/v4.</p>
          </div>
        </header>

        <div class="kpi-3" style="margin-top:0;margin-bottom:28px">
          <div>
            <span class="stat-idx">v3 · Top-2 Interests (ε = 0.5)</span>
            <strong class="kpi-3-val is-accent">{s_v3['restored_per_100']['mean']:.2f} / 100</strong>
            <span class="muted-note">{ev['new_recovery']} new events; {ev['lost_recovery']} original events lost. Paired differences from v1 include zero.</span>
          </div>
          <div>
            <span class="stat-idx">v4 · Hybrid Slot-10 (α = 0.3, ε = 0.5)</span>
            <strong class="kpi-3-val is-pine">{s_a3['restored_per_100']['mean']:.3f} / 100</strong>
            <span class="muted-note">Below the 1/100 recovery target. ΔnDCG {s_a3['delta_ndcg10']['mean']:+.6f}, 95% CI {_ci(s_a3['delta_ndcg10'], 6)}.</span>
          </div>
          <div>
            <span class="stat-idx">Whole-home comparison (ε = 0.5)</span>
            <strong class="kpi-3-val is-signal">{s_t10['delta_hits_per_100']['mean']:+.1f} hits</strong>
            <span class="muted-note">Also removes q95 eligibility. This does not isolate the effect of unlocking seats 1–9.</span>
          </div>
        </div>

        {_img_b64(fig_b64, "Figure 2 · From v1 to the prior-aware hybrid", "Quality means improve; recovery declines", "117 calibration users × 100 shared releases. All v4 α=0.3 quality intervals include zero; its joint target is unmet at every budget.")}

        <details class="fold">
          <summary>Full table and supplementary figures</summary>
          <div class="fold-inner">
            <div class="table-wrap"><table><thead><tr><th>ε</th><th>Method</th><th>Rec/100</th><th>ΔnDCG@10 [95%]</th><th>Net Hits [95%]</th><th>Swaps</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
            <div class="plates-grid-2">
              {_img(_page_image(v3_dir / "01-history-tradeoff.png"), "Supp. A · Multi-Interest Top-2 vs. 5-Film Mean", "Observed loss decreases", "Calibration point estimates improve; paired differences from v1 include zero. No independent confirmation.")}
              {_img(_page_image(result_path(outputs, "seat-gate-v2/01-gate-tradeoff.png")), "Supp. B · Veto-Only Gate Ablation (v2)", "All drop below 1.0/100", "The three preregistered veto gates did not meet both targets on calibration.")}
            </div>
            {_img(_page_image(result_path(outputs, "seat-audit-v2/01-swap-outcomes-by-feature.png")), "Supp. C · Pre-Decision Feature Quintiles (ε = 0.5)", "Error diagnosis", "Swap gain/loss rates binned by challenger & incumbent pre-decision signals.")}
            <ul class="clean-list">{''.join(groups)}</ul>
          </div>
        </details>
      </div>
    </section>'''


def evidence_gallery_en(evidence_dir: Path, user_audit_dir: Path | None, agreement_dir: Path | None) -> str:
    ev = json.loads((evidence_dir / "results.json").read_text(encoding="utf-8"))
    slides = [
        ("Fig. 3 · Funnel", _img_b64(_render_funnel_neurips(ev), "Fig. 3 · Two-Stage Exposure Funnel", "Homepage blocking (42.5 → 0.00)", "Of 284.9 lost films, plot recall returns 42.5 to the pool; the original ranker shows none, the seat-10 swap shows one.")),
        ("Fig. 4 · Ablation", _img_b64(_render_ablation_neurips(ev), "Fig. 4 · Component Ablation", "Compare retrieval and ranking", "Calibration recovery per 100 requests across popularity, TF-IDF, and Qwen at ε = 0.5; intervals quantify uncertainty.")),
        ("Fig. 5 · Stability", _img(_page_image(evidence_dir / "03-noise-stability.png"), "Fig. 5 · 100-Draw Noise Stability", "20 vs. 80 fresh seeds", "Recovery and ΔnDCG@10 stability across initial 20, extra 80, and pooled 100 Laplace draws.")),
        ("Fig. 6 · Oracle", _img(_page_image(evidence_dir / "04-cost-and-bound.png"), "Fig. 6 · Displacement & Oracle Bound", "Ceiling 29.15 / 100", "Per-request swap accounting (gained vs. lost hits) and hindsight single-seat upper bound.")),
        ("Fig. 7 · Recall@100", _img(_page_image(evidence_dir / "05-privacy-interaction.png"), "Fig. 7 · Clean vs. Noisy Recall@100", "Privacy interaction", "How text-based candidate retrieval interacts with Laplace noise across ε ∈ {0.5, 1, 2}.")),
    ]
    if user_audit_dir is not None and (user_audit_dir / "01-user-outcomes.png").is_file():
        slides.append(("Fig. 8 · Per-User", _img(_page_image(user_audit_dir / "01-user-outcomes.png"), "Fig. 8 · Per-User Gain/Loss Distribution", "117 calibration users", "Individual-level exposure gains versus displacement losses across all 117 calibration users.")))

    tabs_html = "".join(
        f'<button type="button" data-plate-idx="{i}" aria-pressed="{"true" if i == 0 else "false"}">{label}</button>'
        for i, (label, _) in enumerate(slides)
    )
    plates_html = "".join(
        html.replace('<figure class="figure">', '<figure class="figure plate-slide">', 1)
        for _, html in slides
    )
    return f'''<section class="graph-band" id="research" aria-labelledby="research-title">
      <div class="band-inner">
        <header class="sec-header">
          <span class="sec-num"><b>06</b><span>Figures</span></span>
          <div>
            <h2 class="sec-title" id="research-title">Supporting figures</h2>
            <p class="sec-deck">The figures behind the results.</p>
          </div>
        </header>
        <div class="carousel-bar">
          <div class="carousel-tabs" role="tablist" aria-label="Mechanism figures">{tabs_html}</div>
          <div class="carousel-nav">
            <button type="button" id="plate-prev">← Prev</button>
            <span class="carousel-counter" id="plate-counter">01 / {len(slides):02d}</span>
            <button type="button" id="plate-next">Next →</button>
          </div>
        </div>
        <div class="plate-stack-stage">
          <div class="plate-stack" id="plate-carousel">{plates_html}</div>
        </div>
      </div>
    </section>'''

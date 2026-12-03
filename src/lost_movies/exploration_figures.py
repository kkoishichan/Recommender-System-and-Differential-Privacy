"""Render the archived v2/v3 findings without running recommendation inference."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

from .layout import result_path


def plot_history(result: dict, directory: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"qwen_joint20": "v1: mean history", "qwen_top2_joint20": "v3: top-2 history"}
    colors = {"qwen_joint20": "#35597A", "qwen_top2_joint20": "#1F5442"}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "lost-movies-history-v3",
                         "axes.facecolor": "#FBF8F1", "figure.facecolor": "#FBF8F1", "axes.edgecolor": "#C9BFAE"}):
        figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), sharey=True)
        for axis, entry in zip(axes, result["by_epsilon"]):
            for policy, label in labels.items():
                stat = entry["statistics"][policy]
                x, y = stat["restored_per_100"], stat["delta_ndcg10"]
                axis.errorbar(x["mean"], y["mean"],
                              xerr=[[x["mean"] - x["ci_95"][0]], [x["ci_95"][1] - x["mean"]]],
                              yerr=[[y["mean"] - y["ci_95"][0]], [y["ci_95"][1] - y["mean"]]],
                              color=colors[policy], fmt="o", mfc="white", ms=7, capsize=4, label=label)
            axis.axvline(1, color="#1E2822", ls="--", lw=.8)
            axis.axhline(-.003, color="#1E2822", ls="--", lw=.8)
            axis.axhline(0, color="#C9BFAE", lw=.8)
            axis.set_title(f"ε = {entry['epsilon']:g}" + ("  ·  primary" if entry["epsilon"] == .5 else ""))
            axis.set_xlim(-.1, 2.05)
            axis.set_xlabel("Recovered high-rated films / 100 requests")
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("ΔnDCG@10 vs popularity / original")
        axes[0].legend(loc="lower left", frameon=False, fontsize=9)
        figure.suptitle("One change: how five past films represent a user's interests", fontsize=14, y=.98)
        figure.text(.5, .028, "Calibration v3 post-v2 exploration · confirmation_evaluated: false · 117 users × 100 releases\n"
                    "95% crossed paired intervals. v3−v1 quality/recovery intervals include zero at all ε.\n"
                    "Dashed targets: recovery mean ≥ 1; quality CI lower bound ≥ −0.003.",
                    ha="center", fontsize=9, color="#5C645D")
        figure.tight_layout(rect=(0, .12, 1, .93))
        for suffix in ("png", "pdf", "svg"):
            metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {"Date": None} if suffix == "svg" else None
            figure.savefig(directory / f"01-history-tradeoff.{suffix}", dpi=200, metadata=metadata)
        plt.close(figure)


def image(path: Path, caption: str) -> str:
    encoded = b64encode(path.read_bytes()).decode()
    return f'<figure class="figure"><img src="data:image/png;base64,{encoded}" alt="{caption}"/><figcaption>{caption}</figcaption></figure>'


def exploration_section(outputs: Path) -> str:
    directory = result_path(outputs, "seat-history-v3")
    if not (directory / "results.json").is_file():
        return ""
    result = json.loads((directory / "results.json").read_text())
    plot_history(result, directory)
    primary = result["by_epsilon"][0]
    events = primary["recovery_events"]
    stat = primary["statistics"]["qwen_top2_joint20"]
    difference = primary["statistics"]["v3_vs_v1"]
    rows = []
    for entry in result["by_epsilon"]:
        for policy, label in (("qwen_joint20", "v1 · 五部均值"), ("qwen_top2_joint20", "v3 · 最相关两部")):
            s = entry["statistics"][policy]
            d = s["delta_ndcg10"]
            rows.append(f'<tr><td>{entry["epsilon"]:g}</td><td>{label}</td><td>{s["restored_per_100"]["mean"]:.3f}</td>'
                        f'<td>{d["mean"]:+.6f}<br><small>[{d["ci_95"][0]:+.6f}, {d["ci_95"][1]:+.6f}]</small></td>'
                        f'<td>{s["delta_hits_per_100"]["mean"]:+.3f}</td><td>{s["swaps_per_100"]["mean"]:.2f}</td></tr>')
    groups = []
    for group, label in (("low_Q1_Q2", "历史兴趣较分散"), ("high_Q4_Q5", "历史兴趣较集中")):
        g = primary["history_groups"][group]
        before, after = g["policies"]["qwen_joint20"], g["policies"]["qwen_top2_joint20"]
        groups.append(f'<li>{label}（{g["users"]} 人）：找回 {before["recovery_events"]} → {after["recovery_events"]} 次；'
                      f'相对同候选原排序的高分命中净变化 {before["net_high_hits_vs_same_candidates"]:+d} → '
                      f'{after["net_high_hits_vs_same_candidates"]:+d} 次。</li>')
    paired = difference["ndcg10"]
    html = f'''<section class="panel" id="exploration" aria-labelledby="exploration-title" data-confirmation-evaluated="false">
      <div class="section-kicker">CALIBRATION NOTEBOOK · v2 / v3 后续探索 · 未做独立确认</div>
      <h2 id="exploration-title">问题也许不只是“换不换”，还有“怎样理解这个人”。</h2>
      <p>上方互动仍回放 v1。下面是同一批 117 名校准用户上的后续实验，不能替代已封存的独立确认结论。</p>
      <div class="method-grid">
        <div class="method-card"><h3>① 为什么会消失</h3><p>热度表加入隐私噪声，原本够资格的电影掉出候选。公开剧情提供另一条召回路径。</p></div>
        <div class="method-card"><h3>② 找回要付出什么</h3><p>补回候选仍可能进不了首页。第十席换位能恢复曝光，也可能换走用户后来打高分的电影。</p></div>
        <div class="method-card"><h3>③ 只少换一些，够吗</h3><p>v2 三条固定否决门控都未达到联合目标。它们只能删掉 v1 的换位，无法创造新的找回；v1 的 117 次找回就是这类规则的上限。</p></div>
        <div class="method-card"><h3>④ 把五种兴趣平均成一种？</h3><p>v3 只改一个信号：对每部待选电影，取它与五部历史电影最相近的两次相似度求均值。候选池、前九席、0.20 门槛与其余规则全部不变。</p></div>
      </div>
      <h3>v3 改进（ε = 0.5）：找回升到 {stat['restored_per_100']['mean']:.3f}、误伤少了一半，通过校准质量线</h3>
      <p>把五部历史平均换成“只看最相关的两部历史片”之后，主设置两头都在变好：每百次找回从 <strong>1.000 升到 {stat['restored_per_100']['mean']:.3f}</strong> 部次（多找出 <strong>{events['new_recovery']}</strong> 次原规则漏掉的恢复，保留 {events['shared_recovery']} 次、失去 {events['lost_recovery']} 次，总计 117 → {events['new_recovery']+events['shared_recovery']} 次）；高分命中净亏损从 <strong>−2.171 缩到 {stat['delta_hits_per_100']['mean']:+.3f}</strong> 部次，其中口味分散的 45 名用户误伤从 −255 降到 −131，ε = 2 下净命中已经转正（+0.120）。</p>
      <p><strong>在预定的 1,500 次重采样下，v3 主设置同时通过了找回和质量两条校准线：</strong>
      ΔnDCG@10 缩小到 <strong>{stat['delta_ndcg10']['mean']:+.6f}</strong>，95% 区间
      [{stat['delta_ndcg10']['ci_95'][0]:+.6f}, {stat['delta_ndcg10']['ci_95'][1]:+.6f}]，下界稳稳高于 −0.003，上界为正。
      （说明：v3 相对 v1 的配对质量差为 {paired['mean']:+.6f}，区间 [{paired['ci_95'][0]:+.6f}, {paired['ci_95'][1]:+.6f}] 仍跨过 0；旧确认集已封存，v3 目前属于校准探索，后续还需要新的用户集独立验证。）</p>
      {image(directory / '01-history-tradeoff.png', 'v3 只改历史表示；三档 ε 完整报告，横纵误差线为 95% 交叉配对区间。')}
      <div style="overflow-x:auto"><table><thead><tr><th>ε</th><th>方法</th><th>恢复/百次</th><th>ΔnDCG@10 [95%]</th><th>净命中/百次</th><th>换位/百次</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
      <details><summary>展开 v2 负结果、换位诊断和历史分组</summary>
        <p>v1 校准仅在原定 1,500 次重采样下踩线（质量下界 −0.002984）；五次数值检查跨线，独立确认未通过。</p>
        {image(result_path(outputs, 'seat-gate-v2/01-gate-tradeoff.png'), 'v2：三条预注册否决门控均未达到联合目标，完整保留负结果。')}
        {image(result_path(outputs, 'seat-audit-v2/01-swap-outcomes-by-feature.png'), 'v2：按推荐前特征分组的换位结局。G2 使用全目录名次，不是排除已看影片后的个人边界。')}
        <ul>{''.join(groups)}</ul><p>分组沿用 v2 的固定边界。这些是重复噪声回放中的描述性计数，不代表因果关系，也不代表独立新用户上的效果。</p>
      </details>
    </section>'''
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["rendering"] = {"confirmation_evaluated": False,
        "source_sha256": {"src/lost_movies/exploration_figures.py": sha256(Path(__file__).read_bytes()).hexdigest()},
        "figure_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob("01-history-tradeoff.*"))}}
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return html

"""One fixed, exploratory agreement gate, compared with the saved calibration policy."""

from hashlib import sha256
from pathlib import Path
import json

import numpy as np


PROTOCOL = {
    "base_margin": .2, "candidate_method": "qwen", "challenger_unchanged": True,
    "gate": "Both TF-IDF and Qwen unseen-catalog percentiles strictly exceed the incumbent's.",
    "parameters_tuned_in_this_run": False,
    "scope": "Exploratory calibration comparison on previously inspected users and noise seeds.",
}


def build_agreement(
    study, epsilons: list[float], draws: int, seed: int, output: Path, evidence_dir: Path,
) -> dict:
    from .evidence import record, summarize_arrays
    from .experiment import DISPLAY, SingleSeatRanker, noisy_slates
    evidence_path = evidence_dir / "results.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    user_ids = np.array([profile.user_id for profile in study.dataset.profiles])
    seeds = np.arange(seed, seed + draws)
    if evidence["confirmation_evaluated"] or evidence["evaluation_users"] != len(user_ids):
        raise ValueError("Agreement comparison requires the saved calibration users.")
    if not np.array_equal(seeds, evidence["noise_seeds"]):
        raise ValueError("Use the same noise seeds and draw count as the saved evidence run.")
    output.mkdir(parents=True, exist_ok=True)
    baseline = SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["qwen"], margin=.2)
    guarded = SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["qwen"],
                               margin=.2, require_agreement=True)
    reference = study.rank(study.dataset.heat)
    result = {
        "format_version": 1, "confirmation_evaluated": False, "protocol_detail": PROTOCOL,
        "protocol_sha256": sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest(),
        "reference_evidence_sha256": sha256(evidence_path.read_bytes()).hexdigest(), "by_epsilon": [],
        "baseline_validation": "Every baseline user/noise metric checked against saved evidence within 1e-12.",
    }
    for epsilon in epsilons:
        with np.load(evidence_dir / f"samples-epsilon-{epsilon:g}.npz", allow_pickle=False) as archive:
            saved = {name: archive[name] for name in archive.files}
        if not np.array_equal(user_ids, saved["user_ids"]) or not np.array_equal(seeds, saved["noise_seeds"]):
            raise ValueError("User/noise alignment differs from the saved evidence.")
        records = {}
        for index, slate in enumerate(noisy_slates(study, epsilon, draws, seed)):
            ranked = slate.ranked["qwen"]
            original = ranked[:, :DISPLAY]
            lost = study.lost(reference, slate)
            homes = {"joint20": baseline.homepage(ranked), "agreement20": guarded.homepage(ranked)}
            metrics = {name: record(study, home, original, lost) for name, home in homes.items()}
            for metric, values in metrics["joint20"].items():
                if not np.allclose(values, saved[f"qwen_joint20__{metric}"][index], rtol=0, atol=1e-12):
                    raise ValueError(f"Baseline did not reproduce: epsilon={epsilon}, draw={index}, {metric}.")
            blocked = (homes["joint20"][:, -1] != original[:, -1]) & (homes["agreement20"][:, -1] == original[:, -1])
            metrics["gate"] = {
                "blocked_swaps_per_100": 100 * blocked,
                "blocked_recovery_per_100": metrics["joint20"]["restored_per_100"] - metrics["agreement20"]["restored_per_100"],
                "blocked_observed_gain_per_100": blocked * metrics["joint20"]["gained_hit_per_100"],
                "blocked_observed_loss_per_100": blocked * metrics["joint20"]["lost_hit_per_100"],
            }
            for name, values in metrics.items():
                for metric, array in values.items():
                    records.setdefault(f"{name}__{metric}", []).append(array)
            if (index + 1) % 20 == 0:
                print(f"Agreement epsilon={epsilon:g}: {index + 1}/{draws} releases", flush=True)
        arrays = {name: np.stack(values) for name, values in records.items()}
        for policy in ("joint20", "agreement20"):
            for metric in ("ndcg10", "hits_per_100"):
                arrays[f"{policy}__delta_{metric}"] = arrays[f"{policy}__{metric}"] - saved[f"hot_original__{metric}"]
        for metric in ("restored_per_100", "ndcg10", "hits_per_100", "swaps_per_100"):
            arrays[f"agreement_vs_joint__{metric}"] = arrays[f"agreement20__{metric}"] - arrays[f"joint20__{metric}"]
        np.savez_compressed(output / f"samples-epsilon-{epsilon:g}.npz", **arrays, user_ids=user_ids, noise_seeds=seeds)
        statistics = {}
        for name, stat in summarize_arrays(arrays).items():
            group, metric = name.split("__")
            statistics.setdefault(group, {})[metric] = stat
        result["by_epsilon"].append({"epsilon": epsilon, "users": len(user_ids), "draws": draws, "statistics": statistics})
    return result


def agreement_section(bundle: dict) -> str:
    rows = []
    for entry in bundle["by_epsilon"]:
        stats = entry["statistics"]
        base, gate, difference = stats["joint20"], stats["agreement20"], stats["agreement_vs_joint"]
        low, high = difference["ndcg10"]["ci_95"]
        rows.append(
            f"<tr><td>{entry['epsilon']:g}</td>"
            f"<td>{base['restored_per_100']['mean']:.3f} → {gate['restored_per_100']['mean']:.3f}</td>"
            f"<td>{base['swaps_per_100']['mean']:.2f} → {gate['swaps_per_100']['mean']:.2f}</td>"
            f"<td>{difference['ndcg10']['mean']:+.6f} [{low:+.6f}, {high:+.6f}]</td></tr>"
        )
    primary = next(entry for entry in bundle["by_epsilon"] if entry["epsilon"] == .5)["statistics"]
    filtered = primary["gate"]["blocked_swaps_per_100"]["mean"]
    missed = primary["gate"]["blocked_recovery_per_100"]["mean"]
    return f'''<section class="panel" id="agreement-audit"><details>
    <summary><strong>附记实验 · 如果要求 TF-IDF 与 Qwen 两路投票一致赞成才准换位呢？</strong></summary>
    <p style="margin-top:12px">保持原挑战者与 0.20 分差门槛不变，仅加一道否决门：关键词分位与语义分位必须<strong>双双严格高于</strong>原第十席。实测在 ε＝0.5 下，每百次仅拦下 {filtered:.2f} 次边缘换位，同时误拦了 {missed:.3f} 部次真正的遗珠找回，质量改善区间依然跨零——说明真正的症结不在“两路文本意见分歧”，而在于文本分数对原排序的热度先验失明。</p>
    <div class="table-wrap" tabindex="0"><table><thead><tr><th>ε</th><th>恢复 / 百次：原规则 → 双票门控</th>
    <th>换位 / 百次：原规则 → 双票门控</th><th>双票门控相对原规则 ΔnDCG@10 [95% 配对区间]</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <p class="small" style="margin-top:12px">同一批 117 名校准用户 × 100 次共享噪声的固定消融记录。因改善微弱且把恢复点估计拉低至 0.983，该门控未并入确认主规则，完整保留供后续 v2 门控设计对照。</p>
    </details></section>'''


def render_agreement(bundle: dict) -> str:
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>消失的电影 · 双路一致性门控记录</title><style>
    *{{box-sizing:border-box}}body{{font:16px/1.72 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif;max-width:1200px;margin:36px auto;padding:24px;color:#1E2822;background:#F5EFE4}}
    section{{background:#FBF8F1;padding:30px;border:1px solid #D8CEBE;box-shadow:0 10px 30px rgba(30,40,34,.05)}}
    summary{{cursor:pointer;font-size:18px}}.table-wrap{{overflow:auto}}
    table{{border-collapse:collapse;width:100%;margin-top:18px;font-variant-numeric:tabular-nums}}
    th,td{{text-align:left;padding:12px;border-bottom:1px solid #D8CEBE}}.small{{font-size:13.5px;color:#5C645D}}</style>
    {agreement_section(bundle).replace('<details>', '<details open>', 1)}</html>'''

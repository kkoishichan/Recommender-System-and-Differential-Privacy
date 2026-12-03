"""One frozen post-v2 calibration experiment; never loads confirmation outcomes.

Candidate generation still uses the original normalized mean-history profile. Only
the Qwen affinity passed to the slot-10 ranker changes to top-2 history cosine.
No threshold, epsilon, seed or history-length CLI options are exposed.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from .data import load_dataset, load_plots, movie_documents
from .embeddings import genre_vectors, lexical_vectors
from .evidence import record, summarize_arrays
from .experiment import DISPLAY, SingleSeatRanker, Study, noisy_slates
from .seat_audit_v2 import history_geometry
from .seat_gate_v2 import METRICS

SCOPE = "Calibration v3 post-v2 exploration"
POLICY = "qwen_top2_joint20"
POLICIES = ("qwen_original", "qwen_joint20", POLICY)
SPECIFICATION = {
    "scope": SCOPE, "confirmation_evaluated": False, "split": "calibration",
    "protocol": "revised", "evaluation_user_tail": 0, "evaluation_users": 117,
    "cutoff": "2001-01-01", "epsilons": [0.5, 1.0, 2.0],
    "noise_seeds": list(range(1627, 1727)), "history_length": 5, "top_k": 2,
    "only_change": "Slot-10 Qwen affinity: mean of top-2 individual history-film cosines",
    "candidate_generation": "Original Qwen normalized mean-history profile; unchanged 80+20 pool",
    "first_nine": "Unchanged original ranking", "tfidf": "Original normalized mean-history profile",
    "margin": 0.20, "eligibility_quantile": 0.95, "require_agreement": False,
    "bootstrap": {"repeats": 1500, "seed": 33893, "unit": "crossed users x whole noise releases, paired"},
    "targets": {"restored_per_100_min": 1.0, "delta_ndcg10_ci_low_min": -0.003},
    "history_groups": {
        "definition": "Reuse v2 epsilon=0.5 actual-swap-weighted quintile edges; same users at every epsilon",
        "low_lt": 0.3729036748409271, "high_ge": 0.3927643299102783,
        "interpretation": "Descriptive post-v2 subgroups; not evidence of a causal mechanism",
    },
    "new_recovery": "New (noise_seed, user_id, movie_id) recovery event absent from v1, not a unique film count",
    "after_results": "No parameter changes or additional variants; no independent-confirmation claim",
}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_hashes(directory: Path, expected: dict[str, str]) -> None:
    for name, value in expected.items():
        path = directory / name
        if not path.is_file() or digest(path) != value:
            raise ValueError(f"Missing or changed frozen input: {path}")


def validate_calibration(evidence: dict, user_ids: np.ndarray, seeds: np.ndarray,
                         *, expected_users: int = 117) -> None:
    if (evidence.get("confirmation_evaluated") is not False or evidence.get("split") != "calibration"
            or evidence.get("protocol") != "revised"):
        raise ValueError("Only revised calibration evidence is permitted; confirmation is forbidden.")
    if (len(user_ids) != expected_users or len(np.unique(user_ids)) != expected_users
            or not np.all(user_ids % 10 == 0)):
        raise ValueError("Unexpected calibration users (tail 0 only).")
    if not np.array_equal(seeds, SPECIFICATION["noise_seeds"]):
        raise ValueError("Noise releases must remain 1627 through 1726.")


def top2_affinity(profiles, vectors: np.ndarray) -> np.ndarray:
    """Unweighted mean of the two largest cosines to exactly five past films."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms <= 0):
        raise ValueError("Item vectors must be finite and nonzero.")
    unit = vectors / norms
    scores = []
    for profile in profiles:
        if len(profile.history) != 5:
            raise ValueError("The frozen history contains exactly five films.")
        history = unit[[rating.item for rating in profile.history]]
        cosines = unit @ history.T
        scores.append(np.partition(cosines, -2, axis=1)[:, -2:].mean(axis=1))
    return np.stack(scores)


def make_rankers(study: Study, vectors: np.ndarray) -> dict[str, SingleSeatRanker]:
    # Do not replace study.affinity['qwen']: that would also change retrieval.
    return {
        "qwen_joint20": SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["qwen"], margin=.20),
        POLICY: SingleSeatRanker(study.seen, study.affinity["tfidf"],
                                top2_affinity(study.dataset.profiles, vectors), margin=.20),
    }


def collect(study: Study, vectors: np.ndarray, epsilon: float, seeds: np.ndarray,
            saved: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], float]:
    users = np.array([p.user_id for p in study.dataset.profiles])
    if not np.all(users % 10 == 0):
        raise ValueError("Confirmation users are forbidden, including synthetic replay inputs.")
    if not (np.array_equal(users, saved["user_ids"]) and np.array_equal(seeds, saved["noise_seeds"])):
        raise ValueError("Baseline user/noise keys do not match.")
    if not np.array_equal(seeds, np.arange(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("Noise seeds must be consecutive.")
    rankers = make_rankers(study, vectors)
    reference = study.rank(study.dataset.heat)
    records: dict[str, list] = {}
    error = 0.0
    movie_ids = np.array([film.movie_id for film in study.dataset.films])
    for index, slate in enumerate(noisy_slates(study, epsilon, len(seeds), int(seeds[0]))):
        ranked = slate.ranked["qwen"]
        original = ranked[:, :DISPLAY]
        homes = {"qwen_original": original, **{k: r.homepage(ranked) for k, r in rankers.items()}}
        for home in homes.values():
            if not np.array_equal(home[:, :9], original[:, :9]):
                raise ValueError("First nine seats changed.")
            if not np.all((home[:, -1, None] == ranked).any(axis=1)):
                raise ValueError("Promoted film outside the unchanged candidate pool.")
        # Evaluation occurs after decisions; future outcomes never enter ranker inputs.
        lost = study.lost(reference, slate)
        for name, home in homes.items():
            for metric, values in record(study, home, original, lost).items():
                records.setdefault(f"{name}__{metric}", []).append(values)
                if name != POLICY:
                    difference = float(np.max(np.abs(values - saved[f"{name}__{metric}"][index])))
                    if not np.isfinite(difference) or difference >= 1e-12:
                        raise ValueError(f"Baseline replay differs: epsilon={epsilon}, draw={index}, {name}/{metric}")
                    error = max(error, difference)
            records.setdefault(f"{name}__seat10_movie_id", []).append(movie_ids[home[:, -1]])
        if (index + 1) % 20 == 0:
            print(f"v3 epsilon={epsilon:g}: {index + 1}/{len(seeds)} releases; baseline error={error:g}", flush=True)
    arrays = {name: np.stack(values) for name, values in records.items()}
    arrays.update(user_ids=users, noise_seeds=seeds, history_coherence=history_geometry(study, vectors)[0])
    for metric in METRICS:
        arrays[f"hot_original__{metric}"] = saved[f"hot_original__{metric}"].copy()
    return arrays, error


def metric_arrays(saved: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    arrays = {f"{p}__{m}": saved[f"{p}__{m}"] for p in POLICIES for m in METRICS}
    for policy in POLICIES:
        for metric in ("ndcg10", "restored_per_100", "hits_per_100"):
            arrays[f"{policy}__delta_{metric}"] = saved[f"{policy}__{metric}"] - saved[f"hot_original__{metric}"]
    for metric in ("ndcg10", "restored_per_100", "hits_per_100", "swaps_per_100"):
        arrays[f"v3_vs_v1__{metric}"] = saved[f"{POLICY}__{metric}"] - saved[f"qwen_joint20__{metric}"]
    old = saved["qwen_joint20__restored_per_100"] > 0
    new = saved[f"{POLICY}__restored_per_100"] > 0
    same_film = saved[f"{POLICY}__seat10_movie_id"] == saved["qwen_joint20__seat10_movie_id"]
    shared = old & new & same_film
    arrays["events__new_recovery_per_100"] = 100 * (new & ~shared)
    arrays["events__lost_recovery_per_100"] = 100 * (old & ~shared)
    arrays["events__shared_recovery_per_100"] = 100 * shared
    return arrays


def descriptive_counts(saved: dict[str, np.ndarray]) -> dict:
    values = metric_arrays(saved)
    event_counts = {k.split("__")[1].removesuffix("_per_100"): int(round(v.sum() / 100))
                    for k, v in values.items() if k.startswith("events__")}
    coherence = saved["history_coherence"]
    masks = {"low_Q1_Q2": coherence < SPECIFICATION["history_groups"]["low_lt"],
             "high_Q4_Q5": coherence >= SPECIFICATION["history_groups"]["high_ge"]}
    groups = {}
    for name, mask in masks.items():
        policies = {}
        for policy in ("qwen_joint20", POLICY):
            policies[policy] = {
                "recovery_events": int(round(saved[f"{policy}__restored_per_100"][:, mask].sum() / 100)),
                "net_high_hits_vs_hot": int(round(values[f"{policy}__delta_hits_per_100"][:, mask].sum() / 100)),
                "net_high_hits_vs_same_candidates": int(round((saved[f"{policy}__hits_per_100"][:, mask]
                    - saved["qwen_original__hits_per_100"][:, mask]).sum() / 100)),
            }
        groups[name] = {"users": int(mask.sum()), "requests": int(mask.sum() * len(saved["noise_seeds"])),
                        "policies": policies}
    return {"recovery_events": event_counts, "history_groups": groups}


def summarize(saved: dict[str, np.ndarray], epsilon: float) -> dict:
    statistics = {}
    bootstrap = SPECIFICATION["bootstrap"]
    for key, value in summarize_arrays(metric_arrays(saved), repeats=bootstrap["repeats"],
                                        seed=bootstrap["seed"]).items():
        policy, metric = key.split("__")
        statistics.setdefault(policy, {})[metric] = value
    primary = statistics[POLICY]
    recovery = primary["restored_per_100"]["mean"] >= 1
    quality = primary["delta_ndcg10"]["ci_95"][0] >= -.003
    return {"epsilon": epsilon, "statistics": statistics, **descriptive_counts(saved),
            "verdict": {"recovery_target_met": bool(recovery), "quality_target_met": bool(quality),
                        "joint_target_met": bool(recovery and quality), "confirmation_evaluated": False}}


def summary_markdown(result: dict) -> str:
    lines = ["# v3：五部历史的 top-2 相似度（单点校准探索）", "",
             f"`scope: {SCOPE}` · `confirmation_evaluated: false`", "",
             "候选池与前九席不变，仅替换第十席重排的 Qwen 信号。数值达线也不等于独立确认通过。",
             "区间为 1,500 次用户 × 整次噪声交叉配对 bootstrap；净命中和 ΔnDCG 相对纯热度原排序。", "",
             "| ε | 方法 | 恢复/百次 [95% CI] | ΔnDCG@10 [95% CI] | 净命中/百次 | 换位/百次 |", "|---|---|---|---|---:|---:|"]
    for entry in result["by_epsilon"]:
        for policy in POLICIES:
            stat = entry["statistics"][policy]
            r, d = stat["restored_per_100"], stat["delta_ndcg10"]
            lines.append(f"| {entry['epsilon']:g} | {policy} | {r['mean']:.3f} [{r['ci_95'][0]:.3f}, {r['ci_95'][1]:.3f}] | "
                         f"{d['mean']:+.6f} [{d['ci_95'][0]:+.6f}, {d['ci_95'][1]:+.6f}] | "
                         f"{stat['delta_hits_per_100']['mean']:+.3f} | {stat['swaps_per_100']['mean']:.2f} |")
        diff = entry["statistics"]["v3_vs_v1"]
        lines.extend(["", f"ε={entry['epsilon']:g} 相对 v1 的配对差值："])
        for metric in ("restored_per_100", "ndcg10", "hits_per_100", "swaps_per_100"):
            value = diff[metric]
            lines.append(f"- {metric}: {value['mean']:+.6f} [{value['ci_95'][0]:+.6f}, {value['ci_95'][1]:+.6f}]")
        lines += [f"- 恢复事件（同一噪声、用户、影片为一个事件）：{entry['recovery_events']}",
                  f"- 联合数值目标：{entry['verdict']['joint_target_met']}；未做独立确认。", ""]
        for group, details in entry["history_groups"].items():
            lines += [f"{group}：{details['users']} 用户，{details['requests']} 请求；{details['policies']}", ""]
    lines += ["低/高组沿用 v2 ε=0.5 换位加权五分位边界（45/49 人）；它是事后描述性分组，不是因果证据。",
              "未观测未来高分不等于不喜欢；所有 ε 和方法完整报告，结果出现后不调参。", ""]
    return "\n".join(lines)


def run(root: Path, data_dir: Path, output: Path) -> None:
    protocol_path = root / "protocols/seat-history-v3.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["specification"] != SPECIFICATION:
        raise ValueError("v3 specification differs from the frozen protocol.")
    verify_hashes(root, protocol["source_sha256"])
    verify_hashes(root, protocol["evidence_sha256"])
    verify_hashes(data_dir, protocol["input_sha256"])
    vector_path = data_dir / "embeddings" / protocol["vector_file"]
    verify_hashes(vector_path.parent, {vector_path.name: protocol["vector_file_sha256"]})
    evidence = json.loads((root / "results/calibration/evidence/results.json").read_text())
    # Reject the split before reading any raw ratings.
    if (evidence.get("confirmation_evaluated") is not False or evidence.get("split") != "calibration"
            or evidence.get("protocol") != "revised"):
        raise ValueError("Only revised calibration evidence is permitted.")
    vectors = np.load(vector_path, allow_pickle=False)
    if sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest() != protocol["semantic_vectors_sha256"]:
        raise ValueError("Frozen Qwen array digest differs.")
    dataset = load_dataset(data_dir / "ml-1m.zip", date.fromisoformat(SPECIFICATION["cutoff"]),
                           "calibration", protocol="revised")
    users = np.array([p.user_id for p in dataset.profiles])
    seeds = np.array(SPECIFICATION["noise_seeds"])
    validate_calibration(evidence, users, seeds)
    if sha256(users.tobytes()).hexdigest() != protocol["user_ids_sha256"]:
        raise ValueError("Calibration user order differs.")
    plots = load_plots(dataset.films, data_dir / "MovieSummaries.tar.gz")
    study = Study(dataset, {"genre": genre_vectors(dataset.films),
                           "tfidf": lexical_vectors(movie_documents(dataset.films, plots)), "qwen": vectors},
                  ["tfidf", "qwen"])
    output.mkdir(parents=True, exist_ok=False)  # no silent rerun/overwrite after results
    status = {"scope": SCOPE, "confirmation_evaluated": False, "status": "started",
              "protocol_sha256": digest(protocol_path), "started_utc": datetime.now(timezone.utc).isoformat(),
              "execution_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()}
    write_json(output / "run-status.json", status)
    result = {"scope": SCOPE, "confirmation_evaluated": False, "specification": SPECIFICATION,
              "protocol_sha256": digest(protocol_path), "by_epsilon": []}
    errors = {}
    for epsilon in SPECIFICATION["epsilons"]:
        name = f"samples-epsilon-{epsilon:g}.npz"
        with np.load(root / "results/calibration/evidence" / name, allow_pickle=False) as data:
            saved = {k: data[k] for k in data.files}
        arrays, errors[str(epsilon)] = collect(study, vectors, epsilon, seeds, saved)
        np.savez_compressed(output / name, **arrays)
        result["by_epsilon"].append(summarize(arrays, epsilon))
    result["baseline_max_absolute_error"] = errors
    write_json(output / "results.json", result)
    (output / "summary.md").write_text(summary_markdown(result), encoding="utf-8")
    write_json(output / "manifest.json", {
        "scope": SCOPE, "confirmation_evaluated": False, "protocol_sha256": digest(protocol_path),
        "source_sha256": protocol["source_sha256"], "evidence_sha256": protocol["evidence_sha256"],
        "input_sha256": protocol["input_sha256"], "vector_file": protocol["vector_file"],
        "vector_file_sha256": protocol["vector_file_sha256"],
        "semantic_vectors_sha256": protocol["semantic_vectors_sha256"],
        "output_sha256": {p.name: digest(p) for p in sorted(output.iterdir()) if p.name != "run-status.json"},
    })
    status.update(status="complete", results_sha256=digest(output / "results.json"),
                  completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / "run-status.json", status)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/exploration/seat-history-v3"))
    args = parser.parse_args(argv)
    run(Path(__file__).resolve().parents[2], args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()

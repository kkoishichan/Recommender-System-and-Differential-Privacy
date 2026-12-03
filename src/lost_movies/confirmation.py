"""Frozen, single-protocol evaluation on users excluded from calibration."""

from datetime import date, datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json
import platform
import subprocess

import numpy as np

from .data import USER_SPLITS, load_dataset, load_plots, movie_documents
from .embeddings import MODEL_ID, MODEL_REVISION, genre_vectors, lexical_vectors
from .evidence import record, summarize_arrays
from .experiment import (
    CANDIDATES, CONTENT_WEIGHT, DISPLAY, SEAT_QUANTILE, SUPPLEMENT,
    SingleSeatRanker, Study, noisy_slates,
)


POLICIES = {
    "hot_original": "纯热度＋原排序", "hot_joint20": "纯热度＋单席重排",
    "tfidf_original": "TF-IDF＋原排序", "tfidf_joint20": "TF-IDF＋单席重排",
    "qwen_original": "Qwen＋原排序", "qwen_joint20": "Qwen＋单席重排",
}
FROZEN_SOURCES = ("__main__.py", "data.py", "embeddings.py", "experiment.py", "evidence.py", "confirmation.py")
PRIMARY = "qwen_joint20"
BASELINE = "hot_original"


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def array_hash(values: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def validate_protocol(protocol: dict) -> None:
    expected = {
        "format_version": 1, "split": "confirmation", "protocol": "revised",
        "evaluation_user_tail": 1, "reserved_user_tails": {"calibration": 0, "confirmation": 1},
        "cutoff": "2001-01-01", "epsilons": [.5, 1.0, 2.0], "primary_epsilon": .5,
        "noise_seeds": list(range(25001, 25021)), "candidate_count": CANDIDATES,
        "supplement_count": SUPPLEMENT, "display_count": DISPLAY,
        "content_weight": CONTENT_WEIGHT, "seat_quantile": SEAT_QUANTILE,
        "seat_margin": .2, "require_agreement": False, "policies": list(POLICIES),
        "primary_policy": PRIMARY, "baseline": BASELINE,
        "semantic_model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "targets": {"recovery_per_100_minimum": 1.0, "ndcg_difference_ci_lower_minimum": -.003},
        "bootstrap": {"repeats": 10000, "seed": 33893, "stability_seeds": list(range(33893, 33898))},
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"Frozen confirmation protocol mismatch: {key}.")
    if set(protocol["source_sha256"]) != set(FROZEN_SOURCES):
        raise ValueError("The complete inference source manifest is required.")
    if USER_SPLITS["revised"] != expected["reserved_user_tails"]:
        raise ValueError("Evaluation split implementation changed.")


def verify_frozen_inputs(protocol: dict, protocol_path: Path, data_dir: Path) -> dict:
    validate_protocol(protocol)
    root = Path(__file__).resolve().parents[2]
    relative = protocol_path.resolve().relative_to(root)
    subprocess.run(["git", "ls-files", "--error-unmatch", str(relative)], cwd=root,
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", str(relative)], cwd=root,
                   check=True, stdout=subprocess.DEVNULL)
    for name, digest in protocol["source_sha256"].items():
        if file_hash(Path(__file__).parent / name) != digest:
            raise ValueError(f"Inference source differs from the frozen protocol: {name}.")
    for name, digest in protocol["input_sha256"].items():
        if file_hash(data_dir / name) != digest:
            raise ValueError(f"Data differs from the frozen protocol: {name}.")
    vector_path = data_dir / "embeddings" / protocol["vector_file"]
    if file_hash(vector_path) != protocol["vector_file_sha256"]:
        raise ValueError("Use the frozen public item vectors; this command does not re-encode them.")
    return {
        "protocol_sha256": file_hash(protocol_path),
        "freeze_commit": subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(relative)], cwd=root, text=True,
        ).strip(),
        "execution_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "inference_sources_verified": True,
    }


def collect_confirmation(study: Study, epsilon: float, seeds: list[int]) -> dict[str, np.ndarray]:
    if not seeds or seeds != list(range(seeds[0], seeds[0] + len(seeds))):
        raise ValueError("Confirmation requires consecutive frozen noise seeds.")
    ranker = SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["qwen"], margin=.2)
    reference = study.rank(study.dataset.heat)
    clean_recall = {arm: study.quality(reference, arm)["recall100"] for arm in ("hot", "tfidf", "qwen")}
    records = {}

    def append(group: str, values: dict) -> None:
        for metric, value in values.items():
            records.setdefault(f"{group}__{metric}", []).append(value)

    for slate in noisy_slates(study, epsilon, len(seeds), seeds[0]):
        lost = study.lost(reference, slate)
        recalls = {}
        for arm in ("hot", "tfidf", "qwen"):
            ranked = slate.ranked[arm]
            original = ranked[:, :DISPLAY]
            recalls[arm] = study.quality(slate, arm)["recall100"]
            for suffix, home in (("original", original), ("joint20", ranker.homepage(ranked))):
                append(f"{arm}_{suffix}", {**record(study, home, original, lost), "recall100": recalls[arm]})
        append("pipeline", {
            "lost_per_100": 100 * lost.sum(axis=1),
            "candidate_restored_per_100": 100 * (lost & slate.masks["qwen"]).sum(axis=1),
            "blocked_per_100": 100 * (lost & slate.locked_above_home).sum(axis=1),
        })
        for arm in ("tfidf", "qwen"):
            clean_gain = clean_recall[arm] - clean_recall["hot"]
            noisy_gain = recalls[arm] - recalls["hot"]
            append(f"recall_{arm}", {"clean_gain_pp": 100 * clean_gain,
                                      "noisy_gain_pp": 100 * noisy_gain,
                                      "interaction_pp": 100 * (noisy_gain - clean_gain)})
    return {name: np.stack(values) for name, values in records.items()}


def summarize_confirmation(samples: dict, bootstrap: dict) -> dict:
    values = dict(samples)
    for policy in POLICIES:
        for metric in ("ndcg10", "restored_per_100", "hits_per_100"):
            values[f"{policy}__delta_{metric}"] = values[f"{policy}__{metric}"] - values[f"{BASELINE}__{metric}"]
    for reference in ("tfidf_joint20", "qwen_original"):
        for metric in ("ndcg10", "restored_per_100", "hits_per_100"):
            values[f"primary_vs_{reference}__{metric}"] = values[f"{PRIMARY}__{metric}"] - values[f"{reference}__{metric}"]
    grouped = {}
    for name, stat in summarize_arrays(values, repeats=bootstrap["repeats"], seed=bootstrap["seed"]).items():
        group, metric = name.split("__")
        grouped.setdefault(group, {})[metric] = stat
    restored = values[f"{PRIMARY}__restored_per_100"]
    return {"statistics": grouped, "users": restored.shape[1], "draws": restored.shape[0],
            "primary_recovery_events": int(round(restored.sum() / 100)),
            "primary_users_with_recovery": int((restored > 0).any(axis=0).sum())}


def assess_primary(statistics: dict, targets: dict, stability: list[dict]) -> dict:
    recovery = statistics[PRIMARY]["restored_per_100"]["mean"] >= targets["recovery_per_100_minimum"]
    quality = statistics[PRIMARY]["delta_ndcg10"]["ci_95"][0] >= targets["ndcg_difference_ci_lower_minimum"]
    stable = all(row["delta_ndcg10"]["ci_95"][0] >= targets["ndcg_difference_ci_lower_minimum"] for row in stability)
    return {
        "recovery_target_met": bool(recovery), "quality_interval_target_met": bool(quality),
        "joint_engineering_target_met": bool(recovery and quality),
        "quality_passes_all_predeclared_numerical_checks": bool(stable),
        "qwen_retrieval_extra_recovery_supported": bool(
            statistics["primary_vs_tfidf_joint20"]["restored_per_100"]["ci_95"][0] > 0),
    }


def run_confirmation(protocol_path: Path, data_dir: Path, output: Path) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    provenance = verify_frozen_inputs(protocol, protocol_path, data_dir)
    # Fail closed even for an incomplete previous run; never silently overwrite evidence.
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_bytes(protocol_path.read_bytes())
    status = {"status": "started", "started_utc": datetime.now(timezone.utc).isoformat(), **provenance}
    (output / "run-status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        dataset = load_dataset(data_dir / "ml-1m.zip", date.fromisoformat(protocol["cutoff"]),
                               "confirmation", protocol="revised")
        user_ids = np.array([profile.user_id for profile in dataset.profiles])
        if not np.all(user_ids % 10 == 1) or len(np.unique(user_ids)) != len(user_ids):
            raise ValueError("Unexpected confirmation users.")
        if array_hash(dataset.heat) != protocol["training_heat_sha256"]:
            raise ValueError("Confirmation must use the same training histogram as calibration.")
        semantic = np.load(data_dir / "embeddings" / protocol["vector_file"], allow_pickle=False)
        if array_hash(semantic) != protocol["semantic_vectors_sha256"] or len(semantic) != len(dataset.films):
            raise ValueError("Frozen vector content or catalog order mismatch.")
        plots = load_plots(dataset.films, data_dir / "MovieSummaries.tar.gz")
        features = {"genre": genre_vectors(dataset.films), "tfidf": lexical_vectors(movie_documents(dataset.films, plots)),
                    "qwen": semantic}
        study = Study(dataset, features, ["tfidf", "qwen"])
        print(f"Frozen confirmation: {dataset.training_users} training users; {len(user_ids)} held-out users", flush=True)
        result = {
            "format_version": 1, "confirmation_evaluated": True, "split": "confirmation",
            "protocol": "revised", "frozen_protocol": protocol, "provenance": provenance,
            "evaluation_users": len(user_ids), "training_users": dataset.training_users,
            "catalog_size": len(dataset.films), "movies_with_plot": sum(map(bool, plots)),
            "noise_seeds": protocol["noise_seeds"], "draws": len(protocol["noise_seeds"]),
            "policy_labels": POLICIES, "by_epsilon": [], "sample_sha256": {},
            "environment": {"python": platform.python_version(),
                            "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")}},
            "interval_scope": "Paired resampling of held-out users and whole shared noise releases, conditional on fixed training data.",
            "limitations": "One historical dataset; binary observed future-high ratings; unknown preferences are not dislikes. Only epsilon 0.5 is primary. No post-confirmation tuning.",
        }
        for epsilon in protocol["epsilons"]:
            samples = collect_confirmation(study, epsilon, protocol["noise_seeds"])
            sample_path = output / f"samples-epsilon-{epsilon:g}.npz"
            np.savez_compressed(sample_path, **samples, user_ids=user_ids, noise_seeds=protocol["noise_seeds"])
            result["sample_sha256"][sample_path.name] = file_hash(sample_path)
            summary = summarize_confirmation(samples, protocol["bootstrap"])
            result["by_epsilon"].append({"epsilon": epsilon, **summary})
            if epsilon == protocol["primary_epsilon"]:
                diagnostics = {"delta_ndcg10": samples[f"{PRIMARY}__ndcg10"] - samples[f"{BASELINE}__ndcg10"]}
                stability = [{"seed": seed, **summarize_arrays(diagnostics, repeats=protocol["bootstrap"]["repeats"], seed=seed)}
                             for seed in protocol["bootstrap"]["stability_seeds"]]
                result["predeclared_interval_stability"] = stability
                result["decision"] = assess_primary(summary["statistics"], protocol["targets"], stability)
            print(f"Confirmation epsilon={epsilon:g}: all six groups complete", flush=True)
        (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        status.update(status="complete", results_sha256=file_hash(output / "results.json"))
        return result
    except Exception as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (output / "run-status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

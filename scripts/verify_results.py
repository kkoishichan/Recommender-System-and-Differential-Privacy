"""Offline checks of archived hashes and per-request point estimates; no model/data access.

Historical source hashes refer to historical snapshots, never today's rendering code.
Raw-data checksums are checked for consistency here; the full replay additionally checks
the actual local archives and frozen vectors. No confidence interval is re-tuned.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import re
from pathlib import Path
import subprocess
import sys

import numpy as np

from lost_movies.layout import result_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TOLERANCE = 1e-12


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hashes(directory, entries):
    for name, expected in entries.items():
        require(file_hash(directory / name) == expected, f"SHA-256 mismatch: {directory / name}")


def arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def compare_points(statistics, values, label):
    maximum, count = 0., 0
    for policy, metrics in statistics.items():
        for metric, stat in metrics.items():
            key = f"{policy}__{metric}"
            require(key in values, f"No saved-array derivation: {label}/{key}")
            error = abs(float(np.asarray(values[key], dtype=float).mean()) - stat["mean"])
            require(np.isfinite(error) and error < TOLERANCE, f"Point estimate differs: {label}/{key}: {error}")
            require(np.isfinite(stat["ci_95"]).all() and stat["ci_95"][0] <= stat["ci_95"][1],
                    f"Invalid saved confidence interval: {label}/{key}")
            maximum = max(maximum, error)
            count += 1
    return count, maximum


def extend_differences(values, statistics):
    result = dict(values)
    for policy, metrics in statistics.items():
        for metric in metrics:
            key = f"{policy}__{metric}"
            if key in result:
                continue
            if metric.startswith("delta_"):
                name = metric.removeprefix("delta_")
                result[key] = values[f"{policy}__{name}"] - values[f"hot_original__{name}"]
            elif policy.startswith("joint20_vs_"):
                ref = policy.removeprefix("joint20_vs_")
                result[key] = values[f"qwen_joint20__{metric}"] - values[f"{ref}__{metric}"]
            elif policy.startswith("primary_vs_"):
                ref = policy.removeprefix("primary_vs_")
                result[key] = values[f"qwen_joint20__{metric}"] - values[f"{ref}__{metric}"]
    return result


def check_binary_files(root):
    count = 0
    signatures = {".npz": b"PK", ".pdf": b"%PDF-", ".png": b"\x89PNG\r\n\x1a\n"}
    paths = set()
    if (root / ".git").exists():
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
        paths.update(root / name for name in tracked if name)
    # Without Git, fall back to every archived result file.
    for folder in ("results",):
        if (root / folder).is_dir():
            paths.update(p for p in (root / folder).rglob("*") if p.is_file())
    for path in sorted(paths):
        if path.suffix not in (*signatures, ".mp4"):
            continue
        with path.open("rb") as handle:
            head = handle.read(160)
        require(not head.startswith(b"version https://git-lfs.github.com/spec/v1"), f"LFS pointer remains: {path}")
        require(head[4:8] == b"ftyp" if path.suffix == ".mp4" else head.startswith(signatures[path.suffix]),
                f"Invalid binary signature: {path}")
        count += 1
    return count


def verify_hybrid_v4(root, calibration, points, report):
    """Validate the frozen v4 archive using saved traces, never raw data or a model."""
    from lost_movies import seat_hybrid_v4 as hybrid
    directory = root / "results/exploration/seat-hybrid-v4"
    protocol_path = root / "protocols/seat-hybrid-v4.json"
    protocol = read(protocol_path)
    manifest = read(directory / "manifest.json")
    result = read(directory / "results.json")
    status = read(directory / "run-status.json")
    for label, value in (("protocol", protocol), ("manifest", manifest), ("results", result), ("status", status)):
        require(value["scope"] == hybrid.SCOPE and value["confirmation_evaluated"] is False,
                f"v4 {label} must remain calibration-only")
    require(protocol["registered_before_v4_results"] is True, "v4 requires a pre-execution frozen protocol")
    require(protocol["base_commit"] == "archive-552d33ec366a1688", "v4 base snapshot changed")
    require(protocol["specification"] == result["specification"] == hybrid.SPECIFICATION, "v4 method specification changed")
    for value in (manifest, result, status):
        require(value["protocol_sha256"] == file_hash(protocol_path), "v4 protocol hash mismatch")
    for field in ("source_sha256", "read_only_sha256", "evidence_sha256"):
        require(manifest[field] == protocol[field], f"v4 manifest/protocol differs: {field}")
        hashes(root, manifest[field])
    for field in ("input_sha256", "vector_file", "vector_file_sha256", "semantic_vectors_sha256"):
        require(manifest[field] == protocol[field], f"v4 input provenance differs: {field}")
        require(protocol[field] == read(root / "protocols/seat-history-v3.json")[field],
                f"v4 must reuse v3 frozen inputs: {field}")
    expected_outputs = {"results.json", "run-status.json", "summary.md",
                        *(f"samples-epsilon-{eps:g}.npz" for eps in hybrid.SPECIFICATION["epsilons"]),
                        *(f"01-hybrid-pareto.{suffix}" for suffix in ("png", "pdf", "svg"))}
    require(set(manifest["output_sha256"]) == expected_outputs, "v4 archived output set differs")
    hashes(directory, manifest["output_sha256"])
    require(status["status"] == "complete" and status["results_sha256"] == file_hash(directory / "results.json"),
            "v4 run status closure broken")
    require(status["freeze_commit"] == result["freeze_commit"] == status["execution_commit"] and
            re.fullmatch(r"(?:[0-9a-f]{40}|archive-[0-9a-f]{16})", status["freeze_commit"]),
            "v4 must have executed from its frozen snapshot")
    require([e["epsilon"] for e in result["by_epsilon"]] == hybrid.SPECIFICATION["epsilons"],
            "v4 epsilon coverage/order differs")
    old_result = read(root / "results/exploration/seat-history-v3/results.json")
    old_entries = {e["epsilon"]: e for e in old_result["by_epsilon"]}
    trace_elements, trace_error = 0, 0.
    for entry in result["by_epsilon"]:
        eps = entry["epsilon"]
        require(entry["scope"] == hybrid.SCOPE and entry["confirmation_evaluated"] is False,
                "v4 per-budget scope changed")
        saved = arrays(directory / f"samples-epsilon-{eps:g}.npz")
        history = arrays(root / f"results/exploration/seat-history-v3/samples-epsilon-{eps:g}.npz")
        require(sha256(saved["user_ids"].tobytes()).hexdigest() == protocol["user_ids_sha256"], "v4 user IDs/order changed")
        require(np.all(np.diff(np.sort(saved["candidate_movie_ids"], axis=-1), axis=-1) > 0),
                "v4 candidate pools must contain 100 distinct movies")
        audit = hybrid.audit_samples(saved, calibration[eps], history)
        recorded_audit = result["trace_audit"][str(eps)]
        require(audit["elements_recomputed"] == recorded_audit["elements_recomputed"] and
                np.isfinite(recorded_audit["max_absolute_error"]) and
                recorded_audit["max_absolute_error"] < TOLERANCE,
                "v4 archived trace audit differs")
        trace_elements += audit["elements_recomputed"]
        trace_error = max(trace_error, audit["max_absolute_error"])
        baseline_errors = {}
        for policy in hybrid.BASELINES:
            source = history if policy == hybrid.V3 else calibration[eps]
            baseline_errors[policy] = max(float(np.max(np.abs(saved[f"replay_{policy}__{metric}"] -
                source[f"{policy}__{metric}"]))) for metric in hybrid.FROZEN_METRICS)
        require(baseline_errors == result["baseline_max_absolute_error"][str(eps)], "v4 baseline replay errors differ")
        values = hybrid.derived_arrays(saved)
        expected_keys = {f"{policy}__{metric}" for policy, metrics in entry["statistics"].items() for metric in metrics}
        require(expected_keys == set(values), "v4 must report every policy and paired contrast")
        points(entry["statistics"], values, f"v4/{eps}")
        require(entry["history_groups"] == hybrid.history_groups(saved), "v4 history groups differ from saved arrays")
        for name, group in entry["history_groups"].items():
            old_group = old_entries[eps]["history_groups"][name]
            require(group["users"] == old_group["users"] and group["requests"] == old_group["requests"],
                    "v4 must retain the v1/v3 history groups")
            for policy in (hybrid.V1, hybrid.V3):
                require(group["policies"][policy] == old_group["policies"][policy], "v4 history baseline counts differ")
        require(entry["verdicts"] == hybrid.numerical_verdicts(entry["statistics"]), "v4 target verdict differs")
    require((directory / "summary.md").read_text(encoding="utf-8") == hybrid.summary_markdown(result),
            "v4 summary differs from complete results")
    report["v4_trace_elements_recomputed"] = trace_elements
    report["v4_trace_max_absolute_error"] = trace_error
    report["checks"].append("v4 frozen protocol/source/input hashes; all decision traces and baseline replays; all paired means and unchanged history groups")


def verify(root=ROOT, *, require_v3=True):
    from lost_movies import seat_audit_v2 as audit, seat_gate_v2 as gate
    root = Path(root)
    outputs = root / "results"
    report = {"point_estimates_checked": 0, "max_absolute_error": 0., "checks": []}

    def points(stats, values, label):
        count, error = compare_points(stats, values, label)
        report["point_estimates_checked"] += count
        report["max_absolute_error"] = max(report["max_absolute_error"], error)

    report["binary_files_checked"] = check_binary_files(root)
    protocol = read(root / "protocols/confirmation-v1.json")
    hashes(root / "src/lost_movies", protocol["source_sha256"])
    lock = read(root / "protocols/final-evidence-lock.json")
    hashes(root, lock["protected_sha256"])
    require(sha256(json.dumps(gate.PREREGISTRATION, sort_keys=True).encode()).hexdigest()
            == lock["v2_preregistration_sha256"], "v2 preregistration changed")
    report["checks"].append("binary integrity; all frozen v1 bytes and v2 preregistration")

    for name in ("showcase", "evidence"):
        result = read(result_path(outputs, name) / "results.json")
        snapshot = read(root / f"protocols/legacy-sources/{name}.json")
        digest = sha256()
        for filename, content in sorted(snapshot["files"].items()):
            digest.update(filename.encode() + b"\0" + content.encode())
        require(digest.hexdigest() == snapshot["combined_source_sha256"] == result["provenance"]["source_sha256"],
                f"Historical source digest mismatch: {name}")
        require(result["provenance"]["input_sha256"] == protocol["input_sha256"], f"Input archive provenance: {name}")
        require(result["provenance"]["semantic_vectors_sha256"] == protocol["semantic_vectors_sha256"],
                f"Vector provenance: {name}")
    report["checks"].append("historical v1 source snapshots and input provenance")

    evidence = read(result_path(outputs, "evidence/results.json"))
    require(evidence["confirmation_evaluated"] is False and evidence["evaluation_users"] == 117, "Wrong calibration metadata")
    calibration = {}
    for entry in evidence["by_epsilon"]:
        eps = entry["epsilon"]
        saved = arrays(result_path(outputs, f"evidence/samples-epsilon-{eps:g}.npz"))
        require(np.all(saved["user_ids"] % 10 == 0) and len(saved["user_ids"]) == 117, "Calibration split changed")
        require(np.array_equal(saved["noise_seeds"], np.arange(1627, 1727)), "Calibration noise seeds changed")
        calibration[eps] = saved
        for block, stats in entry["blocks"].items():
            sl = {"all": slice(None), "original20": slice(0, 20), "additional": slice(20, None)}[block]
            values = {k: v[sl] for k, v in saved.items() if v.ndim == 2}
            points(stats["statistics"], extend_differences(values, stats["statistics"]), f"evidence/{eps}/{block}")
            recovered = values["qwen_joint20__restored_per_100"]
            require(int(round(recovered.sum() / 100)) == stats["primary_recovery_events"], "Wrong calibration event count")

    confirmation = read(result_path(outputs, "confirmation/results.json"))
    require(confirmation["confirmation_evaluated"] is True and confirmation["evaluation_users"] == 121,
            "Wrong original confirmation metadata")
    require((result_path(outputs, "confirmation/protocol.json")).read_bytes() == (root / "protocols/confirmation-v1.json").read_bytes(),
            "Confirmation protocol copy differs")
    require(confirmation["provenance"]["protocol_sha256"] == file_hash(root / "protocols/confirmation-v1.json"),
            "Confirmation protocol digest mismatch")
    hashes(result_path(outputs, "confirmation"), confirmation["sample_sha256"])
    state = read(result_path(outputs, "confirmation/run-status.json"))
    require(state["status"] == "complete" and state["results_sha256"] == file_hash(result_path(outputs, "confirmation/results.json")),
            "Confirmation status closure broken")
    for entry in confirmation["by_epsilon"]:
        saved = arrays(result_path(outputs, f"confirmation/samples-epsilon-{entry['epsilon']:g}.npz"))
        require(len(saved["user_ids"]) == 121 and np.all(saved["user_ids"] % 10 == 1), "Wrong confirmation users")
        require(np.array_equal(saved["noise_seeds"], np.arange(25001, 25021)), "Wrong confirmation seeds")
        values = {k: v for k, v in saved.items() if v.ndim == 2}
        points(entry["statistics"], extend_differences(values, entry["statistics"]), f"confirmation/{entry['epsilon']}")
    report["checks"].append("v1 calibration and original confirmation arrays; all saved policy/contrast means")

    from lost_movies.agreement import PROTOCOL
    agreement = read(result_path(outputs, "agreement/results.json"))
    revalidation = read(result_path(outputs, "agreement/revalidation-manifest.json"))
    require(revalidation["confirmation_evaluated"] is False, "Agreement revalidation cannot claim confirmation")
    hashes(root, revalidation["source_sha256"])
    hashes(result_path(outputs, "agreement"), revalidation["agreement_samples_sha256"])
    require(revalidation["agreement_results_sha256"] == file_hash(result_path(outputs, "agreement/results.json")), "Agreement replay link differs")
    require(revalidation["historical_source_sha256"] == agreement["provenance"]["source_sha256"], "Historical agreement digest changed")
    require(revalidation["input_sha256"] == protocol["input_sha256"] and
            revalidation["vector_file_sha256"] == protocol["vector_file_sha256"], "Agreement revalidation input differs")
    require(all(v < TOLERANCE for v in revalidation["agreement_array_max_absolute_error"].values()), "Agreement replay failed")
    report["historical_provenance_limit"] = revalidation["historical_source_note"]
    require(agreement["confirmation_evaluated"] is False, "Agreement cannot claim confirmation")
    require(agreement["protocol_sha256"] == sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest(),
            "Agreement protocol differs")
    require(agreement["reference_evidence_sha256"] == file_hash(result_path(outputs, "evidence/results.json")), "Stale agreement evidence")
    agreement_samples = {}
    for entry in agreement["by_epsilon"]:
        eps = entry["epsilon"]
        saved = arrays(result_path(outputs, f"agreement/samples-epsilon-{eps:g}.npz"))
        for key in ("user_ids", "noise_seeds"):
            require(np.array_equal(saved[key], calibration[eps][key]), "Agreement key alignment differs")
        for metric in gate.METRICS:
            require(np.max(np.abs(saved[f"joint20__{metric}"] - calibration[eps][f"qwen_joint20__{metric}"])) < TOLERANCE,
                    "Agreement baseline differs")
        points(entry["statistics"], saved, f"agreement/{eps}")
        agreement_samples[eps] = saved
    from lost_movies.user_audit import build_user_audit
    user = read(result_path(outputs, "user-audit/results.json"))
    hashes(result_path(outputs, "evidence"), user["source_sha256"])
    analysis_snapshot = read(root / "protocols/legacy-sources/user-audit.json")
    require(sha256(analysis_snapshot["source"].encode()).hexdigest() == user["analysis_source_sha256"], "Historical analysis source differs")
    require(build_user_audit(result_path(outputs, "evidence"))["by_epsilon"] == user["by_epsilon"], "User audit recomputation differs")
    report["checks"].append("agreement and descriptive user audit")

    for name in ("seat-audit-v2", "seat-gate-v2"):
        archive = read(result_path(outputs, name) / "archive-manifest.json")
        require(archive["confirmation_evaluated"] is False, f"{name} cannot claim confirmation")
        hashes(result_path(outputs, name), archive["artifact_sha256"])
        hashes(root / "src/lost_movies", archive["source_sha256"])
        require(all(s["confirmation_evaluated"] is False for s in archive["artifact_scope"].values()), "v2 artifact scope")
    manifest = read(result_path(outputs, "seat-audit-v2/manifest.json"))
    require(manifest["confirmation_evaluated"] is False, "v2 audit cannot claim confirmation")
    hashes(root / "src/lost_movies", manifest["source_sha256"])
    hashes(result_path(outputs, "evidence"), manifest["evidence_samples_sha256"])
    require(manifest["evidence_results_sha256"] == file_hash(result_path(outputs, "evidence/results.json")), "Stale v2 evidence")
    feature_path = result_path(outputs, "seat-audit-v2/features.csv")
    require(manifest["features_csv_sha256"] == file_hash(feature_path), "v2 feature CSV changed")
    require(manifest["input_sha256"] == protocol["input_sha256"] and
            manifest["semantic_vectors_sha256"] == protocol["semantic_vectors_sha256"], "v2 input provenance differs")
    features = audit.read_csv(feature_path)
    audit.check_feature_table(features, 117, 100)
    require(audit.diagnose(features, calibration) == read(result_path(outputs, "seat-audit-v2/diagnostics.json")), "v2 diagnostic counts differ")
    result = read(result_path(outputs, "seat-gate-v2/results.json"))
    require(result["confirmation_evaluated"] is False and result["preregistration"] == gate.PREREGISTRATION,
            "v2 preregistration/scope changed")
    require(result["preregistration_sha256"] == lock["v2_preregistration_sha256"] and
            result["features_sha256"] == file_hash(feature_path), "v2 gate digests differ")
    decisions = audit.read_csv(result_path(outputs, "seat-gate-v2/decisions.csv"))
    for entry in result["by_epsilon"]:
        eps = entry["epsilon"]
        saved = calibration[eps]
        position = gate.align(decisions, eps, saved)
        fpos = gate.align(features, eps, saved)
        base = saved["qwen_joint20__swaps_per_100"] > 0
        require(np.array_equal(decisions["base_swap"][position], base), "v2 base decision differs")
        policies = {"no_swap": gate.saved_policy(saved, "qwen_original"), "joint20": gate.saved_policy(saved, "qwen_joint20"),
                    "agreement20": gate.saved_policy(agreement_samples[eps], "agreement20")}
        values = {}
        for name in gate.GATES:
            raw = decisions[f"keep_{name}"][position]
            require(np.isin(raw, [0, 1]).all(), "Invalid gate decision value")
            keep = raw.astype(bool)
            require(np.array_equal(keep, gate.decide(features)[name][fpos]), "Archived gate decision disagrees with fixed rule")
            # Point estimates below depend only on archived decisions and archived outcomes.
            policies[name] = {m: np.where(keep, saved[f"qwen_joint20__{m}"], saved[f"qwen_original__{m}"]) for m in gate.METRICS}
            blocked = base & ~keep
            for metric in ("ndcg10", "restored_per_100", "hits_per_100", "swaps_per_100"):
                values[f"{name}_vs_joint20__{metric}"] = policies[name][metric] - policies["joint20"][metric]
            values[f"{name}_blocked__swaps_per_100"] = 100 * blocked
            values[f"{name}_blocked__recovery_per_100"] = blocked * (saved["qwen_joint20__restored_per_100"] - saved["qwen_original__restored_per_100"])
            for kind, metric in (("gain", "gained_hit"), ("loss", "lost_hit")):
                values[f"{name}_blocked__observed_{kind}_per_100"] = blocked * saved[f"qwen_joint20__{metric}_per_100"]
        for policy, metrics in policies.items():
            values.update({f"{policy}__{m}": v for m, v in metrics.items()})
            for metric in ("ndcg10", "restored_per_100", "hits_per_100"):
                values[f"{policy}__delta_{metric}"] = metrics[metric] - saved[f"hot_original__{metric}"]
        points(entry["statistics"], values, f"v2 gates/{eps}")
    require(gate.summary_markdown(result) == (result_path(outputs, "seat-gate-v2/summary.md")).read_text(), "v2 summary differs")
    report["checks"].append("v2 original archive, provenance, feature diagnostics and decision-only point recomputation")

    if require_v3:
        from lost_movies import seat_history_v3 as history
        directory = result_path(outputs, "seat-history-v3")
        manifest = read(directory / "manifest.json")
        specification = read(root / "protocols/seat-history-v3.json")
        require(manifest["confirmation_evaluated"] is False, "v3 cannot claim confirmation")
        hashes(root, manifest["source_sha256"])
        hashes(root, manifest["evidence_sha256"])
        hashes(directory, manifest["output_sha256"])
        if "rendering" in manifest:
            require(manifest["rendering"]["confirmation_evaluated"] is False, "v3 figure scope differs")
            hashes(root, manifest["rendering"]["source_sha256"])
            hashes(directory, manifest["rendering"]["figure_sha256"])
        require(manifest["protocol_sha256"] == file_hash(root / "protocols/seat-history-v3.json"), "v3 protocol changed")
        require(specification["specification"] == history.SPECIFICATION, "v3 specification changed")
        for key in ("source_sha256", "evidence_sha256", "input_sha256", "vector_file_sha256", "semantic_vectors_sha256"):
            require(manifest[key] == specification[key], f"v3 provenance mismatch: {key}")
        require(manifest["input_sha256"] == protocol["input_sha256"] and
                manifest["vector_file_sha256"] == protocol["vector_file_sha256"], "v3 frozen input differs")
        result = read(directory / "results.json")
        require(result["confirmation_evaluated"] is False and result["specification"] == history.SPECIFICATION, "v3 result metadata changed")
        for entry in result["by_epsilon"]:
            eps = entry["epsilon"]
            saved = arrays(directory / f"samples-epsilon-{eps:g}.npz")
            history.validate_calibration(evidence, saved["user_ids"], saved["noise_seeds"])
            require(np.array_equal(saved["user_ids"], calibration[eps]["user_ids"]), "v3 user alignment changed")
            for policy in ("qwen_original", "qwen_joint20", "hot_original"):
                for metric in gate.METRICS:
                    require(np.max(np.abs(saved[f"{policy}__{metric}"] - calibration[eps][f"{policy}__{metric}"])) < TOLERANCE,
                            f"v3 baseline replay differs: {policy}/{metric}")
            points(entry["statistics"], history.metric_arrays(saved), f"v3/{eps}")
            for key, value in history.descriptive_counts(saved).items():
                require(entry[key] == value, f"v3 event/group counts differ: {key}")
        require((directory / "summary.md").read_text() == history.summary_markdown(result), "v3 summary differs")
        status = read(directory / "run-status.json")
        require(status["status"] == "complete" and status["results_sha256"] == file_hash(directory / "results.json"), "v3 status closure")
        report["checks"].append("v3 frozen specification, baseline replay, all paired means, recovery identities and history subgroups")
        verify_hybrid_v4(root, calibration, points, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-v3", action="store_true", help="Stage-one check before the v3 run exists")
    args = parser.parse_args()
    report = verify(require_v3=not args.before_v3)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

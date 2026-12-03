"""Per-request audit of the single-seat swap (calibration v2 exploration).

Replays the saved calibration protocol (117 users, seeds 1627--1726, Qwen candidates, joint
margin 0.20) and exports, for every (epsilon, noise_seed, user_id) request, the incumbent in
slot 10, the joint-rule challenger and features that were visible *before* the recommendation:
published noisy popularity, public metadata and the user's pre-anchor history.

Future ratings, lost/recovery flags and noise-free popularity never enter ``features.csv``.
They are used only (a) to check that the replay reproduces the saved evidence arrays within
1e-12 and (b) in the separate diagnostic summary, which joins outcomes from the saved arrays.

Frozen inference files are imported, never modified. Run from the repository root:

    python -m lost_movies.seat_audit_v2 --data-dir data --output-dir results/exploration/seat-audit-v2
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .experiment import DISPLAY, SingleSeatRanker, Study, log_popularity, noisy_slates


FORMAT_VERSION = 1
MARGIN = 0.2
KEY = ("epsilon", "noise_seed", "user_id")
IDS = ("incumbent_movie_id", "challenger_movie_id")
# Every column below is computable at recommendation time. Order is the CSV column order.
FEATURES = (
    "base_swap",                      # the original joint-0.20 rule swaps slot 10
    "challenger_eligible",            # challenger joint score >= user's 95th unseen percentile
    "challenger_slate_position",      # 11..100 within the Qwen candidate ranking
    "challenger_from_supplement",     # challenger is one of the 20 content supplements
    "incumbent_pct_tfidf", "challenger_pct_tfidf",
    "incumbent_pct_qwen", "challenger_pct_qwen",
    "incumbent_joint", "challenger_joint", "joint_gap",
    "user_joint_threshold",
    "incumbent_fixed_score", "challenger_fixed_score", "fixed_ranker_gap",
    "incumbent_genre_affinity", "challenger_genre_affinity",
    "incumbent_log_noisy_heat", "challenger_log_noisy_heat",
    "incumbent_noisy_heat_rank", "challenger_noisy_heat_rank",
    "incumbent_has_plot", "challenger_has_plot",
    "history_coherence",              # mean pairwise Qwen cosine of the five history films
    "incumbent_max_history_sim", "challenger_max_history_sim",
)
FORBIDDEN = ("future", "lost", "restored", "clean", "positive", "hit", "ndcg")
SAVED_POLICIES = ("qwen_joint20", "qwen_original")
# Diagnostic features fixed before any replay was inspected (TECH_CHECKLIST root causes 1--3).
DIAGNOSTIC_FEATURES = ("fixed_ranker_gap", "challenger_noisy_heat_rank", "incumbent_joint", "history_coherence")
OUTCOMES = ("gained", "lost", "both", "neither")


def history_geometry(study: Study, semantic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-user history coherence and the (users x films) max cosine to any history film."""
    vectors = semantic / np.linalg.norm(semantic, axis=1, keepdims=True)
    coherence = np.empty(len(study.dataset.profiles))
    max_sim = np.empty(study.seen.shape)
    for row, profile in enumerate(study.dataset.profiles):
        items = [rating.item for rating in profile.history]
        history = vectors[items]
        pairwise = history @ history.T
        count = len(items)
        coherence[row] = (pairwise.sum() - np.trace(pairwise)) / (count * (count - 1)) if count > 1 else np.nan
        max_sim[row] = (vectors @ history.T).max(axis=1)
    return coherence, max_sim


def request_features(
    study: Study, ranker: SingleSeatRanker, slate, has_plot: np.ndarray,
    coherence: np.ndarray, max_sim: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Features of one release, plus homepage, challenger and incumbent (homepage is for validation only)."""
    rows = study.rows.ravel()
    ranked = slate.ranked["qwen"]
    incumbent = ranked[:, DISPLAY - 1]
    challenger, gain = ranker.challenger(ranked)
    home = ranker.homepage(ranked)
    position = (ranked == challenger[:, None]).argmax(axis=1) + 1
    log_heat = log_popularity(slate.heat)
    fixed = log_heat + study.affinity["genre"]
    heat_rank = np.empty(slate.heat.size, dtype=np.int64)
    heat_rank[slate.popularity_order] = np.arange(1, slate.heat.size + 1)
    tfidf, qwen = ranker.signal_scores
    pick = lambda matrix, items: matrix[rows, items]  # noqa: E731
    features = {
        "base_swap": home[:, -1] != incumbent,
        "challenger_eligible": np.isfinite(gain),
        "challenger_slate_position": position,
        "challenger_from_supplement": ~slate.masks["hot"][rows, challenger],
        "incumbent_pct_tfidf": pick(tfidf, incumbent), "challenger_pct_tfidf": pick(tfidf, challenger),
        "incumbent_pct_qwen": pick(qwen, incumbent), "challenger_pct_qwen": pick(qwen, challenger),
        "incumbent_joint": pick(ranker.score, incumbent), "challenger_joint": pick(ranker.score, challenger),
        "user_joint_threshold": ranker.threshold,
        "incumbent_fixed_score": pick(fixed, incumbent), "challenger_fixed_score": pick(fixed, challenger),
        "incumbent_genre_affinity": pick(study.affinity["genre"], incumbent),
        "challenger_genre_affinity": pick(study.affinity["genre"], challenger),
        "incumbent_log_noisy_heat": log_heat[incumbent], "challenger_log_noisy_heat": log_heat[challenger],
        "incumbent_noisy_heat_rank": heat_rank[incumbent], "challenger_noisy_heat_rank": heat_rank[challenger],
        "incumbent_has_plot": has_plot[incumbent], "challenger_has_plot": has_plot[challenger],
        "history_coherence": coherence,
        "incumbent_max_history_sim": pick(max_sim, incumbent),
        "challenger_max_history_sim": pick(max_sim, challenger),
    }
    features["joint_gap"] = features["challenger_joint"] - features["incumbent_joint"]
    features["fixed_ranker_gap"] = features["incumbent_fixed_score"] - features["challenger_fixed_score"]
    return features, home, challenger, incumbent


def export_epsilon(
    study: Study, ranker: SingleSeatRanker, epsilon: float, seeds: np.ndarray, saved: dict[str, np.ndarray],
    has_plot: np.ndarray, semantic: np.ndarray,
) -> dict[str, np.ndarray]:
    """Replay one epsilon and return columnar rows ordered by (noise_seed, user_id)."""
    from .evidence import record

    user_ids = np.array([profile.user_id for profile in study.dataset.profiles])
    if not np.array_equal(user_ids, saved["user_ids"]) or not np.array_equal(seeds, saved["noise_seeds"]):
        raise ValueError("User or noise-seed order differs from the saved evidence arrays.")
    if not np.all(np.diff(seeds) == 1):
        raise ValueError("Noise seeds must be consecutive, as in the saved evidence run.")
    movie_ids = np.array([film.movie_id for film in study.dataset.films])
    coherence, max_sim = history_geometry(study, semantic)
    reference = study.rank(study.dataset.heat)
    columns: dict[str, list[np.ndarray]] = {}
    for index, slate in enumerate(noisy_slates(study, epsilon, len(seeds), int(seeds[0]))):
        features, home, challenger, incumbent = request_features(
            study, ranker, slate, has_plot, coherence, max_sim,
        )
        # Validation only: labels never leave this block.
        lost = study.lost(reference, slate)
        original = slate.ranked["qwen"][:, :DISPLAY]
        for policy, page in (("qwen_joint20", home), ("qwen_original", original)):
            for metric, values in record(study, page, original, lost).items():
                if not np.allclose(values, saved[f"{policy}__{metric}"][index], rtol=0, atol=1e-12):
                    raise ValueError(f"Replay differs from saved evidence: epsilon={epsilon:g}, "
                                     f"seed={seeds[index]}, {policy}__{metric}.")
        block = {
            "epsilon": np.full(len(user_ids), epsilon), "noise_seed": np.full(len(user_ids), seeds[index]),
            "user_id": user_ids, "incumbent_movie_id": movie_ids[incumbent],
            "challenger_movie_id": movie_ids[challenger], **features,
        }
        for name, values in block.items():
            columns.setdefault(name, []).append(np.asarray(values))
        if (index + 1) % 20 == 0 or index + 1 == len(seeds):
            print(f"Seat audit epsilon={epsilon:g}: {index + 1}/{len(seeds)} releases reproduced", flush=True)
    return {name: np.concatenate(parts) for name, parts in columns.items()}


def check_feature_table(table: dict[str, np.ndarray], users: int, draws: int) -> None:
    for name in table:
        if any(word in name for word in FORBIDDEN):
            raise ValueError(f"Column {name} looks like an outcome and may not be exported as a feature.")
    expected = (*KEY, *IDS, *FEATURES)
    if tuple(table) != expected:
        raise ValueError("Unexpected feature columns or column order.")
    for epsilon in np.unique(table["epsilon"]):
        mask = table["epsilon"] == epsilon
        keys = set(zip(table["noise_seed"][mask].tolist(), table["user_id"][mask].tolist()))
        if mask.sum() != users * draws or len(keys) != users * draws:
            raise ValueError(f"epsilon={epsilon:g} must have {users * draws} unique (seed, user) rows.")


def _format(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value)) if np.isfinite(value) else ("inf" if value > 0 else "-inf" if value < 0 else "nan")
    return str(value)


def write_csv(table: dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(table)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(names)
        for row in zip(*(table[name].tolist() for name in names)):
            writer.writerow([_format(value) for value in row])


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        names = next(reader)
        values = list(zip(*reader))
    table = {}
    for name, column in zip(names, values):
        if name in ("noise_seed", "user_id", *IDS, "challenger_slate_position",
                    "incumbent_noisy_heat_rank", "challenger_noisy_heat_rank"):
            table[name] = np.array(column, dtype=np.int64)
        elif name in ("base_swap", "challenger_eligible", "challenger_from_supplement",
                      "incumbent_has_plot", "challenger_has_plot"):
            table[name] = np.array(column, dtype=np.int8).astype(bool)
        else:
            table[name] = np.array(column, dtype=float)
    return table


def outcome_matrix(table: dict[str, np.ndarray], saved: dict[str, np.ndarray], epsilon: float) -> dict[str, np.ndarray]:
    """Align saved per-request outcome arrays to the rows of one epsilon (by key, not row order)."""
    mask = table["epsilon"] == epsilon
    seed_index = {int(seed): i for i, seed in enumerate(saved["noise_seeds"])}
    user_index = {int(user): j for j, user in enumerate(saved["user_ids"])}
    try:
        draw = np.array([seed_index[int(seed)] for seed in table["noise_seed"][mask]])
        user = np.array([user_index[int(uid)] for uid in table["user_id"][mask]])
    except KeyError as error:
        raise ValueError(f"Feature key {error} is missing from the saved evidence arrays.") from None
    out = {name: saved[f"qwen_joint20__{name}_per_100"][draw, user] > 0
           for name in ("gained_hit", "lost_hit", "both_high", "neither_high", "swaps")}
    out["recovery"] = (saved["qwen_joint20__restored_per_100"][draw, user]
                       - saved["qwen_original__restored_per_100"][draw, user]) > 0
    if not np.array_equal(out["swaps"], table["base_swap"][mask]):
        raise ValueError("Exported base_swap disagrees with the saved joint-0.20 swap arrays.")
    return out


def diagnose(table: dict[str, np.ndarray], saved_by_epsilon: dict[float, dict[str, np.ndarray]]) -> dict:
    """Outcome classes of actual swaps by feature quintile. Bins come from feature quantiles only."""
    report = {"scope": "Calibration v2 exploration; associations only, no multiplicity correction.",
              "bins": "Quintiles of each feature among actual swaps of that epsilon.", "by_epsilon": []}
    for epsilon, saved in sorted(saved_by_epsilon.items()):
        mask = table["epsilon"] == epsilon
        outcome = outcome_matrix(table, saved, epsilon)
        swapped = outcome["swaps"]
        users = table["user_id"][mask]
        classes = {"gained": outcome["gained_hit"], "lost": outcome["lost_hit"],
                   "both": outcome["both_high"], "neither": outcome["neither_high"]}
        if not np.array_equal(sum(value.astype(int) for value in classes.values()), swapped.astype(int)):
            raise ValueError("Swap outcome classes must partition the swaps exactly.")
        entry = {"epsilon": float(epsilon), "requests": int(mask.sum()), "swaps": int(swapped.sum()),
                 "swap_users": int(np.unique(users[swapped]).size),
                 "class_totals": {name: int((value & swapped).sum()) for name, value in classes.items()},
                 "recovery_swaps": int((outcome["recovery"] & swapped).sum()), "features": {}}
        for feature in DIAGNOSTIC_FEATURES:
            values = table[feature][mask][swapped]
            finite = np.isfinite(values)
            edges = np.unique(np.quantile(values[finite], np.linspace(0, 1, 6))) if finite.any() else np.array([])
            bins = []
            for low, high in zip(edges[:-1], edges[1:]):
                upper = values <= high if high == edges[-1] else values < high
                inside = finite & (values >= low) & upper
                bins.append({
                    "low": float(low), "high": float(high), "swaps": int(inside.sum()),
                    "users": int(np.unique(users[swapped][inside]).size),
                    **{name: int(classes[name][swapped][inside].sum()) for name in OUTCOMES},
                    "recovery": int(outcome["recovery"][swapped][inside].sum()),
                })
            entry["features"][feature] = bins
        report["by_epsilon"].append(entry)
    return report


def plot_diagnostics(report: dict, path_stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = next(entry for entry in report["by_epsilon"] if entry["epsilon"] == .5)
    colors = {"gained": "#1F5442", "lost": "#B0413E", "both": "#B66A1E", "neither": "#C9BFAE"}
    labels = {"gained": "Only challenger rated high", "lost": "Only incumbent rated high",
              "both": "Both rated high", "neither": "Neither observed high"}
    titles = {"fixed_ranker_gap": "Incumbent lead on original ranker", "challenger_noisy_heat_rank":
              "Challenger rank on published noisy heat", "incumbent_joint": "Incumbent joint text percentile",
              "history_coherence": "History coherence (Qwen cosine)"}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "axes.facecolor": "#FBF8F1",
                         "figure.facecolor": "#FBF8F1", "axes.edgecolor": "#C9BFAE"}):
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
        figure.suptitle("Calibration v2 exploration · outcome of each slot-10 swap by pre-decision feature "
                        "quintile (n swaps, u distinct users)", fontsize=10.5)
        figure.subplots_adjust(left=.05, right=.99, top=.84, bottom=.3, wspace=.12)
        for suffix in (".png", ".pdf", ".svg"):
            figure.savefig(path_stem.with_suffix(suffix), dpi=200, bbox_inches="tight",
                           metadata={"Date": None} if suffix in (".pdf", ".svg") else None)
        plt.close(figure)


def file_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    from .data import load_dataset, load_plots, movie_documents
    from .embeddings import genre_vectors, lexical_vectors, semantic_vectors

    parser = argparse.ArgumentParser(description="Export per-request slot-10 swap features (calibration v2).")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--evidence-dir", type=Path, default=Path("results/calibration/evidence"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/exploration/seat-audit-v2"))
    parser.add_argument("--epsilon", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    args = parser.parse_args(argv)
    evidence_path = args.evidence_dir / "results.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if evidence["confirmation_evaluated"] or evidence["protocol"] != "revised" or evidence["split"] != "calibration":
        parser.error("The seat audit only replays the saved revised calibration evidence.")
    for filename in ("ml-1m.zip", "MovieSummaries.tar.gz"):
        if not (args.data_dir / filename).is_file():
            parser.error(f"{filename} is missing from {args.data_dir}. Copy it from the main experiment machine.")
    dataset = load_dataset(args.data_dir / "ml-1m.zip", date.fromisoformat(evidence["cutoff"]), "calibration",
                           protocol="revised")
    plots = load_plots(dataset.films, args.data_dir / "MovieSummaries.tar.gz")
    documents = movie_documents(dataset.films, plots)
    semantic = semantic_vectors(documents, args.data_dir / "embeddings", "cpu", 16)
    inputs = {name: file_digest(args.data_dir / name) for name in ("ml-1m.zip", "MovieSummaries.tar.gz")}
    vectors_digest = sha256(np.ascontiguousarray(semantic).tobytes()).hexdigest()
    if inputs != evidence["provenance"]["input_sha256"]:
        parser.error("Data archives differ from the saved evidence run.")
    if vectors_digest != evidence["provenance"]["semantic_vectors_sha256"]:
        parser.error("Qwen vectors differ from the saved evidence run. Copy the frozen .npy from the main "
                     "experiment machine instead of re-encoding.")
    study = Study(dataset, {"genre": genre_vectors(dataset.films), "tfidf": lexical_vectors(documents),
                            "qwen": semantic}, ["tfidf", "qwen"])
    ranker = SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["qwen"], margin=MARGIN)
    seeds = np.array(evidence["noise_seeds"])
    has_plot = np.array([bool(plot) for plot in plots])
    parts, saved_by_epsilon, sample_digests = [], {}, {}
    for epsilon in sorted(set(args.epsilon)):
        sample_path = args.evidence_dir / f"samples-epsilon-{epsilon:g}.npz"
        with np.load(sample_path, allow_pickle=False) as archive:
            saved = {name: archive[name] for name in archive.files}
        sample_digests[sample_path.name] = file_digest(sample_path)
        saved_by_epsilon[epsilon] = saved
        parts.append(export_epsilon(study, ranker, epsilon, seeds, saved, has_plot, semantic))
    table = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    table = {name: table[name] for name in (*KEY, *IDS, *FEATURES)}
    check_feature_table(table, len(dataset.profiles), len(seeds))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(table, output / "features.csv")
    report = diagnose(table, saved_by_epsilon)
    plot_diagnostics(report, output / "01-swap-outcomes-by-feature")
    (output / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    package = Path(__file__).parent
    manifest = {
        "format_version": FORMAT_VERSION, "confirmation_evaluated": False,
        "scope": "Calibration v2 exploration on previously inspected users and noise seeds.",
        "policy": {"candidates": "qwen", "ranker": "SingleSeatRanker(tfidf, qwen)", "margin": MARGIN},
        "rows_per_epsilon": len(dataset.profiles) * len(seeds), "key": list(KEY),
        "feature_columns": list(FEATURES), "excluded": "future ratings, lost/recovery labels, noise-free heat",
        "validation": "qwen_joint20 and qwen_original replay match every saved user/noise metric within 1e-12.",
        "evidence_results_sha256": file_digest(evidence_path), "evidence_samples_sha256": sample_digests,
        "input_sha256": inputs, "semantic_vectors_sha256": vectors_digest,
        "user_ids_sha256": sha256(np.array([p.user_id for p in dataset.profiles]).tobytes()).hexdigest(),
        "noise_seeds": seeds.tolist(),
        "source_sha256": {name: file_digest(package / name) for name in
                          ("seat_audit_v2.py", "experiment.py", "data.py", "embeddings.py", "evidence.py")},
        "features_csv_sha256": file_digest(output / "features.csv"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output / 'features.csv'} ({len(table['user_id']):,} rows) and diagnostics.")


if __name__ == "__main__":
    main()

"""Entry points for data preparation and evaluation."""

import argparse
from datetime import date
import json
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from .data import USER_SPLITS, load_dataset, load_plots, movie_documents, prepare
from .embeddings import MODEL_ID, MODEL_REVISION, genre_vectors, lexical_vectors, semantic_vectors
from .experiment import (
    BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, CANDIDATES, CONTENT_WEIGHT, DISPLAY, HOME_BOOTSTRAP_REPEATS,
    SEAT_QUANTILE, SUPPLEMENT, SingleSeatRanker, Study, run_experiment,
)
from .replay import render_replay
from .layout import result_path
from .seat_calibration import sweep_seat_margins


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as output:
        temporary = Path(output.name)
        output.write(value)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _source_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trace movies lost after adding user-level DP noise.")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("prepare", help="download MovieLens 1M and CMU Movie Summaries")
    download.add_argument("--data-dir", type=Path, default=Path("data"))
    confirmation = commands.add_parser("confirm", help="execute the committed frozen protocol on held-out confirmation users")
    confirmation.add_argument("--protocol-file", type=Path, default=Path("protocols/confirmation-v1.json"))
    confirmation.add_argument("--data-dir", type=Path, default=Path("data"))
    confirmation.add_argument("--output-dir", type=Path, default=Path("results/confirmation"))
    render = commands.add_parser("render", help="render saved showcase/evidence JSON without data downloads or inference")
    render.add_argument("--showcase-dir", type=Path, default=Path("results/showcase"))
    render.add_argument("--evidence-dir", type=Path, default=Path("results/calibration/evidence"))
    render.add_argument("--user-audit-dir", type=Path, default=Path("results/calibration/user-audit"))
    render.add_argument("--agreement-dir", type=Path, default=Path("results/calibration/agreement"))
    users = commands.add_parser("user-audit", help="describe per-user outcomes from saved calibration arrays")
    users.add_argument("--evidence-dir", type=Path, default=Path("results/calibration/evidence"))
    users.add_argument("--output-dir", type=Path, default=Path("results/calibration/user-audit"))
    run = commands.add_parser("run", help="evaluate recall methods and build a local replay")
    compare = commands.add_parser("compare", help="compare three recall methods and two homepage rankers")
    showcase = commands.add_parser("showcase", help="build the offline calibration showcase and figures")
    evidence = commands.add_parser("evidence", help="audit fixed policies on calibration and export research figures")
    agreement = commands.add_parser("agreement", help="evaluate one fixed agreement gate on the saved calibration protocol")
    agreement.add_argument("--evidence-dir", type=Path, default=Path("results/calibration/evidence"))
    agreement.set_defaults(protocol="revised", seat_margin=.2, sweep_seat_margins=False)
    for command in (run, compare, showcase, evidence, agreement):
        command.add_argument("--data-dir", type=Path, default=Path("data"))
        command.add_argument("--output-dir", type=Path)
        command.add_argument("--cutoff", type=date.fromisoformat, default=date(2001, 1, 1))
        command.add_argument("--epsilon", type=float, nargs="+", default=[0.5, 1.0, 2.0])
        command.add_argument("--draws", type=int, default=20)
        command.add_argument("--seed", type=int, default=1627)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--split", choices=("calibration", "test"), default="calibration")
    run.add_argument("--methods", choices=("genre", "tfidf", "qwen"), nargs="+", default=["genre", "tfidf"])
    compare.add_argument("--protocol", choices=tuple(USER_SPLITS), default="revised")
    showcase.set_defaults(protocol="revised", seat_margin=0, sweep_seat_margins=False)
    showcase.add_argument("--evidence-dir", type=Path, help="embed a saved evidence run and its five figures")
    evidence.set_defaults(protocol="revised", seat_margin=.2, sweep_seat_margins=False, draws=100)
    agreement.set_defaults(draws=100)
    seat_options = compare.add_mutually_exclusive_group()
    seat_options.add_argument("--seat-margin", type=float, default=0, help="minimum plot-score gain to swap slot 10")
    seat_options.add_argument(
        "--sweep-seat-margins", action="store_true", help="evaluate every distinct Qwen swap policy on calibration",
    )
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.command == "confirm":
        from .confirmation import run_confirmation
        try:
            run_confirmation(args.protocol_file, args.data_dir, args.output_dir)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
        print(f"Saved frozen confirmation results in {args.output_dir}")
        return
    if args.command == "render":
        from .rendering import render_saved
        try:
            render_saved(args.showcase_dir, args.evidence_dir, args.user_audit_dir, args.agreement_dir)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        print(f"Rendered saved results. Open {args.showcase_dir / 'index.html'}")
        return
    if args.command == "user-audit":
        from .user_audit import build_user_audit, render_user_audit
        try:
            results = build_user_audit(args.evidence_dir)
            page = render_user_audit(results, args.output_dir)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        _write_text(args.output_dir / "results.json", json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        _write_text(args.output_dir / "index.html", page)
        print(f"Saved user-level calibration audit in {args.output_dir}")
        return
    if args.command == "prepare":
        prepare(args.data_dir)
        print(f"Data archives ready in {args.data_dir}")
        return

    if args.draws < 1 or args.seed < 0 or args.batch_size < 1:
        parser.error("Draws and batch size must be positive. The seed must be nonnegative.")
    if any(not isfinite(value) or value <= 0 for value in args.epsilon):
        parser.error("Every epsilon must be positive and finite.")
    epsilons = sorted(set(args.epsilon))
    showcasing = args.command == "showcase"
    auditing = args.command == "evidence"
    guarding = args.command == "agreement"
    if (auditing or guarding) and .5 not in epsilons:
        parser.error("Evidence and agreement reports require epsilon 0.5 for the fixed primary comparison.")
    comparing = args.command in ("compare", "showcase", "evidence", "agreement")
    sweeping = comparing and args.sweep_seat_margins
    if comparing:
        if not 0 <= args.seat_margin <= 1:
            parser.error("Seat margin must be between 0 and 1.")
        methods = ["tfidf", "qwen"]
        protocol = args.protocol
        split = "calibration"
        default_output = f"{protocol}-calibration"
        if auditing:
            default_output = "evidence"
        elif guarding:
            default_output = "agreement"
        elif showcasing:
            default_output = "showcase"
        elif sweeping:
            default_output += "-seat-margins"
        elif args.seat_margin:
            default_output += f"-seat-margin-{args.seat_margin}"
    else:
        methods = list(dict.fromkeys(args.methods))
        protocol = "legacy"
        split = default_output = args.split
    for filename in ("ml-1m.zip", "MovieSummaries.tar.gz"):
        if filename.startswith("MovieSummaries") and not set(methods).intersection(("tfidf", "qwen")):
            continue
        if not (args.data_dir / filename).is_file():
            parser.error(f"{filename} is missing from {args.data_dir}. Run lost-movies prepare first.")

    dataset = load_dataset(args.data_dir / "ml-1m.zip", args.cutoff, split, protocol=protocol)
    print(
        f"{dataset.training_users:,} training users, {len(dataset.profiles):,} {split} users, "
        f"{len(dataset.films):,} eligible movies",
        flush=True,
    )
    features = {"genre": genre_vectors(dataset.films)}
    plots = ("",) * len(dataset.films)
    if "tfidf" in methods or "qwen" in methods:
        plots = load_plots(dataset.films, args.data_dir / "MovieSummaries.tar.gz")
        documents = movie_documents(dataset.films, plots)
        print(f"Joined {sum(map(bool, plots)):,} plot summaries by title and year", flush=True)
        if "tfidf" in methods:
            features["tfidf"] = lexical_vectors(documents)
        if "qwen" in methods:
            features["qwen"] = semantic_vectors(
                documents, args.data_dir / "embeddings", args.device, args.batch_size
            )

    study = Study(dataset, features, ["qwen"] if sweeping else methods)
    output = args.output_dir or result_path(Path("results"), default_output)
    seat_ranker = None
    if comparing:
        seat_ranker = SingleSeatRanker(
            study.seen, study.affinity["tfidf"], study.affinity["qwen"], margin=args.seat_margin,
        )
    if guarding:
        from .agreement import build_agreement
        results = build_agreement(study, epsilons, args.draws, args.seed, output, args.evidence_dir)
    elif auditing:
        from .evidence import build_evidence
        results = build_evidence(study, epsilons, args.draws, args.seed, output)
    elif showcasing:
        from .showcase import build_showcase
        results = build_showcase(study, plots, epsilons, args.draws, args.seed)
    elif sweeping:
        results = {"by_epsilon": [
            sweep_seat_margins(study, seat_ranker, epsilon, args.draws, args.seed) for epsilon in epsilons
        ]}
    else:
        results, reference, first_draws = run_experiment(
            study, epsilons, args.draws, args.seed, seat_ranker=seat_ranker
        )
    results.update({
        "cutoff": args.cutoff.isoformat(),
        "split": split,
        "training_users": dataset.training_users,
        "evaluation_users": len(dataset.profiles),
        "catalog_size": len(dataset.films),
        "movies_with_plot": sum(map(bool, plots)),
        "draws": args.draws,
        "seed": args.seed,
        "methods": study.methods,
        "candidate_count": CANDIDATES,
        "supplement_count": SUPPLEMENT,
        "display_count": DISPLAY,
        "supplement_content_weight": CONTENT_WEIGHT,
        "semantic_model": {"id": MODEL_ID, "revision": MODEL_REVISION} if "qwen" in methods else None,
    })
    if comparing:
        evaluation_tails = USER_SPLITS[protocol]
        results.update({
            "protocol": protocol,
            "git_commit": _source_commit(),
            "evaluation_user_tail": evaluation_tails[split],
            "training_user_tails": sorted(set(range(10)) - set(evaluation_tails.values())),
            "reserved_user_tails": evaluation_tails,
            "noise_seeds": list(range(args.seed, args.seed + args.draws)),
            "bootstrap": {
                "seed": BOOTSTRAP_SEED,
                "recall_repeats": BOOTSTRAP_REPEATS,
                "homepage_repeats": HOME_BOOTSTRAP_REPEATS,
            },
            "rankers": {
                "original": {"formula": "log1p(max(heat, 0)) + genre_affinity"},
                "single_seat": {
                    "slot": DISPLAY,
                    "signals": ["tfidf", "qwen"],
                    "score": "mean_unseen_affinity_percentile",
                    "threshold_quantile": SEAT_QUANTILE,
                    "minimum_margin": None if sweeping else args.seat_margin,
                },
            },
        })
    elif split == "calibration":
        replay = render_replay(study, results, reference, first_draws, features.get("qwen"), plots)
        _write_text(output / "demo.html", replay)
        print(f"Open {output / 'demo.html'} in a browser")
    if showcasing:
        from .showcase import SHOWCASE_MARGINS, render_showcase, source_manifest
        results["rankers"]["single_seat"]["minimum_margin"] = None
        results["showcase_margins"] = list(SHOWCASE_MARGINS)
        results["provenance"] = source_manifest(args.data_dir, features["qwen"])
        _write_text(output / "index.html", render_showcase(results, output, evidence=args.evidence_dir))
        print(f"Open {output / 'index.html'} in a browser")
    if auditing or guarding:
        from .showcase import source_manifest
        results["provenance"] = source_manifest(args.data_dir, features["qwen"])
        results["provenance"]["git_worktree_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=Path(__file__).resolve().parent, text=True,
        ).strip())
    _write_text(output / "results.json", json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved {output / 'results.json'}")
    if auditing:
        from .evidence_figures import render_evidence
        _write_text(output / "index.html", render_evidence(results, output))
        print(f"Open {output / 'index.html'} in a browser")
    if guarding:
        from .agreement import render_agreement
        _write_text(output / "index.html", render_agreement(results))


if __name__ == "__main__":
    main()

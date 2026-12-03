"""Replay v2 and agreement on frozen calibration inputs; retain original artifacts.

This is a main-experiment-machine check, not part of the data-free verifier.
It never invokes the confirmation runner or encodes a model.
"""
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lost_movies.data import load_dataset, load_plots, movie_documents
from lost_movies.embeddings import genre_vectors, lexical_vectors, MODEL_ID, MODEL_REVISION, MAX_TOKENS
from lost_movies.experiment import Study
from lost_movies.agreement import build_agreement
from lost_movies.layout import result_path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    protocol = json.loads((ROOT / "protocols/confirmation-v1.json").read_text())
    for name, value in protocol["input_sha256"].items():
        if digest(ROOT / "data" / name) != value:
            raise ValueError(f"Data archive changed: {name}")
    vector_path = ROOT / "data/embeddings" / protocol["vector_file"]
    if digest(vector_path) != protocol["vector_file_sha256"]:
        raise ValueError("Frozen vectors changed; no re-encoding is permitted")
    dataset = load_dataset(ROOT / "data/ml-1m.zip", date(2001, 1, 1), "calibration", protocol="revised")
    documents = movie_documents(dataset.films, load_plots(dataset.films, ROOT / "data/MovieSummaries.tar.gz"))
    # Ensure v2's existing cache lookup cannot fall through into model encoding.
    h = sha256(f"{MODEL_ID}@{MODEL_REVISION}/{MAX_TOKENS}/last-token-v1".encode())
    for doc in documents:
        h.update(doc.encode() + b"\0")
    if vector_path.name != f"qwen-{h.hexdigest()[:20]}.npy":
        raise ValueError("Documents do not resolve to the frozen cache")
    study = Study(dataset, {"genre": genre_vectors(dataset.films), "tfidf": lexical_vectors(documents),
                           "qwen": np.load(vector_path, allow_pickle=False)}, ["tfidf", "qwen"])
    maxima = {}
    with TemporaryDirectory(prefix="lost-movies-calibration-replay-") as tmp:
        temp = Path(tmp)
        subprocess.run([sys.executable, "-m", "lost_movies.seat_audit_v2", "--output-dir", str(temp / "audit")], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-m", "lost_movies.seat_gate_v2", "--features", str(temp / "audit/features.csv"),
                        "--output-dir", str(temp / "gate")], cwd=ROOT, check=True)
        for folder, archived, names in (("audit", "seat-audit-v2", ("features.csv", "manifest.json", "diagnostics.json")),
                                        ("gate", "seat-gate-v2", ("decisions.csv", "results.json", "summary.md"))):
            for name in names:
                if (temp / folder / name).read_bytes() != (result_path(ROOT / "results", archived) / name).read_bytes():
                    raise ValueError(f"v2 replay differs: {archived}/{name}")
        fresh = build_agreement(study, [.5, 1., 2.], 100, 1627, temp / "agreement", ROOT / "results/calibration/evidence")
        old = json.loads((ROOT / "results/calibration/agreement/results.json").read_text())
        if fresh["by_epsilon"] != old["by_epsilon"]:
            raise ValueError("Agreement summary/interval replay differs")
        for epsilon in (.5, 1., 2.):
            name = f"samples-epsilon-{epsilon:g}.npz"
            with np.load(temp / "agreement" / name, allow_pickle=False) as new, np.load(ROOT / "results/calibration/agreement" / name, allow_pickle=False) as saved:
                if set(new.files) != set(saved.files):
                    raise ValueError("Agreement array schema changed")
                error = max(float(np.max(np.abs(new[k] - saved[k]))) for k in saved.files)
                if not np.isfinite(error) or error >= 1e-12:
                    raise ValueError("Agreement archived arrays differ")
                maxima[name] = error
    source_names = ["scripts/replay_calibration_archives.py", "src/lost_movies/agreement.py", "src/lost_movies/seat_audit_v2.py",
                    "src/lost_movies/seat_gate_v2.py", *[f"src/lost_movies/{n}" for n in protocol["source_sha256"]]]
    manifest = {
        "scope": "Calibration archive revalidation", "confirmation_evaluated": False,
        "historical_source_note": "Original agreement provenance was a dirty worktree; its complete historical source snapshot is unavailable. This independent replay establishes current-source equivalence without changing or claiming to reconstruct that original digest.",
        "historical_source_sha256": old["provenance"]["source_sha256"],
        "source_sha256": {n: digest(ROOT / n) for n in source_names},
        "input_sha256": protocol["input_sha256"], "vector_file_sha256": protocol["vector_file_sha256"],
        "agreement_array_max_absolute_error": maxima,
        "agreement_results_sha256": digest(ROOT / "results/calibration/agreement/results.json"),
        "agreement_samples_sha256": {n: digest(ROOT / "results/calibration/agreement" / n) for n in maxima},
        "v2_csv_json_markdown_replay": "byte-identical to original archives; plots excluded because PDF dates and SVG IDs are rendering metadata",
    }
    (ROOT / "results/calibration/agreement/revalidation-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

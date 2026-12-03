"""Regenerate the offline presentation from saved numbers, without model inference."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json

from .layout import result_path


def validate_render_inputs(showcase: dict, evidence: dict) -> None:
    for key in ("cutoff", "split", "protocol", "training_users", "evaluation_users", "catalog_size",
                "evaluation_user_tail", "reserved_user_tails", "semantic_model"):
        if showcase[key] != evidence[key]:
            raise ValueError(f"Showcase and evidence come from different studies: {key}.")
    for key in ("input_sha256", "semantic_vectors_sha256"):
        if showcase["provenance"][key] != evidence["provenance"][key]:
            raise ValueError(f"Showcase and evidence use different inputs: {key}.")


def render_saved(showcase_dir: Path, evidence_dir: Path, user_audit_dir: Path, agreement_dir: Path) -> dict:
    from .evidence_figures import render_evidence
    from .showcase import render_showcase
    from .user_audit import render_user_audit
    from .agreement import render_agreement
    from .confirmation_figures import render_confirmation, validate_confirmation_link

    inputs = {"showcase": showcase_dir / "results.json", "evidence": evidence_dir / "results.json"}
    bundles = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in inputs.items()}
    validate_render_inputs(bundles["showcase"], bundles["evidence"])
    audit_path = user_audit_dir / "results.json"
    audit = None
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit["source_sha256"]["results.json"] != sha256(inputs["evidence"].read_bytes()).hexdigest():
            raise ValueError("User audit is stale. Run lost-movies user-audit against these evidence files first.")
        inputs["user_audit"] = audit_path
    agreement = None
    agreement_path = agreement_dir / "results.json"
    if agreement_path.is_file():
        agreement = json.loads(agreement_path.read_text(encoding="utf-8"))
        if agreement["reference_evidence_sha256"] != sha256(inputs["evidence"].read_bytes()).hexdigest():
            raise ValueError("Agreement comparison does not match the evidence results.")
        inputs["agreement"] = agreement_path
    confirmation_dir = result_path(showcase_dir.parent, "confirmation")
    confirmation_path = confirmation_dir / "results.json"
    confirmation = None
    if confirmation_path.is_file():
        confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
        validate_confirmation_link(confirmation, inputs["evidence"])
        inputs["confirmation"] = confirmation_path
    for name in ("seat-audit-v2", "seat-gate-v2", "seat-history-v3", "seat-hybrid-v4"):
        path = result_path(showcase_dir.parent, name) / ("diagnostics.json" if name == "seat-audit-v2" else "results.json")
        if path.is_file():
            inputs[name] = path
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}
    # Reuse archived v1 pages/figures. In particular, never rewrite existing confirmation files.
    if not (evidence_dir / "index.html").is_file():
        (evidence_dir / "index.html").write_text(render_evidence(bundles["evidence"], evidence_dir), encoding="utf-8")
    if audit is not None and not (user_audit_dir / "index.html").is_file():
        (user_audit_dir / "index.html").write_text(render_user_audit(audit, user_audit_dir), encoding="utf-8")
    if agreement is not None and not (agreement_dir / "index.html").is_file():
        (agreement_dir / "index.html").write_text(render_agreement(agreement), encoding="utf-8")
    if confirmation is not None and not (confirmation_dir / "index.html").is_file():
        (confirmation_dir / "index.html").write_text(render_confirmation(confirmation, confirmation_dir), encoding="utf-8")
    page = render_showcase(bundles["showcase"], showcase_dir, evidence=evidence_dir,
                           user_audit=user_audit_dir if audit is not None else None,
                           agreement=agreement_dir if agreement is not None else None)
    resolved_showcase = showcase_dir.resolve()
    if resolved_showcase.name == "showcase" and resolved_showcase.parent.name == "results":
        target_html = resolved_showcase.parents[1] / "index.html"
        legacy_html = showcase_dir / "index.html"
        if legacy_html.is_file():
            legacy_html.unlink()
    else:
        target_html = showcase_dir / "index.html"
    target_html.write_text(page, encoding="utf-8")
    source_files = ("showcase.html", "showcase.py", "evidence_figures.py", "user_audit.py", "agreement.py", "rendering.py", "confirmation_figures.py", "exploration_figures.py", "paper_improvements.py", "presentation_figures.py", "presentation_data.py", "figure_style.py",
                    *(str(p.relative_to(Path(__file__).parent)) for p in sorted((Path(__file__).parent / "fonts").glob("*.ttf"))))
    manifest = {
        "mode": "render_saved_results", "inference_run": False,
        "input_json_sha256": hashes,
        "renderer_source_sha256": {
            name: sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in source_files
        },
        "packages": {name: version(name) for name in ("numpy", "matplotlib")},
        "showcase_html_sha256": sha256(target_html.read_bytes()).hexdigest(),
    }
    (showcase_dir / "render-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest

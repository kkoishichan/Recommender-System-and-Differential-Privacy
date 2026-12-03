"""Check that a fresh clone contains the complete offline showcase."""

from html.parser import HTMLParser
from hashlib import sha256
import json
from pathlib import Path
import sys

from lost_movies.layout import result_path


ROOT = Path(__file__).resolve().parents[1]


class PageInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.images: list[str] = []
        self.external_runtime: list[str] = []
        self.payload_parts: list[str] = []
        self.in_payload = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "script" and values.get("id") == "showcase-data":
            self.in_payload = True
        if tag == "img":
            self.images.append(values.get("src") or "")
        if tag in {"script", "link", "img"}:
            asset = values.get("src") or (values.get("href") if tag == "link" else None)
            if asset and not asset.startswith("data:"):
                self.external_runtime.append(asset)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.in_payload = False

    def handle_data(self, data: str) -> None:
        if self.in_payload:
            self.payload_parts.append(data)


def inspect(path: Path, figures: int) -> PageInspector:
    page = PageInspector()
    page.feed(path.read_text(encoding="utf-8"))
    assert not page.external_runtime, f"{path}: external assets: {page.external_runtime}"
    embedded = [image for image in page.images if image]
    assert len(embedded) == figures, f"{path}: expected {figures} embedded experiment figures"
    assert all(image.startswith("data:image/png;base64,") for image in embedded)
    return page


def check_presentation_data(payload: dict, html: str) -> None:
    """Verify displayed chart inputs against the archives, without rerunning models."""
    data = payload["presentation"]
    assert data["mode"] == "archived_statistics_only"
    assert data["simulation"] == {"kind": "illustration", "uses_experimental_ranks": False}
    assert 'id="simulation-disclosure"' in html
    assert "not MovieLens results" in html
    assert "const PARETO_DATA = data.presentation.pareto;" in html
    assert "home.slice(3, 10).reverse()" not in html, "Fabricated full-home ranking returned"
    archives = {}
    for name, digest in data["source_sha256"].items():
        path = result_path(ROOT / "results", name) / "results.json"
        assert sha256(path.read_bytes()).hexdigest() == digest
        archives[name] = json.loads(path.read_text())
    assert set(archives) == {"evidence", "seat-hybrid-v4", "confirmation"}
    assert data["calibration_users"] == archives["evidence"]["evaluation_users"] == 117
    assert data["calibration_noise_releases"] == archives["evidence"]["draws"] == 100
    expected_policies = {"seat10_a3", "seat10_a5", "seat10_a7", "qwen_top2_joint20", "qwen_joint20", "top10_a3"}
    assert set(data["pareto"]) == set(data["funnel"]) == set(data["heldout"]) == {"0.5", "1", "2"}
    for entry in archives["seat-hybrid-v4"]["by_epsilon"]:
        points = data["pareto"][f"{entry['epsilon']:g}"]
        assert len(points) == len(expected_policies)
        assert {point["policy"] for point in points} == expected_policies
        for point in points:
            assert point["scope"] == "calibration" and point["confirmation_evaluated"] is False
            stats = entry["statistics"][point["policy"]]
            for key, metric in (("rec", "restored_per_100"), ("ndcg", "delta_ndcg10"),
                                ("hits", "delta_hits_per_100"), ("swaps", "swaps_per_100")):
                assert abs(point[key] - stats[metric]["mean"]) < 1e-12, (point["id"], key)
            for key, metric in (("rci", "restored_per_100"), ("nci", "delta_ndcg10"), ("hci", "delta_hits_per_100")):
                assert point[key] == stats[metric]["ci_95"], (point["id"], key)
    for entry in archives["evidence"]["by_epsilon"]:
        stats = entry["blocks"]["all"]["statistics"]
        assert data["funnel"][f"{entry['epsilon']:g}"] == {
            "lost": stats["pipeline"]["lost_per_100"]["mean"],
            "rec": stats["pipeline"]["candidate_restored_per_100"]["mean"],
            "top10": stats["qwen_original"]["restored_per_100"]["mean"],
        }
    for entry in archives["confirmation"]["by_epsilon"]:
        assert data["heldout"][f"{entry['epsilon']:g}"] == entry["statistics"]["qwen_joint20"]
    print("Presentation: 18 calibration policy/budget points, intervals, funnel and separate held-out inputs match archives (< 1e-12).")


def main() -> None:
    assert not (ROOT / "results/showcase/index.html").exists(), "Legacy nested showcase index.html should be removed"
    showcase = inspect(ROOT / "index.html", 11)
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    # The displayed alpha is the prior weight, as in the frozen v4 implementation.
    from html import unescape
    import re
    formula = re.search(r"Equation 3b\..*?<math[^>]*>(.*?)</math>", html, re.S)
    assert formula, "Missing v4 displayed equation"
    plain = re.sub(r"\s+", "", unescape(re.sub(r"<[^>]+>", "", formula.group(1))))
    assert plain == "Shybrid(u,i)=αzbase(u,i)+(1−α)ztop2(u,i)", "v4 displayed prior/semantic weights disagree with the frozen method"
    assert 'http-equiv="refresh"' not in html, "Root index.html must be the direct showcase, not a redirect"
    assert 'href="https://' not in html and 'href="http://' not in html, "Showcase contains external hyperlinks"
    assert 'data-confirmation-evaluated="false"' in html and 'id="exploration"' in html
    inspect(ROOT / "results/calibration/evidence/index.html", 5)
    inspect(ROOT / "results/calibration/user-audit/index.html", 1)
    inspect(ROOT / "results/confirmation/index.html", 1)
    payload = json.loads("".join(showcase.payload_parts))
    check_presentation_data(payload, html)
    assert len(payload["cases"]) == 2, "The two real replay cases are missing"
    assert payload["settings"], "The interactive settings are missing"
    assert len(payload["figures"]) == 3, "The three trade-off charts are missing"

    evidence = json.loads((ROOT / "results/calibration/evidence/results.json").read_text(encoding="utf-8"))
    assert evidence["draws"] == 100 and evidence["evaluation_users"] == 117
    assert evidence["confirmation_evaluated"] is False
    audit = json.loads((ROOT / "results/calibration/user-audit/results.json").read_text(encoding="utf-8"))
    primary = next(entry for entry in audit["by_epsilon"] if entry["epsilon"] == .5)
    assert sum(primary["quality_counts"].values()) == primary["users"] == 117
    assert (ROOT / "results/calibration/agreement/index.html").is_file()
    agreement = json.loads((ROOT / "results/calibration/agreement/results.json").read_text(encoding="utf-8"))
    assert agreement["confirmation_evaluated"] is False
    confirmation_dir = ROOT / "results/confirmation"
    confirmation = json.loads((confirmation_dir / "results.json").read_text(encoding="utf-8"))
    assert confirmation["confirmation_evaluated"] is True and confirmation["evaluation_users"] == 121
    assert confirmation["noise_seeds"] == list(range(25001, 25021))
    protocol_bytes = (confirmation_dir / "protocol.json").read_bytes()
    assert protocol_bytes == (ROOT / "protocols/confirmation-v1.json").read_bytes()
    assert sha256(protocol_bytes).hexdigest() == confirmation["provenance"]["protocol_sha256"]
    for name, digest in confirmation["sample_sha256"].items():
        assert sha256((confirmation_dir / name).read_bytes()).hexdigest() == digest
    state = json.loads((confirmation_dir / "run-status.json").read_text(encoding="utf-8"))
    assert state["status"] == "complete"
    assert state["results_sha256"] == sha256((confirmation_dir / "results.json").read_bytes()).hexdigest()
    assert len(confirmation["policy_labels"]) == 6 and len(confirmation["by_epsilon"]) == 3
    assert all(set(confirmation["policy_labels"]) <= set(row["statistics"]) for row in confirmation["by_epsilon"])
    for number in range(1, 6):
        assert len(list((ROOT / "results/calibration/evidence").glob(f"{number:02d}-*.png"))) == 1
        assert len(list((ROOT / "results/calibration/evidence").glob(f"{number:02d}-*.pdf"))) == 1
        assert len(list((ROOT / "results/calibration/evidence").glob(f"{number:02d}-*.svg"))) == 1
    render = json.loads((ROOT / "results/showcase/render-manifest.json").read_text())
    assert render["inference_run"] is False
    assert render["showcase_html_sha256"] == sha256((ROOT / "index.html").read_bytes()).hexdigest()
    for name, value in render["renderer_source_sha256"].items():
        assert value == sha256((ROOT / "src/lost_movies" / name).read_bytes()).hexdigest(), name
    folders = {"user_audit": "user-audit"}
    for name, value in render["input_json_sha256"].items():
        filename = "diagnostics.json" if name == "seat-audit-v2" else "results.json"
        assert value == sha256((result_path(ROOT / "results", folders.get(name, name)) / filename).read_bytes()).hexdigest(), name
    from verify_results import verify
    report = verify(ROOT)
    print("Offline showcase: 11 embedded evidence figures and current render manifest verified.")
    print(f"Evidence: {report['point_estimates_checked']} point estimates; max error={report['max_absolute_error']:g} < 1e-12.")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, KeyError, ValueError, OSError) as error:
        print(f"Showcase bundle check failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error

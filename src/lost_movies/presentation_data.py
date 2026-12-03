"""Read archived statistics for presentation; never run inference or bootstrap."""

from hashlib import sha256
import json
from pathlib import Path

from .layout import result_path


POLICIES = (
    ("v4_a3", "seat10_a3", "v4 Hybrid (α = 0.3)", "v4 α=0.3", "#1f6e4a"),
    ("v4_a5", "seat10_a5", "v4 Hybrid (α = 0.5)", "v4 α=0.5", "#0b4f8a"),
    ("v4_a7", "seat10_a7", "v4 Hybrid (α = 0.7)", "v4 α=0.7", "#786238"),
    ("v3_top2", "qwen_top2_joint20", "v3 Multi-Interest Top-2", "v3 Top-2", "#0b4f8a"),
    ("v1_cal", "qwen_joint20", "v1 Mean-History (Calibration)", "v1 Calib", "#6a6a66"),
    ("full10", "top10_a3", "Full Top-10 Strategy (α = 0.3)", "Full Top-10", "#c1121f"),
)


def build_presentation_data(outputs: Path) -> dict:
    """Keep the calibration chart and held-out statistics in separate scopes."""
    paths = {name: result_path(outputs, name) / "results.json" for name in (
        "evidence", "seat-hybrid-v4", "confirmation",
    )}
    bundles = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    assert bundles["seat-hybrid-v4"]["confirmation_evaluated"] is False
    assert bundles["evidence"]["confirmation_evaluated"] is False
    assert bundles["confirmation"]["confirmation_evaluated"] is True
    funnel = {}
    for entry in bundles["evidence"]["by_epsilon"]:
        stats = entry["blocks"]["all"]["statistics"]
        p = stats["pipeline"]
        funnel[f"{entry['epsilon']:g}"] = {
            "lost": p["lost_per_100"]["mean"],
            "rec": p["candidate_restored_per_100"]["mean"],
            "top10": stats["qwen_original"]["restored_per_100"]["mean"],
        }
    pareto = {}
    for entry in bundles["seat-hybrid-v4"]["by_epsilon"]:
        points = []
        for ident, policy, label, short, color in POLICIES:
            s = entry["statistics"][policy]
            recovery, quality, hits = (s[k] for k in (
                "restored_per_100", "delta_ndcg10", "delta_hits_per_100",
            ))
            if ident.startswith("v4_"):
                note = ("α is the prior weight; increasing α reduces the semantic weight. "
                        "The quality interval includes zero and recovery is below 1/100. "
                        "The joint target is not met; no independent confirmation.")
                badge = "Joint target not met"
            elif ident == "v3_top2":
                note = ("Only ε=0.5 meets the numerical calibration target under the fixed bootstrap. "
                        "Paired differences from v1 include zero; no independent confirmation.")
                badge = "Calibration exploration"
            elif ident == "v1_cal":
                note = ("At ε=0.5, the original bootstrap narrowly meets the quality line; "
                        "stability checks cross it. The separate held-out test did not pass.")
                badge = "Calibration baseline"
            else:
                note = ("This whole-home strategy also removes q95 eligibility. "
                        "Its quality loss does not isolate the effect of unlocking seats 1–9.")
                badge = "Whole-strategy comparison"
            points.append({
                "id": ident, "policy": policy, "label": label, "short": short,
                "scope": "calibration", "confirmation_evaluated": False,
                "rec": recovery["mean"], "rci": recovery["ci_95"],
                "ndcg": quality["mean"], "nci": quality["ci_95"],
                "hits": hits["mean"], "hci": hits["ci_95"],
                "swaps": s["swaps_per_100"]["mean"],
                "color": color, "bad": ident == "full10", "badge": badge, "note": note,
            })
        pareto[f"{entry['epsilon']:g}"] = points
    heldout = {
        f"{entry['epsilon']:g}": entry["statistics"]["qwen_joint20"]
        for entry in bundles["confirmation"]["by_epsilon"]
    }
    return {
        "format_version": 1,
        "mode": "archived_statistics_only",
        "source_sha256": {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "calibration_users": 117, "calibration_noise_releases": 100,
        "funnel": funnel, "pareto": pareto, "heldout": heldout,
        "simulation": {"kind": "illustration", "uses_experimental_ranks": False},
    }

"""Where archived results live under results/.

Calibration analyses sit in results/calibration/, exploratory seat-rule
studies in results/exploration/, and the held-out confirmation, showcase
data and verification records directly under results/. Any other name is
a local run and goes to results/runs/.
"""
from pathlib import Path

GROUPS = {
    "evidence": "calibration", "user-audit": "calibration", "agreement": "calibration",
    "seat-audit-v2": "exploration", "seat-gate-v2": "exploration",
    "seat-history-v3": "exploration", "seat-hybrid-v4": "exploration",
}
TOP_LEVEL = {"confirmation", "showcase", "verification"}


def result_path(results: Path, relative) -> Path:
    """Resolve "evidence/results.json" to results/calibration/evidence/results.json."""
    head, _, rest = str(relative).partition("/")
    if head in GROUPS:
        folder = Path(results) / GROUPS[head] / head
    elif head in TOP_LEVEL:
        folder = Path(results) / head
    else:
        folder = Path(results) / "runs" / head
    return folder / rest if rest else folder


def results_root(path: Path) -> Path:
    """Return the results/ directory that contains an archived result path."""
    path = Path(path)
    for parent in (path, *path.parents):
        if parent.name == "results":
            return parent
    return path.parent.parent

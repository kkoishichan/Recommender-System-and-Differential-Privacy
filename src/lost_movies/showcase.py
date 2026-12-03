"""Build an auditable, self-contained calibration showcase."""

from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import json
from pathlib import Path
import platform

import numpy as np

from .data import format_date
from .layout import result_path


SHOWCASE_MARGINS = (0.0, 0.20, 0.35, 0.40)

# ET Book (MIT, see fonts/ET-BOOK-LICENSE.txt) is embedded so the page looks the same on any laptop, offline.
BOOK_FACES = (
    ("et-book-roman-line-figures.ttf", "normal", 400),
    ("et-book-display-italic-old-style-figures.ttf", "italic", 400),
    ("et-book-bold-line-figures.ttf", "normal", 700),
)


def _book_font(name: str):
    return files("lost_movies").joinpath("fonts", name)


def book_font_faces_css() -> str:
    rules = []
    for name, style, weight in BOOK_FACES:
        data = b64encode(_book_font(name).read_bytes()).decode()
        rules.append(
            '@font-face { font-family: "ET Book"; src: url(data:font/ttf;base64,' + data + ') format("truetype"); '
            f"font-style: {style}; font-weight: {weight}; font-display: block; }}"
        )
    return "\n      ".join(rules)


def figure_font_family() -> list[str]:
    """Register ET Book with Matplotlib and return a family list with glyph fallbacks."""
    from matplotlib import font_manager

    families = []
    for name, _, _ in BOOK_FACES:
        path = str(_book_font(name))
        font_manager.fontManager.addfont(path)
        family = font_manager.FontProperties(fname=path).get_name()
        if family not in families:
            families.append(family)
    return families + ["P052", "DejaVu Sans"]


def _timestamp(value: int) -> str:
    return datetime.fromtimestamp(value, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _film(study, row: int, item: int, plots: tuple[str, ...]) -> dict:
    from .replay import film_title
    film = study.dataset.films[item]
    rating = study.dataset.profiles[row].future.get(item)
    return {
        "id": film.movie_id,
        "title": film_title(study.dataset, item),
        "original_title": film.title,
        "year": film.year,
        "genres": list(film.genres),
        "plot": plots[item],
        "future_stars": rating.stars if rating else None,
        "future_date": format_date(rating.timestamp) if rating else None,
        "future_time": _timestamp(rating.timestamp) if rating else None,
    }


def _case_snapshot(
    study, ranker, row: int, focus: int,
    slate, reference, plots: tuple[str, ...],
) -> dict:
    from .experiment import DISPLAY
    from .replay import snapshot
    record = snapshot(study, row, slate, reference, [focus])
    lost = study.lost(reference, slate)
    for arm, ranked in slate.ranked.items():
        original = ranked[row, :DISPLAY]
        challenger, eligible_gain = ranker.challenger(ranked)
        item = int(challenger[row])
        incumbent = int(original[-1])
        gain = float(ranker.score[row, item] - ranker.score[row, incumbent])
        promoted_home = ranked[:, :DISPLAY].copy()
        promoted_home[:, -1] = challenger
        quality = {}
        for label, home in (("original", ranked[:, :DISPLAY]), ("promoted", promoted_home)):
            scores = study.homepage_quality(home)
            quality[label] = {
                "hits10": int(scores["hits10"][row]),
                "ndcg10": float(scores["ndcg10"][row]),
                "restored": int(lost[row, home[row]].sum()),
            }
        record["arms"][arm].update({
            "home_films": [_film(study, row, int(index), plots) for index in original],
            "incumbent": _film(study, row, incumbent, plots),
            "challenger": _film(study, row, item, plots),
            "challenger_rank": int(np.flatnonzero(ranked[row] == item)[0] + 1),
            "challenger_score": float(ranker.score[row, item]),
            "incumbent_score": float(ranker.score[row, incumbent]),
            "score_gain": gain,
            "qualifies": bool(np.isfinite(eligible_gain[row])),
            "quality": quality,
        })
    return record


def _select_cases(study, ranker, draws: int, seed: int) -> dict[str, tuple]:
    from .experiment import DISPLAY, noisy_slates
    reference = study.rank(study.dataset.heat)
    found = {}
    rows = study.rows.ravel()
    for rep, slate in enumerate(noisy_slates(study, 0.5, draws, seed)):
        challenger, gain = ranker.challenger(slate.ranked["qwen"])
        incumbent = slate.ranked["qwen"][:, DISPLAY - 1]
        restored = study.lost(reference, slate)[rows, challenger]
        positive_challenger = study.positive[rows, challenger]
        positive_incumbent = study.positive[rows, incumbent]
        eligible = {
            "recovery": restored & ~positive_incumbent & (gain > 0.20) & (gain <= 0.40),
            "cost": ~positive_challenger & positive_incumbent & (gain > 0.20) & (gain <= 0.35),
        }
        for kind, mask in eligible.items():
            if kind not in found and mask.any():
                row = int(np.flatnonzero(mask)[0])
                found[kind] = (row, seed + rep, int(challenger[row]))
        if len(found) == 2:
            break
    if len(found) != 2:
        raise ValueError("Both showcase cases need matching calibration events. Use the default cutoff and 20 draws.")
    return found


def build_showcase(study, plots: tuple[str, ...], epsilons: list[float], draws: int, seed: int) -> dict:
    from .experiment import SingleSeatRanker, noisy_slates, run_experiment
    from .replay import film_title
    from .seat_calibration import sweep_seat_margins
    if 0.5 not in epsilons:
        raise ValueError("The showcase needs epsilon 0.5 for its predeclared primary comparison.")
    ranker = SingleSeatRanker(study.seen, study.affinity["tfidf"], study.affinity["qwen"])
    settings = []
    for margin in SHOWCASE_MARGINS:
        ranker.margin = margin
        print(f"Showcase six-cell comparisons at margin {margin:.2f}", flush=True)
        summary, _, _ = run_experiment(study, epsilons, draws, seed, seat_ranker=ranker)
        settings.append({"margin": margin, "summary": summary})

    reference = study.rank(study.dataset.heat)
    cases = []
    for kind, (row, case_seed, focus) in _select_cases(study, ranker, draws, seed).items():
        profile = study.dataset.profiles[row]
        record = {
            "kind": kind,
            "user_id": profile.user_id,
            "seed": case_seed,
            "anchor": _timestamp(profile.anchor),
            "focus": _film(study, row, focus, plots),
            "history": [
                {"title": film_title(study.dataset, rating.item), "stars": rating.stars}
                for rating in profile.history
            ],
            "reference": _case_snapshot(study, ranker, row, focus, reference, reference, plots),
            "by_epsilon": [],
        }
        for epsilon in epsilons:
            slate = next(noisy_slates(study, epsilon, 1, case_seed))
            record["by_epsilon"].append({
                "epsilon": epsilon,
                **_case_snapshot(study, ranker, row, focus, slate, reference, plots),
            })
        cases.append(record)

    return {
        "format_version": 1,
        "settings": settings,
        "cases": sorted(cases, key=lambda case: case["kind"] != "recovery"),
        "primary_sweep": sweep_seat_margins(study, ranker, 0.5, draws, seed),
        "case_selection": (
            "First matching seed then lowest user ID. Recovery requires a lost relevant challenger "
            "and no observed future high rating for the incumbent, with score gain in (0.20, 0.40]. "
            "Cost requires a relevant incumbent and no observed future high rating for the challenger, "
            "with gain in (0.20, 0.35]. Selection is for illustration on calibration data."
        ),
    }


def source_manifest(data_dir: Path, semantic: np.ndarray) -> dict:
    root = Path(__file__).parent
    digest = sha256()
    for path in sorted(root.iterdir()):
        if path.suffix in (".py", ".html"):
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
    inputs = {
        filename: sha256((data_dir / filename).read_bytes()).hexdigest()
        for filename in ("ml-1m.zip", "MovieSummaries.tar.gz")
    }
    return {
        "source_sha256": digest.hexdigest(),
        "input_sha256": inputs,
        "semantic_vectors_sha256": sha256(np.ascontiguousarray(semantic).tobytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "matplotlib")},
    }


def plot_tradeoff(bundle: dict, epsilon: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper = "#F3EAD6"
    ink = "#111111"
    muted = "#6A6A66"
    grid = "#E8E6DC"
    colors = ("#8A8880", "#0B4F8A", "#1F6E4A", "#111111")
    with plt.rc_context({
        "font.family": figure_font_family(), "font.size": 11, "axes.edgecolor": ink, "axes.linewidth": 1.0,
        "axes.facecolor": paper, "figure.facecolor": paper, "text.color": ink,
        "axes.labelcolor": ink, "xtick.color": "#3A3A3A", "ytick.color": "#3A3A3A",
    }):
        fig, ax = plt.subplots(figsize=(10.4, 4.8))
        points = []
        for setting, color in zip(bundle["settings"], colors, strict=True):
            entry = next(row for row in setting["summary"]["by_epsilon"] if row["epsilon"] == epsilon)
            qwen = entry["home_comparison"]["arms"]["qwen"]["single_seat"]
            delta = qwen["vs_hot_original"]["ndcg10"]
            x, y = qwen["restored_per_100"], delta["delta"]
            low, high = delta["ci_95"]
            points.append((x, y))
            is_primary = abs(setting["margin"] - 0.20) < 1e-9
            ax.errorbar(
                x, y, yerr=[[y - low], [high - y]], color=color, fmt="o", capsize=5,
                markersize=9.0 if is_primary else 7.2,
                markerfacecolor=color if is_primary else paper, markeredgewidth=2.1,
                linewidth=2.0, label=f"Margin {setting['margin']:.2f}" + (" (Primary)" if is_primary else ""),
                zorder=4,
            )
            ax.annotate(
                f"m = {setting['margin']:.2f}", (x, y), xytext=(10, 6 if is_primary else -14),
                textcoords="offset points", fontsize=9.5, color=color,
                fontweight="bold" if is_primary else "normal",
            )
        xs, ys = zip(*points)
        ax.plot(xs, ys, color="#D6D4CB", linestyle="-", linewidth=1.3, zorder=2)
        xlim_max = max(1.68, max(xs) * 1.18)
        ylim_top = max(0.0020, ax.get_ylim()[1])
        ax.fill_between([1.0, xlim_max], -0.003, ylim_top, color="#1F6E4A", alpha=0.06, zorder=0, label="Joint target zone")
        ax.axhline(0, color=ink, linewidth=1.1, zorder=1)
        ax.axhline(-0.003, color="#C1121F", linestyle="--", linewidth=1.4, label="Quality floor (−0.003)")
        ax.axvline(1, color="#1F6E4A", linestyle=":", linewidth=1.4, label="Recovery goal (1.0 / 100)")
        ax.set_title(
            f"Exposure Recovery vs. Ranking Quality  ·  ε = {epsilon:g}",
            loc="left", fontweight="normal", fontsize=13, pad=12,
        )
        ax.set(
            xlabel="Recovered Lost 4–5★ Films / 100 Requests",
            ylabel="ΔnDCG@10 vs. Popularity",
            xlim=(0, xlim_max),
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=grid, linewidth=0.9)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9.5)
        fig.tight_layout()
        fig.savefig(path, dpi=220, facecolor=paper, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)


def render_showcase(
    bundle: dict, output: Path, *, evidence: Path | None = None, user_audit: Path | None = None,
    agreement: Path | None = None,
) -> str:
    output.mkdir(parents=True, exist_ok=True)
    figures = {}
    for row in bundle["settings"][0]["summary"]["by_epsilon"]:
        epsilon = row["epsilon"]
        path = output / f"tradeoff-epsilon-{epsilon:g}.png"
        plot_tradeoff(bundle, epsilon, path)
        figures[str(epsilon)] = "data:image/png;base64," + b64encode(path.read_bytes()).decode()
    from .presentation_data import build_presentation_data
    presentation = build_presentation_data(output.parent)
    encoded = json.dumps(
        {**bundle, "figures": figures, "presentation": presentation}, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).replace("<", "\\u003c")
    research = ""
    navigation = ""
    if evidence is None:
        saved_evidence = result_path(output.parent, "evidence")
        if (saved_evidence / "results.json").is_file():
            evidence = saved_evidence
    from .paper_improvements import confirmation_section_en, evidence_gallery_en, exploration_section_en
    research = ""
    navigation = ""
    if evidence is not None:
        navigation = '<a href="#research">Evidence</a>'
    if user_audit is None and (result_path(output.parent, "user-audit/results.json")).is_file():
        user_audit = result_path(output.parent, "user-audit")
    if user_audit is not None:
        audit = json.loads((user_audit / "results.json").read_text(encoding="utf-8"))
        if evidence is None or audit["source_sha256"]["results.json"] != sha256((evidence / "results.json").read_bytes()).hexdigest():
            raise ValueError("User audit must match the embedded evidence results. Rebuild it with lost-movies user-audit.")
    if agreement is None and (result_path(output.parent, "agreement/results.json")).is_file():
        agreement = result_path(output.parent, "agreement")
    if agreement is not None:
        saved_agreement = json.loads((agreement / "results.json").read_text(encoding="utf-8"))
        if evidence is None or saved_agreement["reference_evidence_sha256"] != sha256((evidence / "results.json").read_bytes()).hexdigest():
            raise ValueError("Agreement comparison must match the embedded evidence results.")
    if evidence is not None:
        research = evidence_gallery_en(evidence, user_audit, agreement)
    audit_html = ""
    agreement_html = ""
    confirmation_html = ""
    study_status = "Interactive lab uses the 117-user calibration split; no held-out confirmation attached."
    confirmation_dir = result_path(output.parent, "confirmation")
    if (confirmation_dir / "results.json").is_file():
        from .confirmation_figures import validate_confirmation_link
        confirmed = json.loads((confirmation_dir / "results.json").read_text(encoding="utf-8"))
        if evidence is None:
            raise ValueError("Confirmation requires its matching calibration evidence snapshot.")
        validate_confirmation_link(confirmed, evidence / "results.json")
        confirmation_html = confirmation_section_en(confirmed, confirmation_dir)
        navigation = '<a href="#confirmation">Confirmation</a>' + navigation
        study_status = "Interactive lab and ablations run on the 117-user calibration split; the 121-user held-out confirmation is sealed and reported separately."
    exploration_html = exploration_section_en(output.parent)
    if exploration_html:
        navigation = '<a href="#exploration">Exploration</a>' + navigation
    return (
        files("lost_movies").joinpath("showcase.html").read_text(encoding="utf-8")
        .replace("/* FONT-FACES */", book_font_faces_css(), 1)
        .replace("<!-- DATA -->", encoded, 1).replace("<!-- EVIDENCE -->", research, 1)
        .replace("<!-- EVIDENCE_NAV -->", navigation, 1).replace("<!-- USER_AUDIT -->", audit_html, 1)
        .replace("<!-- AGREEMENT -->", agreement_html, 1)
        .replace("<!-- EXPLORATION -->", exploration_html, 1)
        .replace("<!-- CONFIRMATION -->", confirmation_html, 1).replace("<!-- STUDY_STATUS -->", study_status, 1)
    )

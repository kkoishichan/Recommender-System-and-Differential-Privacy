# Lost Movies

**Exposure recovery and utility trade-offs under user-level differential privacy**

**Live demo:** https://kkoishichan.github.io/Recommender-System-and-Differential-Privacy/

## The project

Popularity is one of the strongest signals in a recommender, and it is computed from users' watch histories. Publishing it with user-level differential privacy means adding Laplace noise to every film's popularity score. That hides any single user's history, but it also reshuffles the candidate list. Some films a viewer would later rate 4–5 stars drop out of their top-100 candidates and are never shown to them. We call these the *lost movies*.

The project measures how many films are lost on MovieLens 1M and asks whether public plot summaries can bring them back. The pipeline has two stages:

- **Candidates (top 100).** 80 slots go to the noisy popularity list. The remaining 20 go to films outside it that match the viewer's history by content: genre, TF-IDF over plot text, or Qwen3 plot embeddings. The plots are public, so this recall spends no extra privacy budget.
- **Homepage (top 10).** The original ranker keeps its order. A slot-10 rule may swap the tenth film for a recovered candidate when its plot similarity is clearly higher.

Evaluation replays each viewer's history up to a cutoff and checks which recommended films they later rated highly. Rules were tuned on 117 calibration viewers, then frozen and run once on 121 unseen viewers, at ε = 0.5, 1 and 2.

**Findings.** At ε = 0.5 on the calibration set, noise pushes 284.9 future 4–5★ film events out of the top 100 per 100 requests. Plot recall brings 42.5 of them back into the candidates, but the original ranker puts none of them on the homepage. On the 121 unseen viewers, the slot-10 rule put 1.32 per 100 requests back on the homepage. But net high-rated hits on the homepage fell by 5.66 per 100 requests, so the quality target was not met. Two later variants explored on the calibration set only, multi-interest matching (v3) and a prior-aware hybrid (v4), improved quality point estimates without settling the trade-off. Recovering exposure and preserving ranking quality pull in opposite directions.

## The demo

The demo is a single self-contained page that walks through the project in chapters:

- **Feel user-level differential privacy.** An illustration of how noise at each ε pushes films out of the candidate list and how plot recall brings them back, next to archived counts.
- **Formal privacy model.** The mechanism, its sensitivity and why plot recall adds no privacy cost.
- **Beat the Ranker (#10).** A blind duel on real viewers: step through clean pool → privacy noise → plot recall → seat #10, decide whether to keep or swap the tenth film, then reveal the viewer's actual rating. Controls for ε, recall method, ranker and swap margin.
- **Recovery–utility trade-offs.** Calibration curves for each privacy budget.
- **Sealed audit on 121 unseen viewers.** The held-out result with 95% intervals.
- **Method evolution (v1 → v3 → v4)** and a gallery of supporting figures.

## Opening the demo

**Online:** open the [live demo](https://kkoishichan.github.io/Recommender-System-and-Differential-Privacy/) in any modern desktop browser.

**Offline:** download [`index.html`](index.html) (or clone the repository) and open it in a browser. Everything, including fonts, figures and data, is embedded in the single file, so no server, installation or network connection is needed.

**Navigation:**

| Key | Action |
| --- | --- |
| `↓` / `↑` | Next / previous screen |
| `1`–`7`, `0` | Jump to a chapter / back to the cover |
| `[` / `]` | Previous / next step in the duel |
| `B` | Reveal or hide the viewer's future rating |
| `R` | Reset the duel |
| `←` / `→` | Flip through figures |
| `F` | Fullscreen |
| `?` | Show all shortcuts |

Binary files (sample arrays, figures) are stored with Git LFS. Run `git lfs install` before cloning, or `git lfs pull` afterwards.

## Repository layout

```
index.html              the demo (single self-contained page)
src/lost_movies/        experiment code and page renderer
tests/                  unit tests
scripts/                result verification and calibration replay
protocols/              protocols frozen before each run, with input and source hashes
results/
  calibration/          117 calibration viewers: policy audit, per-user audit, agreement gate
  confirmation/         frozen rule on 121 unseen viewers
  exploration/          seat-#10 studies: v2 audit and gate, v3 top-2 interests, v4 hybrid
  showcase/             data behind the demo and its render manifest
  verification/         acceptance logs
```

Each results folder holds a `results.json` with the statistics and intervals, the per-viewer, per-noise-draw arrays they were computed from (`samples-epsilon-*.npz`), and the figures as PNG, PDF and SVG.

## Verifying the results

Python 3.10 or newer. The check needs neither the raw datasets nor a GPU nor a network connection:

```bash
python -m pip install -e .
python scripts/verify_project.py
```

It recomputes every archived point estimate from the saved arrays, checks the hashes in `protocols/`, runs the unit tests and checks that the demo matches the archived results.

To re-render the demo page and figures from the saved results, without rerunning any experiment:

```bash
python -m pip install -e '.[showcase]'
lost-movies render
```

The public archive uses opaque `archive-…` identifiers in place of historical Git commit IDs. The checksums cover the published files after removing identifying text. The numerical results and sample arrays are unchanged.

## Rerunning the experiments

Rerunning from scratch downloads the public datasets and, for the Qwen recall, the embedding model:

```bash
python -m pip install -e '.[qwen,showcase]'
lost-movies prepare                     # download MovieLens 1M and CMU plot summaries into data/
lost-movies run --methods genre tfidf qwen
lost-movies evidence --output-dir results/runs/evidence
```

`lost-movies --help` lists the other commands (`compare`, `showcase`, `user-audit`, `agreement`, `confirm`). Commands that rebuild an archived result (`evidence`, `showcase`, `user-audit`, `agreement`) write to its archived folder by default, so pass `--output-dir results/runs/<name>` as above to keep the archive intact. Other runs go to `results/runs/`, which Git ignores. `confirm` only runs when the local data and Qwen vectors match the hashes frozen in `protocols/confirmation-v1.json`. The frozen vectors are not published, and re-encoding on other hardware may not reproduce them bit for bit.

## Data and models

- Ratings: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) (GroupLens)
- Plot summaries: [CMU Movie Summary Corpus](https://www.cs.cmu.edu/~ark/personas/) (CC BY-SA)
- Embeddings: [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- Font: ET Book, embedded in the pages (license in `src/lost_movies/fonts/`)

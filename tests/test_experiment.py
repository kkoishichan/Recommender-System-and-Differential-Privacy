from datetime import date
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

import numpy as np

from lost_movies.data import (
    Dataset, Film, Profile, Rating, bounded_histogram, load_dataset, normalize_title, profile_from_ratings,
)
from lost_movies.experiment import SingleSeatRanker, Study


class DataTests(TestCase):
    def test_removing_one_user_changes_at_most_one_unit(self):
        records = {1: {0, 2}, 2: {0, 1, 2}}
        complete = bounded_histogram(records, 4)
        without_one = bounded_histogram({2: records[2]}, 4)
        np.testing.assert_allclose(complete, [5 / 6, 1 / 3, 5 / 6, 0])
        self.assertAlmostEqual(np.abs(complete - without_one).sum(), 1)

    def test_history_and_labels_are_separated_at_the_anchor(self):
        ratings = [Rating(item, 4, item) for item in range(16)]
        ratings.extend([Rating(16, 2, 18), Rating(17, 5, 11)])
        profile = profile_from_ratings(9, ratings, cutoff=12)
        self.assertEqual(profile.anchor, 11)
        self.assertEqual(len(profile.history), 5)
        self.assertTrue(all(rating.timestamp <= profile.anchor for rating in profile.history))
        self.assertEqual(set(profile.future), {12, 13, 14, 15})
        self.assertFalse(profile.seen.intersection(profile.future))

    def test_only_normalizes_title_characters_and_articles(self):
        self.assertEqual(normalize_title("Fifth Element, The"), normalize_title("The Fifth Element"))
        self.assertEqual(normalize_title("Amélie"), normalize_title("Amelie"))
        self.assertNotEqual(normalize_title("RoboCop 2"), normalize_title("RoboCop 3"))

    def test_revised_calibration_heat_uses_neither_evaluation_tail(self):
        movies = [f"{item}::Film {item} (1999)::Drama" for item in range(1, 15)]
        ratings = [f"10::{item}::5::{item}" for item in range(1, 11)]
        ratings.extend(["10::11::5::978307200", "11::12::5::1", "15::13::5::1", "12::14::5::1"])
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "movies.zip"
            with ZipFile(archive, "w") as data:
                data.writestr("ml-1m/movies.dat", "\n".join(movies))
                data.writestr("ml-1m/ratings.dat", "\n".join(ratings))
            legacy = load_dataset(archive, date(2001, 1, 1), "calibration")
            revised = load_dataset(archive, date(2001, 1, 1), "calibration", protocol="revised")
        self.assertEqual(revised.profiles, legacy.profiles)
        self.assertEqual([profile.user_id for profile in revised.profiles], [10])
        np.testing.assert_array_equal(legacy.heat, [0] * 11 + [1, 0, 1])
        np.testing.assert_array_equal(revised.heat, [0] * 11 + [0, 1, 1])


class RecallTests(TestCase):
    def test_recommendations_use_no_future_labels_or_unreleased_heat(self):
        films = tuple(Film(i, f"Film {i}", 1999, ("Drama",)) for i in range(130))
        history = tuple(Rating(i, 4, i) for i in range(125, 130))
        profile = Profile(10, 130, history, frozenset(range(125, 130)), {90: Rating(90, 5, 140)})
        changed_profile = replace(profile, future={9: Rating(9, 4, 140), 99: Rating(99, 5, 145)})
        features = {
            name: np.random.default_rng(seed).random((130, 8))
            for name, seed in (("genre", 1), ("tfidf", 2), ("qwen", 3))
        }
        first = Study(Dataset(films, (profile,), np.zeros(130), 1), features, ["tfidf", "qwen"])
        changed = Study(Dataset(films, (changed_profile,), np.ones(130), 2), features, ["tfidf", "qwen"])
        published_heat = np.random.default_rng(12).random(130)
        first_slate, changed_slate = first.rank(published_heat), changed.rank(published_heat)
        first_ranker = SingleSeatRanker(first.seen, first.affinity["tfidf"], first.affinity["qwen"], margin=.2)
        changed_ranker = SingleSeatRanker(changed.seen, changed.affinity["tfidf"], changed.affinity["qwen"], margin=.2)
        for arm in ("hot", "tfidf", "qwen"):
            np.testing.assert_array_equal(first_slate.ranked[arm], changed_slate.ranked[arm])
            np.testing.assert_array_equal(
                first_ranker.homepage(first_slate.ranked[arm]),
                changed_ranker.homepage(changed_slate.ranked[arm]),
            )
        first_ranker.require_agreement = changed_ranker.require_agreement = True
        np.testing.assert_array_equal(
            first_ranker.homepage(first_slate.ranked["qwen"]),
            changed_ranker.homepage(changed_slate.ranked["qwen"]),
        )

    def test_agreement_gate_abstains_when_only_one_signal_supports_the_challenger(self):
        seen = np.zeros((2, 130), dtype=bool)
        tfidf = np.tile(np.arange(130, dtype=float), (2, 1))
        qwen = tfidf.copy()
        qwen[0, 50], qwen[0, 129] = 1000, 999
        ordering = list(range(9)) + [50, 129] + [i for i in range(9, 129) if i != 50]
        ranked = np.tile(ordering[:100], (2, 1))
        base = SingleSeatRanker(seen, tfidf, qwen, margin=.2)
        gate = SingleSeatRanker(seen, tfidf, qwen, margin=.2, require_agreement=True)
        np.testing.assert_array_equal(base.homepage(ranked)[:, -1], [129, 129])
        np.testing.assert_array_equal(gate.homepage(ranked)[:, -1], [50, 129])
        np.testing.assert_array_equal(gate.homepage(ranked)[:, :9], ranked[:, :9])

    def test_same_budget_and_ranker_track_additions_and_displacements(self):
        films = tuple(Film(i, f"Film {i}", 1999, ("Drama",)) for i in range(130))
        history = tuple(Rating(i, 4, i) for i in range(125, 130))
        future = {i: Rating(i, 5, 132) for i in (90, 99, 104)}
        profile = Profile(1, 130, history, frozenset(range(125, 130)), future)
        heat = np.arange(130, 0, -1, dtype=float)
        study = Study(Dataset(films, (profile,), heat, 1), {"genre": np.ones((130, 1))}, ["genre"])
        reference = study.rank(heat)
        noisy_heat = heat.copy()
        noisy_heat[99] = 25.5
        noisy = study.rank(noisy_heat)

        for arm in ("hot", "genre"):
            self.assertEqual(noisy.masks[arm].sum(), 100)
            self.assertFalse((study.seen & noisy.masks[arm]).any())
        self.assertTrue(noisy.masks["genre"][0, :80].all())
        self.assertEqual(np.flatnonzero(study.lost(reference, noisy)[0]).tolist(), [99])
        self.assertTrue(noisy.locked_above_home[0, 99])
        audit = study.trace(reference, noisy, "genre")
        self.assertEqual({key: value.item() for key, value in audit.items()}, {
            "restored": 1,
            "restored_top10": 0,
            "added": 2,
            "displaced": 1,
            "net": 1,
        })

    def test_single_seat_preserves_first_nine_and_requires_a_better_high_score(self):
        seen = np.zeros((3, 125), dtype=bool)
        seen[:, 124] = True
        affinities = np.repeat(np.arange(125, dtype=float)[None, :], 3, axis=0)
        affinities[:, 122] = affinities[:, 123]
        ranked = np.tile(np.arange(100), (3, 1))
        ranked[0, 10:12] = [122, 123]
        ranked[1, 9:11] = [123, 122]
        before = ranked.copy()

        ranker = SingleSeatRanker(seen, affinities, affinities)
        home = ranker.homepage(ranked)

        np.testing.assert_array_equal(ranked, before)
        np.testing.assert_array_equal(home[:, :9], ranked[:, :9])
        # First row breaks the challenger tie by rank. The second has a tied incumbent.
        # The third row has no challenger that reaches the catalog-wide threshold.
        np.testing.assert_array_equal(home[:, -1], [122, 123, 9])

        _, gains = ranker.challenger(ranked)
        stricter = SingleSeatRanker(seen, affinities, affinities, margin=gains[0])
        np.testing.assert_array_equal(stricter.homepage(ranked), ranked[:, :10])

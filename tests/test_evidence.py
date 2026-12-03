from unittest import TestCase

import numpy as np

from lost_movies.data import Dataset, Film, Profile, Rating
from lost_movies.evidence import expected_random_record, record, recovery_oracle, summarize_arrays
from lost_movies.experiment import HOME_BOOTSTRAP_REPEATS, Study, paired_interval


class EvidenceTests(TestCase):
    def setUp(self):
        films = tuple(Film(i, f"Film {i}", 1999, ("Drama",)) for i in range(125))
        profiles = tuple(
            Profile(10 * (row + 1), 5, (), frozenset(), {item: Rating(item, 5, 10) for item in likes})
            for row, likes in enumerate(((9, 40), (41,), (8, 10, 60), (9,)))
        )
        self.study = Study(Dataset(films, profiles, np.ones(125), 1), {"genre": np.ones((125, 1))}, [])
        self.ranked = np.tile(np.arange(100), (4, 1))
        self.lost = np.zeros((4, 125), dtype=bool)
        self.lost[0, 40] = self.lost[1, 41] = self.lost[2, 8] = self.lost[2, 60] = True

    def test_random_expectation_equals_enumerating_every_candidate(self):
        swap = np.array([True, True, False, True])
        original = self.ranked[:, :10]
        samples = []
        for position in range(10, 100):
            home = original.copy()
            home[swap, -1] = self.ranked[swap, position]
            samples.append(record(self.study, home, original, self.lost))
        expected = expected_random_record(self.study, self.ranked, swap, self.lost)
        for metric in expected:
            np.testing.assert_allclose(expected[metric], np.mean([sample[metric] for sample in samples], axis=0))

    def test_oracle_bounds_every_possible_single_seat_without_quality_loss(self):
        original = self.ranked[:, :10]
        oracle = recovery_oracle(self.ranked, self.lost)
        np.testing.assert_array_equal(oracle[:, :9], original[:, :9])
        oracle_recovery = self.lost[self.study.rows, oracle].sum(axis=1)
        for position in range(9, 100):
            alternative = original.copy()
            alternative[:, -1] = self.ranked[:, position]
            self.assertTrue(np.all(self.lost[self.study.rows, alternative].sum(axis=1) <= oracle_recovery))
        before = self.study.homepage_quality(original)["ndcg10"]
        after = self.study.homepage_quality(oracle)["ndcg10"]
        self.assertTrue(np.all(after >= before))
        np.testing.assert_array_equal(oracle[:, -1], [40, 41, 60, 9])

    def test_batched_intervals_match_original_paired_bootstrap(self):
        values = np.random.default_rng(34).normal(size=(7, 9))
        result = summarize_arrays({"outcome": values, "paired_difference": values - 1})
        np.testing.assert_allclose(
            result["outcome"]["ci_95"], paired_interval(values, repeats=HOME_BOOTSTRAP_REPEATS), atol=1e-12,
        )
        np.testing.assert_allclose(
            result["paired_difference"]["ci_95"], np.array(result["outcome"]["ci_95"]) - 1, atol=1e-12,
        )

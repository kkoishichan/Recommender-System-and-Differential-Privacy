from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lost_movies.data import Dataset, Film, Profile, Rating
from lost_movies.embeddings import genre_vectors
from lost_movies.evidence import collect_samples
from lost_movies.experiment import SingleSeatRanker, Study
from lost_movies import seat_audit_v2 as audit
from lost_movies import seat_gate_v2 as gate


def synthetic_study(users: int = 6, films: int = 220, seed: int = 7):
    rng = np.random.default_rng(seed)
    genres = ("Drama", "Comedy", "Action", "Horror", "Romance")
    catalog = tuple(Film(i + 1, f"Film {i}", 1990, tuple(rng.choice(genres, 2, replace=False))) for i in range(films))
    profiles = []
    for row in range(users):
        picks = rng.choice(films, 40, replace=False)
        history = tuple(Rating(int(item), 5, 100 + k) for k, item in enumerate(picks[:5]))
        seen = frozenset(int(item) for item in picks[:15])
        future = {int(item): Rating(int(item), 5, 10_000) for item in picks[15:40]}
        profiles.append(Profile(10 * (row + 1), 200, history, seen, future))
    heat = rng.gamma(1.5, 4.0, films)
    dataset = Dataset(catalog, tuple(profiles), heat, 500)
    tfidf = np.abs(rng.normal(size=(films, 30)))
    tfidf /= np.linalg.norm(tfidf, axis=1, keepdims=True)
    qwen = rng.normal(size=(films, 16))
    qwen /= np.linalg.norm(qwen, axis=1, keepdims=True)
    study = Study(dataset, {"genre": genre_vectors(catalog), "tfidf": tfidf, "qwen": qwen}, ["tfidf", "qwen"])
    has_plot = rng.random(films) > .3
    return study, qwen, has_plot


class SeatAuditTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study, cls.qwen, cls.has_plot = synthetic_study()
        cls.ranker = SingleSeatRanker(cls.study.seen, cls.study.affinity["tfidf"], cls.study.affinity["qwen"], margin=.2)
        cls.seeds = np.arange(1627, 1637)
        cls.saved = {}
        for epsilon in (.5, 1.0):
            samples = collect_samples(cls.study, epsilon, len(cls.seeds), int(cls.seeds[0]))
            samples["user_ids"] = np.array([p.user_id for p in cls.study.dataset.profiles])
            samples["noise_seeds"] = cls.seeds
            cls.saved[epsilon] = samples
        parts = [audit.export_epsilon(cls.study, cls.ranker, eps, cls.seeds, cls.saved[eps], cls.has_plot, cls.qwen)
                 for eps in (.5, 1.0)]
        table = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
        cls.table = {name: table[name] for name in (*audit.KEY, *audit.IDS, *audit.FEATURES)}

    def test_replay_reproduces_saved_arrays_and_keys_are_unique(self):
        audit.check_feature_table(self.table, len(self.study.dataset.profiles), len(self.seeds))
        self.assertEqual(len(self.table["user_id"]), 2 * 6 * 10)
        np.testing.assert_array_equal(
            self.table["base_swap"][self.table["epsilon"] == .5],
            (self.saved[.5]["qwen_joint20__swaps_per_100"] > 0).ravel(),
        )

    def test_tampered_evidence_is_rejected(self):
        broken = dict(self.saved[.5])
        broken["qwen_joint20__ndcg10"] = broken["qwen_joint20__ndcg10"] + 1e-9
        with self.assertRaises(ValueError):
            audit.export_epsilon(self.study, self.ranker, .5, self.seeds, broken, self.has_plot, self.qwen)

    def test_outcome_columns_cannot_be_exported(self):
        leaky = {**self.table, "future_hit": np.zeros(len(self.table["user_id"]))}
        with self.assertRaises(ValueError):
            audit.check_feature_table(leaky, 6, 10)

    def test_features_do_not_depend_on_future_labels(self):
        slate = next(iter(__import__("lost_movies.experiment", fromlist=["noisy_slates"]).noisy_slates(
            self.study, .5, 1, 1627)))
        coherence, max_sim = audit.history_geometry(self.study, self.qwen)
        before, *_ = audit.request_features(self.study, self.ranker, slate, self.has_plot, coherence, max_sim)
        self.study.positive[:] = ~self.study.positive
        try:
            after, *_ = audit.request_features(self.study, self.ranker, slate, self.has_plot, coherence, max_sim)
        finally:
            self.study.positive[:] = ~self.study.positive
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])

    def test_csv_round_trip_and_diagnostics_partition_swaps(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "features.csv"
            audit.write_csv(self.table, path)
            loaded = audit.read_csv(path)
        for name in self.table:
            np.testing.assert_array_equal(loaded[name], self.table[name])
        report = audit.diagnose(loaded, self.saved)
        for entry in report["by_epsilon"]:
            self.assertEqual(sum(entry["class_totals"].values()), entry["swaps"])
            for bins in entry["features"].values():
                self.assertEqual(sum(b["swaps"] for b in bins), entry["swaps"])


class SeatGateTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        draws, users = 8, 5
        self.saved = {"user_ids": np.arange(10, 60, 10), "noise_seeds": np.arange(1627, 1627 + draws)}
        swap = rng.random((draws, users)) < .6
        for policy in ("qwen_joint20", "qwen_original", "hot_original"):
            for metric in gate.METRICS:
                self.saved[f"{policy}__{metric}"] = rng.integers(0, 3, (draws, users)) * 100.0
            self.saved[f"{policy}__ndcg10"] = rng.random((draws, users))
        self.saved["qwen_joint20__swaps_per_100"] = 100 * swap
        self.saved["qwen_original__swaps_per_100"] = np.zeros((draws, users))
        users_grid, seeds_grid = np.meshgrid(self.saved["user_ids"], self.saved["noise_seeds"])
        order = rng.permutation(draws * users)  # CSV order must not matter
        self.features = {
            "epsilon": np.full(draws * users, .5), "noise_seed": seeds_grid.ravel()[order],
            "user_id": users_grid.ravel()[order], "base_swap": swap.ravel()[order],
            "fixed_ranker_gap": rng.normal(0, 1, draws * users),
            "challenger_noisy_heat_rank": rng.integers(1, 800, draws * users),
            "incumbent_joint": rng.random(draws * users),
        }

    def evaluate(self, features=None, saved=None):
        return gate.evaluate_epsilon(features or self.features, .5, saved or self.saved, repeats=50)

    def test_allow_all_equals_joint_rule_and_block_all_equals_original(self):
        position = gate.align(self.features, .5, self.saved)
        keep_all = self.features["base_swap"][position]
        allowed = gate.gated_outcomes(keep_all, self.saved)
        blocked = gate.gated_outcomes(np.zeros_like(keep_all), self.saved)
        for metric in gate.METRICS:
            joint = np.where(keep_all, self.saved[f"qwen_joint20__{metric}"], self.saved[f"qwen_original__{metric}"])
            np.testing.assert_array_equal(allowed[metric], joint)
            np.testing.assert_array_equal(blocked[metric], self.saved[f"qwen_original__{metric}"])

    def test_gates_only_cancel_existing_swaps(self):
        for keep in gate.decide(self.features).values():
            self.assertFalse(np.any(keep & ~self.features["base_swap"]))

    def test_misaligned_or_duplicate_keys_raise(self):
        shifted = {**self.features, "user_id": self.features["user_id"] + 1}
        with self.assertRaises(ValueError):
            self.evaluate(shifted)
        duplicate = {name: np.concatenate([values, values[:1]]) for name, values in self.features.items()}
        with self.assertRaises(ValueError):
            self.evaluate(duplicate)
        missing = {name: values[1:] for name, values in self.features.items()}
        with self.assertRaises(ValueError):
            self.evaluate(missing)

    def test_future_labels_do_not_change_decisions(self):
        _, before = self.evaluate()
        relabelled = dict(self.saved)
        for metric in ("gained_hit_per_100", "lost_hit_per_100", "restored_per_100", "ndcg10"):
            relabelled[f"qwen_joint20__{metric}"] = self.saved[f"qwen_joint20__{metric}"][::-1].copy()
        _, after = self.evaluate(saved=relabelled)
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])

    def test_base_swap_must_match_saved_arrays(self):
        flipped = {**self.features, "base_swap": ~self.features["base_swap"]}
        with self.assertRaises(ValueError):
            self.evaluate(flipped)

    def test_report_has_targets_for_every_policy(self):
        entry, _ = self.evaluate()
        self.assertEqual(set(entry["verdicts"]), {"no_swap", "joint20", *gate.GATES})
        no_swap = entry["statistics"]["no_swap"]
        self.assertEqual(no_swap["swaps_per_100"]["mean"], 0)

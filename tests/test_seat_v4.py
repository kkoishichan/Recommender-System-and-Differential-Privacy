from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lost_movies import seat_hybrid_v4 as v4
from lost_movies import seat_history_v3 as v3
from lost_movies.data import Rating
from lost_movies.embeddings import genre_vectors
from lost_movies.layout import result_path
from lost_movies.evidence import collect_samples
from lost_movies.experiment import Study, log_popularity
from test_seat_v2 import synthetic_study


class HybridDecisionTests(TestCase):
    def test_average_ranks_ties_and_endpoints(self):
        fixed = np.array([[0., 0., *range(1, 99)]])
        percentiles = v4.candidate_percentiles(fixed)
        self.assertEqual(percentiles[0, 0], .5 / 99)
        self.assertEqual(percentiles[0, 1], .5 / 99)
        self.assertEqual(percentiles[0, -1], 1.)
        np.testing.assert_array_equal(v4.candidate_percentiles(np.zeros((2, 100))), np.full((2, 100), .5))

    def test_eligibility_is_applied_before_hybrid_argmax(self):
        fixed = np.arange(99., -1., -1.)[None, :]
        joint = np.zeros_like(fixed)
        joint[0, 9], joint[0, 10], joint[0, 20] = .1, .89, .9
        home = v4.hybrid_positions(fixed, joint, np.array([.9]), "seat10_a3")
        # Position 10 has a higher hybrid score but fails q95; equality at position 20 qualifies.
        self.assertEqual(home[0, -1], 20)
        np.testing.assert_array_equal(home[0, :9], np.arange(9))

    def test_no_eligible_challenger_and_exact_tie_do_not_swap(self):
        fixed = np.zeros((2, 100)); joint = np.full_like(fixed, .5)
        for policy in ("seat10_a3", "seat10_a5", "seat10_a7"):
            home = v4.hybrid_positions(fixed, joint, np.array([.6, .5]), policy)
            np.testing.assert_array_equal(home, np.tile(np.arange(10), (2, 1)))

    def test_challenger_ties_preserve_original_order(self):
        fixed = np.zeros((1, 100)); joint = np.zeros_like(fixed)
        joint[0, [30, 45]] = .95
        self.assertEqual(v4.hybrid_positions(fixed, joint, np.array([.9]), "seat10_a3")[0, -1], 30)

    def test_all_single_seat_weights_keep_first_nine(self):
        rng = np.random.default_rng(19)
        fixed = np.sort(rng.normal(size=(12, 100)), axis=1)[:, ::-1]
        joint = rng.random((12, 100))
        for policy in ("seat10_a3", "seat10_a5", "seat10_a7"):
            home = v4.hybrid_positions(fixed, joint, np.full(12, .8), policy)
            np.testing.assert_array_equal(home[:, :9], np.tile(np.arange(9), (12, 1)))
            self.assertTrue(np.all((home[:, -1] == 9) | (home[:, -1] >= 10)))

    def test_full_home_control_is_stable_unrestricted_hybrid_top_ten(self):
        fixed = np.zeros((1, 100)); joint = np.arange(100)[None, :] / 100
        home = v4.hybrid_positions(fixed, joint, np.array([1.]), "top10_a3")
        np.testing.assert_array_equal(home[0], np.arange(99, 89, -1))
        tied = v4.hybrid_positions(fixed, np.zeros_like(fixed), np.array([1.]), "top10_a3")
        np.testing.assert_array_equal(tied[0], np.arange(10))

    def test_invalid_shapes_and_nonfinite_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            v4.candidate_percentiles(np.zeros((2, 99)))
        with self.assertRaises(ValueError):
            v4.candidate_percentiles(np.full((2, 100), np.nan))
        with self.assertRaises(ValueError):
            v4.hybrid_positions(np.zeros((1, 100)), np.zeros((1, 99)), np.array([.9]), "seat10_a3")


class HybridTraceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study, cls.vectors, _ = synthetic_study(users=3)
        cls.seeds = np.arange(1627, 1630)
        cls.evidence = collect_samples(cls.study, .5, len(cls.seeds), int(cls.seeds[0]))
        cls.evidence.update(user_ids=np.array([p.user_id for p in cls.study.dataset.profiles]), noise_seeds=cls.seeds)
        cls.history, _ = v3.collect(cls.study, cls.vectors, .5, cls.seeds, cls.evidence)
        cls.samples, cls.errors = v4.collect(cls.study, cls.vectors, .5, cls.seeds, cls.evidence, cls.history)

    def test_replay_matches_both_frozen_baselines_and_saved_npz_roundtrip(self):
        self.assertLess(max(self.errors.values()), 1e-12)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "samples-epsilon-0.5.npz"
            np.savez_compressed(path, **self.samples)
            with np.load(path, allow_pickle=False) as archive:
                samples = dict(archive)
        report = v4.audit_samples(samples, self.evidence, self.history, production=False)
        self.assertLess(report["max_absolute_error"], 1e-12)
        for policy in v4.BASELINES:
            saved = self.history if policy == v4.V3 else self.evidence
            for metric in v4.FROZEN_METRICS:
                np.testing.assert_allclose(samples[f"replay_{policy}__{metric}"], saved[f"{policy}__{metric}"], rtol=0, atol=1e-12)

    def test_future_ratings_do_not_change_candidates_scores_or_decisions(self):
        dataset = self.study.dataset
        profiles = tuple(replace(p, future={i: Rating(i, 4, 999_999) for i in range(80, 100)}) for p in dataset.profiles)
        altered = Study(replace(dataset, profiles=profiles),
            {"genre": genre_vectors(dataset.films), "tfidf": self.vectors, "qwen": self.vectors}, ["qwen"])
        altered.affinity["tfidf"] = self.study.affinity["tfidf"].copy()
        histories = [v3.make_rankers(s, self.vectors)[v4.V3] for s in (self.study, altered)]
        outputs = []
        for study, ranker in zip((self.study, altered), histories):
            slate = study.rank(dataset.heat)
            ranked = slate.ranked["qwen"]
            fixed = log_popularity(slate.heat)[ranked] + study.affinity["genre"][study.rows, ranked]
            joint = ranker.score[study.rows, ranked]
            outputs.append((ranked, fixed, joint, {p: v4.hybrid_positions(fixed, joint, ranker.threshold, p) for p in v4.ALPHAS}))
        for i in range(3):
            np.testing.assert_array_equal(outputs[0][i], outputs[1][i])
        for policy in v4.ALPHAS:
            np.testing.assert_array_equal(outputs[0][3][policy], outputs[1][3][policy])

    def test_tampered_baseline_and_decision_trace_are_rejected(self):
        broken = {**self.evidence, "qwen_joint20__ndcg10": self.evidence["qwen_joint20__ndcg10"] + 1e-8}
        with self.assertRaises(ValueError):
            v4.collect(self.study, self.vectors, .5, self.seeds, broken, self.history)
        broken_trace = dict(self.samples)
        broken_trace["seat10_a3__home_movie_ids"] = self.samples["seat10_a3__home_movie_ids"].copy()
        broken_trace["seat10_a3__home_movie_ids"][0, 0, 0] += 1
        with self.assertRaises(ValueError):
            v4.audit_samples(broken_trace, self.evidence, self.history, production=False)

    def test_confirmation_users_and_misaligned_keys_are_rejected(self):
        wrong = {**self.evidence, "user_ids": self.evidence["user_ids"] + 1}
        with self.assertRaises(ValueError):
            v4.collect(self.study, self.vectors, .5, self.seeds, wrong, self.history)
        with self.assertRaises(ValueError):
            v4.check_grid(wrong["user_ids"], self.seeds, wrong)
        wrong = {**self.evidence, "noise_seeds": self.seeds + 1}
        with self.assertRaises(ValueError):
            v4.collect(self.study, self.vectors, .5, self.seeds, wrong, self.history)

    def test_archived_baseline_seat_identity_cannot_be_changed(self):
        broken = dict(self.history)
        broken[f"{v4.V3}__seat10_movie_id"] = self.history[f"{v4.V3}__seat10_movie_id"] + 1
        with self.assertRaises(ValueError):
            v4.audit_samples(self.samples, self.evidence, broken, production=False)

    def test_full_home_metrics_detect_reordering_when_tenth_item_is_unchanged(self):
        original = np.arange(1, 11)[None, :]
        home = original.copy(); home[0, :2] = [2, 1]
        original_high = np.array([[True, False, False, False, False, False, False, False, False, True]])
        high = original_high.copy(); high[0, :2] = [False, True]
        metrics = v4.trace_metrics(home, high, np.zeros_like(high), original, original_high, np.array([2.]))
        self.assertEqual(metrics["swaps_per_100"][0], 100)
        self.assertEqual(metrics["replacement_films_per_100"][0], 0)
        self.assertEqual(metrics["first9_changed_per_100"][0], 100)
        self.assertEqual(metrics["changed_positions_per_100"][0], 200)

    def test_full_home_added_removed_high_balance_is_exact(self):
        original = np.arange(1, 11)[None, :]; home = np.arange(2, 12)[None, :]
        before = np.isin(original, [1, 10]); after = np.isin(home, [10, 11])
        metrics = v4.trace_metrics(home, after, home == 11, original, before, np.array([2.]))
        self.assertEqual(metrics["replacement_films_per_100"][0], 100)
        self.assertEqual(metrics["added_high_films_per_100"][0], 100)
        self.assertEqual(metrics["removed_high_films_per_100"][0], 100)
        self.assertEqual(metrics["restored_per_100"][0], 100)


class HybridInputTests(TestCase):
    def fixture(self, root):
        data = root / "data"; (data / "embeddings").mkdir(parents=True)
        for folder, value in (("evidence", {"split":"calibration", "protocol":"revised", "confirmation_evaluated":False}),
                              ("seat-history-v3", {"confirmation_evaluated":False})):
            p = result_path(root / "results", folder); p.mkdir(parents=True)
            (p / "results.json").write_text(json.dumps(value))
        (root / "source.py").write_text("frozen source")
        (data / "ratings.zip").write_bytes(b"frozen ratings")
        vector = data / "embeddings/frozen.npy"; array=np.array([[1., 0.], [0., 1.]])
        np.save(vector, array)
        protocol = {"specification":deepcopy(v4.SPECIFICATION), "scope":v4.SCOPE,"confirmation_evaluated":False,
            "source_sha256":{"source.py":v4.digest(root / "source.py")},"read_only_sha256":{},"evidence_sha256":{},
            "input_sha256":{"ratings.zip":v4.digest(data / "ratings.zip")},"vector_file":"frozen.npy",
            "vector_file_sha256":v4.digest(vector),"semantic_vectors_sha256":sha256(array.tobytes()).hexdigest()}
        return data, protocol

    def test_preflight_rejects_source_archive_and_vector_tampering(self):
        with TemporaryDirectory() as directory:
            root=Path(directory); data, protocol=self.fixture(root)
            v4.preflight(root, data, protocol)
            for path in (root / "source.py", data / "ratings.zip", data / "embeddings/frozen.npy"):
                original=path.read_bytes(); path.write_bytes(original+b"!")
                with self.assertRaises(ValueError):
                    v4.preflight(root, data, protocol)
                path.write_bytes(original)

    def test_confirmation_metadata_is_rejected_before_data_loading(self):
        with TemporaryDirectory() as directory:
            root=Path(directory); data, protocol=self.fixture(root)
            bad=deepcopy(protocol); bad["confirmation_evaluated"]=True
            with self.assertRaises(ValueError):
                v4.preflight(root,data,bad)
            for folder in ("evidence", "seat-history-v3"):
                path=result_path(root / "results", folder) / "results.json"; original=path.read_text()
                path.write_text(json.dumps({"confirmation_evaluated":True,"split":"confirmation"}))
                with self.assertRaises(ValueError):
                    v4.preflight(root,data,protocol)
                path.write_text(original)

    def test_run_directory_cannot_be_overwritten(self):
        with TemporaryDirectory() as directory:
            root=Path(directory); output=root / "already-run"; output.mkdir()
            with self.assertRaises(FileExistsError):
                v4.run(root,root / "data",output)

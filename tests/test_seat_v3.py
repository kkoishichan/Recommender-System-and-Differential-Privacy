from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lost_movies.data import Profile, Rating
from lost_movies.evidence import collect_samples
from lost_movies.experiment import Study
from lost_movies.embeddings import genre_vectors
from lost_movies import seat_history_v3 as v3
from test_seat_v2 import synthetic_study


class SeatHistoryTests(TestCase):
    def test_top_two_matches_analytic_cosines(self):
        vectors = np.array([[1., 0], [0, 1], [-1, 0], [0, -1], [3, 4], [2, 0]])
        profile = Profile(10, 99, tuple(Rating(i, 5, i) for i in range(5)), frozenset(range(5)), {})
        expected = np.array([.8, .9, .5, .5, .9, .8])
        np.testing.assert_allclose(v3.top2_affinity([profile], vectors)[0], expected, rtol=0, atol=1e-15)

    def test_invalid_or_short_history_rejected(self):
        study, vectors, _ = synthetic_study()
        with self.assertRaises(ValueError):
            v3.top2_affinity([replace(study.dataset.profiles[0], history=())], vectors)
        vectors[0] = 0
        with self.assertRaises(ValueError):
            v3.top2_affinity(study.dataset.profiles, vectors)

    def test_future_rating_changes_do_not_change_scores_or_decisions(self):
        study, vectors, _ = synthetic_study()
        # Rebuild the actual profile objects, not just an evaluation-side label mask.
        profiles = tuple(replace(p, future={i: Rating(i, 4, 1_000_000) for i in range(10, 25)})
                         for p in study.dataset.profiles)
        original = v3.make_rankers(study, vectors)[v3.POLICY]
        modified = replace(study.dataset, profiles=profiles)
        other = Study(modified, {"genre": genre_vectors(modified.films), "tfidf": vectors, "qwen": vectors}, ["qwen"])
        # Preserve the same pre-anchor TF-IDF representation used by the original study.
        other.affinity["tfidf"] = study.affinity["tfidf"].copy()
        changed = v3.make_rankers(other, vectors)[v3.POLICY]
        np.testing.assert_array_equal(original.score, changed.score)
        before, after = study.rank(study.dataset.heat), other.rank(other.dataset.heat)
        np.testing.assert_array_equal(before.ranked["qwen"], after.ranked["qwen"])
        np.testing.assert_array_equal(original.homepage(before.ranked["qwen"]),
                                      changed.homepage(after.ranked["qwen"]))

    def test_saved_baseline_replay_and_first_nine_invariant(self):
        study, vectors, _ = synthetic_study()
        saved = collect_samples(study, .5, 3, 1627)
        saved.update(user_ids=np.array([p.user_id for p in study.dataset.profiles]), noise_seeds=np.arange(1627, 1630))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples-epsilon-0.5.npz"
            np.savez_compressed(path, **saved)
            with np.load(path, allow_pickle=False) as file:
                saved = dict(file)
        affinity = study.affinity["qwen"].copy()
        arrays, error = v3.collect(study, vectors, .5, saved["noise_seeds"], saved)
        self.assertLess(error, 1e-12)
        for policy in ("qwen_original", "qwen_joint20"):
            for metric in v3.METRICS:
                np.testing.assert_allclose(arrays[f"{policy}__{metric}"], saved[f"{policy}__{metric}"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(study.affinity["qwen"], affinity)
        broken = dict(saved)
        broken["qwen_joint20__ndcg10"] = saved["qwen_joint20__ndcg10"] + 1e-8
        with self.assertRaises(ValueError):
            v3.collect(study, vectors, .5, saved["noise_seeds"], broken)

    def test_rejects_confirmation_users_and_wrong_seed_metadata(self):
        evidence = {"confirmation_evaluated": False, "split": "calibration", "protocol": "revised"}
        users = np.arange(10, 1180, 10)
        seeds = np.arange(1627, 1727)
        v3.validate_calibration(evidence, users, seeds)
        for e, u, s in (({**evidence, "split": "confirmation"}, users, seeds),
                        ({**evidence, "confirmation_evaluated": True}, users, seeds),
                        (evidence, users + 1, seeds), (evidence, users, seeds + 1)):
            with self.assertRaises(ValueError):
                v3.validate_calibration(e, u, s)

    def test_rejects_tampered_archives_vectors_and_source(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("ml-1m.zip", "MovieSummaries.tar.gz", "frozen.npy", "seat_history_v3.py"):
                path = directory / name
                path.write_bytes(b"frozen input")
                expected = {name: sha256(path.read_bytes()).hexdigest()}
                v3.verify_hashes(directory, expected)
                path.write_bytes(b"changed input")
                with self.assertRaises(ValueError):
                    v3.verify_hashes(directory, expected)

    def test_new_recovery_identity_includes_the_movie(self):
        saved = {f"{p}__{m}": np.zeros((1, 3)) for p in (*v3.POLICIES, "hot_original") for m in v3.METRICS}
        saved["qwen_joint20__restored_per_100"] = np.array([[100, 100, 0]])
        saved[f"{v3.POLICY}__restored_per_100"] = np.array([[100, 100, 100]])
        saved["qwen_joint20__seat10_movie_id"] = np.array([[1, 2, 3]])
        saved[f"{v3.POLICY}__seat10_movie_id"] = np.array([[1, 4, 5]])
        values = v3.metric_arrays(saved)
        self.assertEqual(values["events__shared_recovery_per_100"].sum(), 100)
        self.assertEqual(values["events__new_recovery_per_100"].sum(), 200)
        self.assertEqual(values["events__lost_recovery_per_100"].sum(), 100)

    def test_misaligned_sample_keys_are_rejected_before_replay(self):
        study, vectors, _ = synthetic_study()
        saved = {"user_ids": np.array([p.user_id + 1 for p in study.dataset.profiles]), "noise_seeds": np.arange(1627, 1630)}
        with self.assertRaises(ValueError):
            v3.collect(study, vectors, .5, saved["noise_seeds"], saved)

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

spec = importlib.util.spec_from_file_location("verify_results", Path(__file__).resolve().parents[1] / "scripts/verify_results.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


class EvidenceVerificationTests(TestCase):
    def test_point_recomputation_uses_saved_samples(self):
        statistics = {"policy": {"metric": {"mean": 2., "ci_95": [1., 3.]}}}
        count, error = verify.compare_points(statistics, {"policy__metric": np.array([[1., 3.]])}, "synthetic")
        self.assertEqual((count, error), (1, 0.))

    def test_changed_point_estimate_is_rejected(self):
        stats = {"policy": {"metric": {"mean": 2. + 1e-8, "ci_95": [1., 3.]}}}
        with self.assertRaises(ValueError):
            verify.compare_points(stats, {"policy__metric": np.array([[1., 3.]])}, "tampered")

    def test_nan_and_missing_samples_are_rejected(self):
        stats = {"policy": {"metric": {"mean": 2., "ci_95": [1., 3.]}}}
        for values in ({}, {"policy__metric": np.array([[np.nan]])}):
            with self.assertRaises(ValueError):
                verify.compare_points(stats, values, "missing or nonfinite")

    def test_hash_detects_one_byte_change(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            path.write_bytes(b"1")
            expected = {path.name: verify.file_hash(path)}
            verify.hashes(path.parent, expected)
            path.write_bytes(b"2")
            with self.assertRaises(ValueError):
                verify.hashes(path.parent, expected)

    def test_lfs_pointer_detection_does_not_assume_131_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "results/showcase"
            folder.mkdir(parents=True)
            (folder / "video.mp4").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
            with self.assertRaises(ValueError):
                verify.check_binary_files(root)

    def test_paired_differences_are_taken_before_averaging(self):
        values = {"qwen_joint20__ndcg10": np.array([[.1, .5]]),
                  "hot_original__ndcg10": np.array([[.2, .3]]),
                  "tfidf_joint20__ndcg10": np.array([[.3, .4]])}
        statistics = {"qwen_joint20": {"delta_ndcg10": {}}, "primary_vs_tfidf_joint20": {"ndcg10": {}}}
        derived = verify.extend_differences(values, statistics)
        np.testing.assert_allclose(derived["qwen_joint20__delta_ndcg10"], [[-.1, .2]], rtol=0, atol=1e-15)
        np.testing.assert_allclose(derived["primary_vs_tfidf_joint20__ndcg10"], [[-.2, .1]], rtol=0, atol=1e-15)

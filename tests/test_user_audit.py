from copy import deepcopy
from unittest import TestCase

import numpy as np

from lost_movies.rendering import validate_render_inputs
from lost_movies.user_audit import analyze_users


class UserAuditTests(TestCase):
    def samples(self):
        baseline = np.full((2, 3), .5)
        data = {"user_ids": np.array([10, 20, 30]), "noise_seeds": np.array([1, 2])}
        for arm in ("hot_original", "qwen_original"):
            data[f"{arm}__ndcg10"] = baseline
            data[f"{arm}__hits_per_100"] = np.full((2, 3), 500)
        data["qwen_joint20__ndcg10"] = np.array([[.7, .3, .5], [.5, .4, .5]])
        data["qwen_joint20__hits_per_100"] = np.array([[600, 400, 500], [500, 500, 500]])
        data["qwen_joint20__restored_per_100"] = np.array([[100, 100, 0], [0, 0, 0]])
        data["qwen_joint20__swaps_per_100"] = np.array([[100, 100, 0], [0, 100, 0]])
        data["qwen_joint20__gained_hit_per_100"] = np.array([[100, 0, 0], [0, 0, 0]])
        data["qwen_joint20__lost_hit_per_100"] = np.array([[0, 100, 0], [0, 0, 0]])
        return data

    def test_recovery_does_not_imply_positive_user_quality_and_draws_are_not_users(self):
        result = analyze_users(self.samples(), .5)
        self.assertEqual((result["users"], result["draws"]), (3, 2))
        self.assertEqual(result["quality_counts"], {"higher": 1, "lower": 1, "unchanged": 1})
        self.assertEqual(result["recovery_users"], 2)
        self.assertEqual(result["recovery_events"], 2)
        self.assertEqual(result["quality_with_recovery"]["lower"], 1)
        self.assertAlmostEqual(result["pooled_means"]["restored_per_100"], 100 / 3)

    def test_rejects_misaligned_arrays(self):
        data = self.samples()
        data["qwen_joint20__ndcg10"] = np.zeros((3, 2))
        with self.assertRaisesRegex(ValueError, "Invalid shape"):
            analyze_users(data, .5)

    def test_render_rejects_mixed_inputs_but_allows_different_noise_draw_counts(self):
        first = dict.fromkeys(("cutoff", "split", "protocol", "training_users", "evaluation_users", "catalog_size",
                               "evaluation_user_tail", "reserved_user_tails", "semantic_model"), "same")
        first["provenance"] = {"input_sha256": {"archive": "abc"}, "semantic_vectors_sha256": "def"}
        second = deepcopy(first)
        first["draws"], second["draws"] = 20, 100
        validate_render_inputs(first, second)
        second["provenance"]["semantic_vectors_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different inputs"):
            validate_render_inputs(first, second)

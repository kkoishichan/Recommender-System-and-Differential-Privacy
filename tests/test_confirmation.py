from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile
import json

import numpy as np

from lost_movies.confirmation import assess_primary, run_confirmation, validate_protocol
from lost_movies.confirmation_figures import validate_confirmation_link
from lost_movies.data import load_dataset


class ConfirmationTests(TestCase):
    def test_confirmation_cannot_be_combined_with_a_different_calibration_snapshot(self):
        from hashlib import sha256
        with TemporaryDirectory() as folder:
            evidence = Path(folder) / "results.json"
            evidence.write_text("original snapshot")
            bundle = {"confirmation_evaluated": True, "split": "confirmation", "frozen_protocol": {
                "calibration_evidence_sha256": sha256(evidence.read_bytes()).hexdigest()}}
            validate_confirmation_link(bundle, evidence)
            evidence.write_text("different snapshot")
            with self.assertRaises(ValueError):
                validate_confirmation_link(bundle, evidence)

    def test_confirmation_split_shares_training_heat_but_not_calibration_users(self):
        movies = [f"{item}::Film {item} (1999)::Drama" for item in range(1, 15)]
        rows = [f"{user}::{item}::5::{item}" for user in (10, 11) for item in range(1, 11)]
        rows += ["10::11::5::978307200", "11::12::5::978307200", "12::14::5::1"]
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "movies.zip"
            with ZipFile(archive, "w") as data:
                data.writestr("ml-1m/movies.dat", "\n".join(movies))
                data.writestr("ml-1m/ratings.dat", "\n".join(rows))
            calibration = load_dataset(archive, date(2001, 1, 1), "calibration", protocol="revised")
            confirmation = load_dataset(archive, date(2001, 1, 1), "confirmation", protocol="revised")
        self.assertEqual([p.user_id for p in calibration.profiles], [10])
        self.assertEqual([p.user_id for p in confirmation.profiles], [11])
        np.testing.assert_array_equal(calibration.heat, confirmation.heat)
        np.testing.assert_array_equal(confirmation.heat, [0] * 13 + [1])
        self.assertTrue(all(r.timestamp > p.anchor for p in confirmation.profiles for r in p.future.values()))

    def test_success_requires_both_targets_and_qwen_difference_must_exclude_zero(self):
        targets = {"recovery_per_100_minimum": 1., "ndcg_difference_ci_lower_minimum": -.003}
        stats = {"qwen_joint20": {"restored_per_100": {"mean": 1.1},
                                  "delta_ndcg10": {"mean": 0., "ci_95": [-.004, .002]}},
                 "primary_vs_tfidf_joint20": {"restored_per_100": {"ci_95": [0., 1.]}}}
        stability = [{"delta_ndcg10": {"ci_95": [-.004, .002]}}]
        result = assess_primary(stats, targets, stability)
        self.assertTrue(result["recovery_target_met"])
        self.assertFalse(result["joint_engineering_target_met"])
        self.assertFalse(result["qwen_retrieval_extra_recovery_supported"])
        stats["qwen_joint20"]["delta_ndcg10"]["ci_95"][0] = -.003
        result = assess_primary(stats, targets, stability)
        self.assertTrue(result["joint_engineering_target_met"])
        self.assertFalse(result["quality_passes_all_predeclared_numerical_checks"])
        stats["qwen_joint20"]["restored_per_100"]["mean"] = .99
        self.assertFalse(assess_primary(stats, targets, stability)["joint_engineering_target_met"])

    def test_refuses_parameter_changes_to_the_frozen_protocol(self):
        protocol = json.loads((Path(__file__).resolve().parents[1] / "protocols/confirmation-v1.json").read_text())
        validate_protocol(protocol)
        for key, value in (("seat_margin", .35), ("noise_seeds", [1627]), ("split", "calibration"),
                           ("evaluation_user_tail", 0), ("require_agreement", True)):
            with self.subTest(key=key):
                changed = deepcopy(protocol)
                changed[key] = value
                with self.assertRaises(ValueError):
                    validate_protocol(changed)

    def test_existing_output_is_not_overwritten_or_re_evaluated(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = root / "protocol.json"
            protocol.write_text("{}")
            output = root / "existing"
            output.mkdir()
            marker = output / "results.json"
            marker.write_text("preserve this result")
            with patch("lost_movies.confirmation.verify_frozen_inputs", return_value={}), \
                 patch("lost_movies.confirmation.load_dataset", side_effect=AssertionError("labels accessed")):
                with self.assertRaises(FileExistsError):
                    run_confirmation(protocol, root, output)
            self.assertEqual(marker.read_text(), "preserve this result")

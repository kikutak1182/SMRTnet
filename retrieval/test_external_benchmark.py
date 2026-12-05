"""Guard against train/test leakage and arbitrary conflict resolution."""
import unittest

from retrieval.external_benchmark import clean_test, task_id


class ExternalCleanupTests(unittest.TestCase):
    def test_scheduler_scalar_undefined_and_array_ids(self):
        self.assertEqual(task_id("pilot", environment={"SGE_TASK_ID":"undefined"}), 1)
        self.assertEqual(task_id("reference", environment={}), 1)
        self.assertEqual(task_id("worker", environment={"SGE_TASK_ID":"3"}), 3)
        with self.assertRaises(ValueError):
            task_id("worker", environment={"SGE_TASK_ID":"undefined"})

    def test_alias_molecule_and_embedded_training_window_are_excluded(self):
        training = [["CCO", "A" * 31, "." * 31, "1"]]
        external = [
            ["1", "OCC", "C" + "A" * 31, "." * 32, "1"],
            ["2", "CCN", "A" * 31, "." * 31, "1"],
            ["3", "CCC", "C" * 31, "." * 31, "0"],
        ]
        kept, audit, _ = clean_test(training, external)
        self.assertEqual([r["source_index"] for r in kept], [2,3])
        self.assertIn("same_molecule_training_31nt_window", audit[0]["reasons"])

    def test_conflicts_removed_before_dedup_and_structure_cannot_hide_them(self):
        training = [["CCO", "A" * 31, "." * 31, "1"]]
        external = [
            ["1", "CCN", "C" * 31, "." * 31, "1"],
            ["2", "NCC", "C" * 31, "(" + "." * 30, "0"],
            ["3", "CCC", "G" * 31, "." * 31, "1"],
            ["4", "CCCl", "U" * 31, "." * 31, "0"],
            ["5", "ClCC", "T" * 31, "." * 31, "0"],
        ]
        kept, audit, summary = clean_test(training, external)
        self.assertEqual([r["source_index"] for r in kept], [3,4])
        self.assertEqual(kept[1]["source_indices"], [4,5])
        self.assertEqual(summary["excluded_rows"], 3)
        self.assertTrue(all("conflicting_pair_labels" in r["reasons"] for r in audit[:2]))


if __name__ == "__main__":
    unittest.main()

"""Check scientific denominators, query weighting, and stopping chronology."""
import unittest

import numpy as np

from retrieval.retrieval_validation_audit import early_selection, score_rows, aggregate


class RetrievalAuditTest(unittest.TestCase):
    def test_recall_and_precision_have_different_denominators(self):
        data = dict(rnas=list(range(120)), positive={1: {0, 119}}, label0={1: {1}})
        scores = np.arange(120, 0, -1)[None]
        row = score_rows(scores, [1], data, "toy", 1, 42, "toy")[0]
        self.assertEqual(row["recall100"], .5)
        self.assertEqual(row["precision100"], .01)
        self.assertEqual(row["positives_in_top100"], 1)
        self.assertEqual(row["unlabelled_in_top100"], 98)
        self.assertEqual(row["recall500"], 1.)

    def test_stopping_ignores_epoch0_ties_and_later_recovery(self):
        rows = [dict(epoch=i, val=v) for i, v in enumerate([1., .1, .2, .2, .19, .9])]
        actual = early_selection(rows, "val", patience=2)
        self.assertEqual(actual["selected_epoch"], 2)
        self.assertEqual(actual["stop_epoch"], 4)
        self.assertEqual(actual["validation_recall100"], .2)

    def test_validation_improvement_resets_patience(self):
        rows = [dict(epoch=i + 1, val=v) for i, v in enumerate([.1, .1, .2, .2, .2])]
        selected = early_selection(rows, "val", patience=2)
        self.assertEqual(selected["selected_epoch"], 3)
        self.assertEqual(selected["stop_epoch"], 5)

    def test_never_stopping_restores_best_earliest_tie(self):
        rows = [dict(epoch=i + 1, val=v) for i, v in enumerate([.1, .2, .2])]
        selected = early_selection(rows, "val")
        self.assertEqual(selected["selected_epoch"], 2)
        self.assertEqual(selected["stop_epoch"], 3)

    def test_bad_history_is_rejected(self):
        with self.assertRaises(ValueError):
            early_selection([dict(epoch=2, val=.1)], "val")
        with self.assertRaises(ValueError):
            early_selection([dict(epoch=1, val=np.nan)], "val")

    def test_seed_repetitions_do_not_inflate_independent_queries(self):
        rows = []
        for fold in range(1, 6):
            for seed in (42, 43, 44):
                rows.extend(score_rows(np.arange(120, 0, -1)[None], [fold],
                    dict(rnas=list(range(120)), positive={fold: {0, 119}}, label0={}),
                    "toy", fold, seed, "toy"))
        summary, per_run = aggregate(rows)
        self.assertEqual(summary[0]["num_queries"], 5)
        self.assertEqual(summary[0]["pooled_positive_count100"], 5)
        self.assertEqual(summary[0]["pooled_precision100"], .01)
        self.assertEqual(summary[0]["micro_recall100"], .5)
        self.assertEqual(len(per_run), 15)


if __name__ == "__main__":
    unittest.main()

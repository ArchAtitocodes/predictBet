"""Unit tests for backend.clv_tracker."""
import os
import tempfile
import unittest

from backend.clv_tracker import CLVTracker


class TestCLVTracker(unittest.TestCase):
    def test_record_settle_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "clv.sqlite3")
            tracker = CLVTracker(db_path=db)

            b1 = tracker.record_bet(
                match_label="Arsenal vs Chelsea",
                outcome="home",
                model_prob=0.55,
                taken_odds=2.20,
                stake=100.0,
                tier="STRONG",
                league="eng.1",
            )
            b2 = tracker.record_bet(
                match_label="Liverpool vs City",
                outcome="away",
                model_prob=0.40,
                taken_odds=2.80,
                stake=50.0,
                closing_odds=2.90,
                tier="VALUE",
                league="eng.1",
            )

            self.assertTrue(tracker.settle_bet(b1, "WIN", closing_odds=2.00))
            self.assertTrue(tracker.settle_bet(b2, "LOSS"))

            rep = tracker.report()
            self.assertEqual(rep["total_bets"], 2)
            self.assertEqual(rep["settled_bets"], 2)
            self.assertEqual(rep["pending_bets"], 0)
            self.assertEqual(rep["wins"], 1)
            self.assertEqual(rep["losses"], 1)
            self.assertAlmostEqual(rep["total_pnl"], 70.0, places=2)  # +120 - 50
            self.assertGreater(rep["roi_pct"], 0.0)
            self.assertGreater(rep["avg_clv_pct"], 0.0)
            self.assertEqual(rep["beat_closing_line_pct"], 50.0)
            self.assertIsNotNone(rep["brier_score"])
            self.assertIn("STRONG", rep["by_tier"])
            self.assertIn("VALUE", rep["by_tier"])

    def test_settle_invalid_result_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracker = CLVTracker(db_path=os.path.join(tmp, "clv.sqlite3"))
            b1 = tracker.record_bet("A vs B", "home", 0.5, 2.0, 10.0)
            with self.assertRaises(ValueError):
                tracker.settle_bet(b1, "INVALID")


if __name__ == "__main__":
    unittest.main()

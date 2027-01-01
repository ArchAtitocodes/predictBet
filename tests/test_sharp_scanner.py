"""Unit tests for backend.sharp_scanner and safe JSON CalibrationStore."""
import os
import tempfile
import unittest

from backend.calibration import CalibrationStore
from backend.sharp_scanner import (
    compute_kelly_fraction,
    detect_multi_book_arbitrage_1x2,
    detect_multi_book_arbitrage_2way,
    detect_steam_move,
    run_sharp_scan,
    scale_portfolio_kelly,
)


class TestSharpScanner(unittest.TestCase):
    def test_detect_arbitrage_1x2_surebet(self):
        books = {
            "BookA": {"home": 2.30, "draw": 3.40, "away": 3.10},
            "BookB": {"home": 2.10, "draw": 3.80, "away": 3.30},
            "BookC": {"home": 2.05, "draw": 3.30, "away": 3.90},
        }
        arb = detect_multi_book_arbitrage_1x2("Arsenal vs Chelsea", books)
        self.assertIsNotNone(arb)
        self.assertTrue(arb.is_surebet)
        self.assertGreater(arb.arb_margin_pct, 0.0)
        self.assertAlmostEqual(sum(arb.stake_splits_pct.values()), 100.0, delta=0.1)
        self.assertEqual(arb.bookmakers["home"], "BookA")
        self.assertEqual(arb.bookmakers["draw"], "BookB")
        self.assertEqual(arb.bookmakers["away"], "BookC")

    def test_detect_arbitrage_1x2_no_surebet(self):
        books = {
            "BookA": {"home": 1.90, "draw": 3.30, "away": 3.60},
            "BookB": {"home": 1.85, "draw": 3.20, "away": 3.50},
        }
        arb = detect_multi_book_arbitrage_1x2("Team A vs Team B", books)
        self.assertIsNotNone(arb)
        self.assertFalse(arb.is_surebet)
        self.assertLess(arb.arb_margin_pct, 0.0)

    def test_detect_arbitrage_2way(self):
        books = {
            "BookA": {"over": 2.10, "under": 1.80},
            "BookB": {"over": 1.85, "under": 2.15},
        }
        arb = detect_multi_book_arbitrage_2way("Match X", "O/U 2.5", books)
        self.assertIsNotNone(arb)
        self.assertTrue(arb.is_surebet)
        self.assertEqual(arb.best_odds["over"], 2.10)
        self.assertEqual(arb.best_odds["under"], 2.15)

    def test_detect_steam_move(self):
        sig = detect_steam_move("Match Y", "home", opening_odds=2.50, current_odds=2.00)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.direction, "STEAM")
        self.assertEqual(sig.severity, "EXTREME")
        self.assertGreater(sig.clv_pct, 0.0)

    def test_compute_kelly_fraction(self):
        # Negative EV should floor at 0
        self.assertEqual(compute_kelly_fraction(0.30, 2.00), 0.0)
        # Positive EV
        k = compute_kelly_fraction(0.60, 2.00, multiplier=0.25)
        self.assertAlmostEqual(k, 0.05, places=4)

    def test_scale_portfolio_kelly_caps_total_exposure(self):
        picks = [
            {"match_label": f"M{i}", "model_prob": 0.65, "market_odds": 2.10, "ev_pct": 36.5}
            for i in range(10)
        ]
        scaled = scale_portfolio_kelly(picks, max_total_exposure=0.20, max_single_stake=0.05, kelly_multiplier=0.25)
        total = sum(p["scaled_kelly_fraction"] for p in scaled)
        self.assertLessEqual(total, 0.2001)

    def test_run_sharp_scan_end_to_end(self):
        fixtures = [
            {
                "match_label": "Arsenal vs Chelsea",
                "odds": {"home": 2.20, "draw": 3.40, "away": 3.50},
                "opening_odds": {"home": 2.60, "draw": 3.30, "away": 3.20},
                "bookmaker_odds": {
                    "Betika": {"home": 2.30, "draw": 3.40, "away": 3.50},
                    "Pinnacle": {"home": 2.15, "draw": 3.80, "away": 3.90},
                },
                "model_probs": {"home": 0.56, "draw": 0.24, "away": 0.20},
            },
            {
                "match_label": "City vs Liverpool",
                "odds": {"home": 2.10, "draw": 3.50, "away": 3.40},
                "model_probs": {"home": 0.58, "draw": 0.22, "away": 0.20},
            },
        ]
        report = run_sharp_scan(fixtures, min_edge_pct=1.0)
        self.assertEqual(report["fixtures_scanned"], 2)
        self.assertGreaterEqual(report["value_picks_count"], 1)
        self.assertEqual(report["arbitrage_count"], 1)
        self.assertGreaterEqual(report["steam_signals_count"], 1)
        self.assertEqual(report["warnings"], [])


class TestCalibrationStoreJSON(unittest.TestCase):
    def test_save_and_load_model_without_pickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "cal.sqlite3")
            store = CalibrationStore(db_path=db)
            params = {"A": 1.25, "B": -0.15, "thresholds": [0.1, 0.5, 0.9]}
            store.save_model("ensemble", "H", "platt", params, 0.22, 0.19, 100)
            loaded = store.load_model("ensemble", "H", "platt")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["params"], params)
            self.assertEqual(loaded["n_samples"], 100)


if __name__ == "__main__":
    unittest.main()

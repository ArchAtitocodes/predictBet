from __future__ import annotations

from pdf_report import build_dashboard_pdf, build_pdf


def test_build_match_pdf():
    data = build_pdf({
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "home_win_prob": 55,
        "draw_prob": 25,
        "away_win_prob": 20,
    })
    assert data.startswith(b"%PDF")


def test_build_dashboard_pdf():
    data = build_dashboard_pdf([{
        "match_label": "Arsenal vs Chelsea",
        "confidence_tier": "VALUE",
        "data_grade": "B",
        "home_win_prob": 55,
        "draw_prob": 25,
        "away_win_prob": 20,
        "ev_pct": 3,
        "stake_suggestion_pct": 1,
        "recommended_bet": "Home",
        "best_market": "1X2",
        "best_odds": 2.1,
    }])
    assert data.startswith(b"%PDF")


def test_placement_instruction_for_actionable_bet():
    from pdf_report import _placement_instruction
    instruction = _placement_instruction({
        "confidence_tier": "VALUE",
        "recommended_bet": "Home",
        "best_market": "1X2",
        "stake_suggestion_pct": 1.25,
        "best_odds": 2.1,
    })
    assert "Bookmaker" in instruction
    assert "1X2 / Home" in instruction
    assert "1.25% stake" in instruction


def test_placement_instruction_for_no_bet():
    from pdf_report import _placement_instruction
    instruction = _placement_instruction({
        "confidence_tier": "NO_BET",
        "recommended_bet": "Home",
    })
    assert "Bookmaker" in instruction
    assert "1X2 / Home" in instruction
    assert "0.00% stake" in instruction
    assert "Manual review" in instruction
    assert "No bet" not in instruction


def test_placement_instruction_for_no_bet_derives_best_outcome():
    from pdf_report import _placement_instruction
    instruction = _placement_instruction({
        "confidence_tier": "NO_BET",
        "home_win_prob": 30,
        "draw_prob": 25,
        "away_win_prob": 45,
        "best_market": "1X2",
        "away_odd": 2.5,
    })
    assert "1X2 / Away" in instruction
    assert "0.00% stake" in instruction
    assert "No bet" not in instruction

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
    }])
    assert data.startswith(b"%PDF")

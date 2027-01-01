"""
PDF prediction report generator for PredictBet.

Builds a single-match PDF report from a prediction result dict (as produced by
_build_match_model / _scan_fixture_worker) using reportlab (pure Python, no
system dependencies).
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
)

MARGIN = 18 * mm


def _fmt_pct(v: Any, default: str = "N/A") -> str:
    try:
        return f"{float(v):.1f}%"
    except (TypeError, ValueError):
        return default


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if f == f and abs(f) != float("inf") else default  # NaN/inf guard
    except (TypeError, ValueError):
        return default


def _fmt_odds(v: Any) -> str:
    try:
        return f"{float(v):.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_pts(v: Any) -> str:
    try:
        return f"{float(v):+.1f}"
    except (TypeError, ValueError):
        return "N/A"


def _market_candidates(row: dict) -> list[dict[str, Any]]:
    """Build Betika-style market candidates from verified model fields."""
    candidates = []

    def add(market: str, selection: str, prob: Any, odds: Any = None, ev: Any = None):
        probability = _to_float(prob)
        if probability <= 0 or probability >= 100:
            return
        candidates.append({
            "market": market,
            "selection": selection,
            "prob": probability / 100.0 if probability > 1 else probability,
            "odds": _to_float(odds) if odds not in (None, "", 0) else None,
            "ev": _to_float(ev),
        })

    add("1X2", "Home", row.get("home_win_prob"), row.get("home_odd"))
    add("1X2", "Draw", row.get("draw_prob"), row.get("draw_odd"))
    add("1X2", "Away", row.get("away_win_prob"), row.get("away_odd"))
    add("Both Teams to Score", "Yes", row.get("btts_yes_prob"))
    add("Both Teams to Score", "No", row.get("btts_no_prob"))
    add("Double Chance", "1X", row.get("double_chance_1x"))
    add("Double Chance", "12", row.get("double_chance_12"))
    add("Double Chance", "X2", row.get("double_chance_x2"))
    add("Over/Under 1.5 Goals", "Over", row.get("over_1_5_prob"))
    add("Over/Under 2.5 Goals", "Over", row.get("over_2_5_prob"))
    add("Over/Under 2.5 Goals", "Under", row.get("under_2_5_prob"))
    add("Over/Under 3.5 Goals", "Over", row.get("over_3_5_prob"))
    add("Team Total", "Home Over 0.5 Goals", row.get("home_over_0_5"))
    add("Team Total", "Home Over 1.5 Goals", row.get("home_over_1_5"))
    add("Team Total", "Away Over 0.5 Goals", row.get("away_over_0_5"))
    add("Team Total", "Away Over 1.5 Goals", row.get("away_over_1_5"))

    exp_h = _to_float(row.get("expected_home_goals"))
    exp_a = _to_float(row.get("expected_away_goals"))
    if exp_h > 0 and exp_a > 0:
        import math
        over_05 = 1.0 - math.exp(-exp_h) * math.exp(-exp_a)
        add("Over/Under 0.5 Goals", "Over", over_05 * 100)
        add("Over/Under 0.5 Goals", "Under", (1.0 - over_05) * 100)

    for pick in row.get("multi_market_ev") or []:
        if not isinstance(pick, dict):
            continue
        market = str(pick.get("market") or pick.get("market_name") or "")
        selection = str(pick.get("selection") or pick.get("outcome") or "")
        if market and selection:
            add(market, selection, pick.get("model_prob_pct"), pick.get("odds"), pick.get("ev_pct"))

    return candidates


def _best_market_candidate(row: dict) -> dict[str, Any]:
    candidates = _market_candidates(row)
    if not candidates:
        return {"market": "1X2", "selection": "Home", "prob": 0.0, "odds": None, "ev": 0.0}
    actionable = [c for c in candidates if c["ev"] > 0 and c["odds"]]
    if actionable:
        return max(actionable, key=lambda c: c["ev"])
    return max(candidates, key=lambda c: c["prob"])


def _source_context(row: dict) -> str:
    parts = []
    google = row.get("google_context") or row.get("google_search_context")
    web = row.get("web_context") or row.get("web_scrape_context")
    if isinstance(google, list):
        parts.extend(str(item.get("title") or item.get("url") or "") for item in google if isinstance(item, dict))
    elif google:
        parts.append(str(google))
    if isinstance(web, dict):
        for url, value in web.items():
            if isinstance(value, dict):
                parts.append(str(value.get("title") or value.get("url") or url))
            else:
                parts.append(str(url))
    elif isinstance(web, list):
        parts.extend(str(item.get("title") or item.get("url") or "") for item in web if isinstance(item, dict))
    elif web:
        parts.append(str(web))
    for key in ("news_home", "news_away"):
        news = row.get(key) or {}
        if isinstance(news, dict):
            for alert in news.get("injury_alerts") or []:
                if isinstance(alert, dict):
                    parts.append(str(alert.get("title") or ""))
    unique = [p.strip() for p in parts if p.strip()]
    if not unique:
        return ""
    return " Scraped context for manual review: " + " | ".join(unique[:3]) + "."


def _placement_instruction(row: dict) -> str:
    """Manual placement instruction only; never executes a bet."""
    tier = str(row.get("confidence_tier") or row.get("tier") or "").upper()
    recommended = (
        row.get("recommended_bet")
        or row.get("suggested_bet")
        or row.get("best_outcome")
        or ""
    )
    candidate = _best_market_candidate(row)
    market = str(candidate["market"])
    outcome = str(candidate["selection"])
    if recommended and tier != "NO_BET" and candidate["market"] == "1X2":
        market = str(row.get("best_market") or row.get("market") or candidate["market"])
        outcome = str(recommended)
    stake = 0.0 if tier == "NO_BET" else _to_float(row.get("stake_suggestion_pct"))
    odds = row.get("best_odds") or candidate["odds"]
    if odds in (None, "", 0):
        odds = row.get("home_odd") if outcome.lower().startswith("home") else None
        if odds in (None, "", 0):
            odds = row.get("draw_odd") if outcome.lower().startswith("draw") else None
        if odds in (None, "", 0):
            odds = row.get("away_odd") if outcome.lower().startswith("away") else None
    odds_text = _fmt_odds(odds)
    instruction = (
        f"Betika web → find match → select {market} / {outcome} "
        f"→ enter {stake:.2f}% stake (odds {odds_text})."
    )
    if tier == "NO_BET":
        instruction += " Manual review only — insufficient evidence."
    instruction += _source_context(row)
    return instruction


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontSize=17, leading=21,
                                textColor=colors.HexColor("#0B5CAD"), spaceAfter=2),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=9, leading=12,
                                   textColor=colors.HexColor("#4A5568"), spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=12, leading=15,
                             textColor=colors.HexColor("#0B5CAD"), spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base["Normal"], fontSize=9, leading=12.5,
                               textColor=colors.HexColor("#1A202C"), spaceAfter=3),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontSize=9, leading=12.5,
                                 textColor=colors.HexColor("#1A202C"), leftIndent=10, spaceAfter=1),
        "small": ParagraphStyle("small", parent=base["Normal"], fontSize=7.5, leading=10,
                                textColor=colors.HexColor("#4A5568"), spaceAfter=2),
        "cell": ParagraphStyle("cell", parent=base["Normal"], fontSize=8, leading=10,
                               textColor=colors.HexColor("#1A202C")),
        "cellb": ParagraphStyle("cellb", parent=base["Normal"], fontSize=8, leading=10,
                                textColor=colors.HexColor("#1A202C"), fontName="Helvetica-Bold"),
    }


def _header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.white)
    canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
    canvas.setStrokeColor(colors.HexColor("#CBD5E0"))
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, A4[1] - 14 * mm, A4[0] - MARGIN, A4[1] - 14 * mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#4A5568"))
    canvas.drawString(MARGIN, 8 * mm, "PredictBet AI — Quantitative Football Betting Intelligence")
    canvas.drawRightString(A4[0] - MARGIN, 8 * mm,
                           f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} — Page {doc.page}")
    canvas.restoreState()


def build_pdf(result: dict) -> bytes:
    """Build a PDF report (bytes) from a single-match prediction result dict."""
    styles = _styles()
    home = result.get("home_team", "Home")
    away = result.get("away_team", "Away")
    label = result.get("match_label") or f"{home} vs {away}"
    league = result.get("competition_name", "N/A")

    story: list = []

    # ---------- Title ----------
    story.append(Paragraph("PredictBet AI — Match Prediction Report", styles["title"]))
    story.append(Paragraph(
        f"{home} vs {away} &nbsp;|&nbsp; {league} &nbsp;|&nbsp; "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        styles["subtitle"],
    ))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E0"), spaceAfter=6))

    # ---------- Executive summary ----------
    story.append(Paragraph("Executive Summary", styles["h2"]))
    exp_h = result.get("expected_home_goals", 0)
    exp_a = result.get("expected_away_goals", 0)
    tier = result.get("confidence_tier", "NO_BET")
    grade = result.get("data_grade", "N/A")
    conf = result.get("confidence_score", 0)
    ev = result.get("ev_pct", 0)
    best = result.get("best_outcome", "none")

    summary_rows = [
        ["Expected Goals (Home)", f"{        _to_float(exp_h):.2f}", "Expected Goals (Away)", f"{        _to_float(exp_a):.2f}"],
        ["Home Win Prob", _fmt_pct(result.get("home_win_prob")), "Draw Prob", _fmt_pct(result.get("draw_prob"))],
        ["Away Win Prob", _fmt_pct(result.get("away_win_prob")), "Over 2.5", _fmt_pct(result.get("over_2_5_prob"))],
        ["BTTS Yes", _fmt_pct(result.get("btts_yes_prob")), "Confidence Tier", tier],
        ["Data Grade", grade, "Confidence Score", f"{conf}/100"],
        ["Best Outcome", best, "Expected Value", _fmt_pct(ev) if ev else "0.0%"],
        ["Risk Label", result.get("risk_label", "N/A"), "Suggested Stake", f"{result.get('stake_suggestion_pct', 0):.2f}%"],
    ]
    t = Table(summary_rows, colWidths=[42 * mm, 30 * mm, 42 * mm, 30 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1A202C")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
    ]))
    story.append(t)
    story.append(Spacer(1, 4))

    story.append(Paragraph("How to Place This Bet", styles["h2"]))
    story.append(Paragraph(_placement_instruction(result), styles["body"]))
    story.append(Spacer(1, 4))

    narrative = result.get("scouting_narrative") or result.get("conservative_scouting_narrative", "")
    if narrative:
        story.append(Paragraph("Narrative", styles["h2"]))
        story.append(Paragraph(narrative, styles["body"]))
        story.append(Spacer(1, 4))

    # ---------- 1X2 probabilities ----------
    story.append(Paragraph("1X2 & Goals Markets", styles["h2"]))
    prob_rows = [
        ["Market", "Model Prob %"],
        ["Home Win", _fmt_pct(result.get("home_win_prob"))],
        ["Draw", _fmt_pct(result.get("draw_prob"))],
        ["Away Win", _fmt_pct(result.get("away_win_prob"))],
        ["Over 1.5", _fmt_pct(result.get("over_1_5_prob"))],
        ["Over 2.5", _fmt_pct(result.get("over_2_5_prob"))],
        ["Over 3.5", _fmt_pct(result.get("over_3_5_prob"))],
        ["Under 2.5", _fmt_pct(result.get("under_2_5_prob"))],
        ["BTTS Yes", _fmt_pct(result.get("btts_yes_prob"))],
        ["Double Chance 1X", _fmt_pct(result.get("double_chance_1x"))],
        ["Double Chance 12", _fmt_pct(result.get("double_chance_12"))],
        ["Double Chance X2", _fmt_pct(result.get("double_chance_x2"))],
    ]
    t = Table(prob_rows, colWidths=[70 * mm, 94 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1A202C")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2EC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    story.append(Spacer(1, 4))

    # ---------- Most likely score ----------
    top5 = result.get("correct_score_top5") or []
    if top5:
        story.append(Paragraph("Top Correct Scores", styles["h2"]))
        cs_rows = [["Score", "Prob %"]]
        for s in top5[:5]:
            cs_rows.append([str(s.get("scoreline", s.get("score", "N/A"))),
                            _fmt_pct(s.get("prob_pct", s.get("prob", 0)))])
        t = Table(cs_rows, colWidths=[50 * mm, 114 * mm])
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1A202C")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2EC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F7FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        story.append(t)
        story.append(Spacer(1, 4))

    # ---------- Market comparison ----------
    mc = result.get("market_comparison")
    if mc:
        story.append(Paragraph("Market Comparison (de-vigged)", styles["h2"]))
        mkt_rows = [["Outcome", "Model %", "Market Fair %", "Shin Fair %", "Edge (pts)", "Odds"]]
        odd_map = {"home": result.get("home_odd"), "draw": result.get("draw_odd"), "away": result.get("away_odd")}
        for side in ("home", "draw", "away"):
            m = mc.get(side, {})
            label_map = {"home": "Home Win", "draw": "Draw", "away": "Away Win"}
            mkt_rows.append([
                label_map[side],
                _fmt_pct(m.get("model_prob_pct")),
                _fmt_pct(m.get("market_implied_pct")),
                _fmt_pct(m.get("shin_implied_pct", m.get("market_implied_pct"))),
                _fmt_pts(m.get("shin_edge_pct_points", m.get("edge_pct_points"))),
                _fmt_odds(odd_map.get(side)),
            ])
        over = mc.get("bookmaker_overround_pct")
        mkt_rows.append(["Bookmaker Overround", "", "", "", f"{over}%" if over is not None else "N/A", ""])
        t = Table(mkt_rows, colWidths=[34 * mm, 24 * mm, 32 * mm, 30 * mm, 32 * mm, 22 * mm])
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1A202C")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2EC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -2),
             [colors.white, colors.HexColor("#F7FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
            ("SPAN", (0, -1), (1, -1)),
            ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        story.append(t)
        story.append(Spacer(1, 4))

    # ---------- Stake ----------
    story.append(Paragraph("Stake Recommendation", styles["h2"]))
    stake_rows = [
        ["Tier", tier],
        ["Suggested Stake (% of bankroll)", f"{result.get('stake_suggestion_pct', 0):.2f}%"],
        ["Conservative Stake (%)", f"{result.get('conservative_stake_pct', 0):.2f}%"],
        ["Fair Odds (best)", _fmt_odds(result.get("fair_odds_best"))],
        ["Market Fair Odds", _fmt_odds(result.get("market_fair_odds_best"))],
    ]
    t = Table(stake_rows, colWidths=[70 * mm, 94 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1A202C")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    story.append(Spacer(1, 4))

    # ---------- Reasons For / Against ----------
    reasons_for = result.get("reasons_for") or []
    reasons_against = result.get("reasons_against") or []
    if reasons_for or reasons_against:
        story.append(Paragraph("Reasons", styles["h2"]))
        if reasons_for:
            story.append(Paragraph("For", styles["body"]))
            for r in reasons_for:
                story.append(Paragraph(f"&bull; {r}", styles["bullet"]))
        if reasons_against:
            story.append(Paragraph("Against", styles["body"]))
            for r in reasons_against:
                story.append(Paragraph(f"&bull; {r}", styles["bullet"]))
        story.append(Spacer(1, 4))

    # ---------- Data quality / model agreement ----------
    story.append(Paragraph("Data Quality & Model Agreement", styles["h2"]))
    dq_rows = [
        ["Data Grade", grade],
        ["Sample Size", f"{result.get('sample_size_home', 0)}H / {result.get('sample_size_away', 0)}A"],
        ["Model Agreement Score", f"{result.get('model_agreement_score', 0.5):.2f}"],
        ["ELO Available", "Yes" if result.get("elo_available") else "No"],
        ["xG Available", "Yes" if result.get("xg_available") else "No"],
        ["H2H Available", "Yes" if result.get("h2h_available") else "No"],
        ["Lineups Confirmed", "Yes" if result.get("lineups_confirmed") else "No"],
        ["Injuries Verified", "Yes" if result.get("injuries_verified") else "No"],
    ]
    t = Table(dq_rows, colWidths=[70 * mm, 94 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1A202C")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    story.append(t)
    story.append(Spacer(1, 6))

    # ---------- Disclaimer ----------
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E0"), spaceAfter=4))
    story.append(Paragraph(
        "This is a statistical estimate, not a guarantee. Bookmaker overround is a structural, "
        "permanent edge against the bettor. A sound long-run process can still lose money over "
        "any given stretch of bets. Never stake money you cannot afford to lose.",
        styles["small"],
    ))

    # ---------- Build ----------
    buffer = BytesIO()
    doc = BaseDocTemplate(buffer, pagesize=A4,
                          leftMargin=MARGIN, rightMargin=MARGIN,
                          topMargin=16 * mm, bottomMargin=14 * mm,
                          title=f"PredictBet Report — {label}",
                          author="PredictBet AI")
    frame = Frame(MARGIN, 14 * mm, A4[0] - 2 * MARGIN, A4[1] - 30 * mm, id="main")
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=_header_footer)])
    doc.build(story)
    return buffer.getvalue()


def build_dashboard_pdf(
    predictions: list[dict],
    google_context: Any = None,
    web_context: Any = None,
) -> bytes:
    """Build a PDF summary for the current dashboard prediction feed."""
    styles = _styles()
    story = [
        Paragraph("PredictBet AI — Dashboard Analysis Report", styles["title"]),
        Paragraph(
            f"{len(predictions)} predictions | "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            styles["subtitle"],
        ),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E0"), spaceAfter=6),
    ]
    rows = [["Match", "Tier", "Grade", "Home %", "Draw %", "Away %", "EV %", "Stake %", "How to Place"]]
    for row in predictions[:200]:
        row = dict(row)
        if google_context:
            row["google_context"] = google_context
        if web_context:
            row["web_context"] = web_context
        rows.append([
            str(row.get("match_label") or f"{row.get('home_team','')} vs {row.get('away_team','')}"),
            str(row.get("confidence_tier", "NO_BET")),
            str(row.get("data_grade", "N/A")),
            _fmt_pct(row.get("home_win_prob")),
            _fmt_pct(row.get("draw_prob")),
            _fmt_pct(row.get("away_win_prob")),
            _fmt_pct(row.get("ev_pct")),
            f"{_to_float(row.get('stake_suggestion_pct')):.2f}",
            Paragraph(_placement_instruction(row), styles["small"]),
        ])
    table = Table(rows, colWidths=[35 * mm, 15 * mm, 12 * mm, 15 * mm, 15 * mm, 15 * mm, 13 * mm, 13 * mm, 41 * mm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1A202C")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2EC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E0")),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Statistical estimates are not guarantees. Never stake money you cannot afford to lose.",
        styles["small"],
    ))
    buffer = BytesIO()
    doc = BaseDocTemplate(buffer, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                          topMargin=18 * mm, bottomMargin=14 * mm)
    frame = Frame(MARGIN, 14 * mm, A4[0] - 2 * MARGIN, A4[1] - 30 * mm, id="main")
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=_header_footer)])
    doc.build(story)
    return buffer.getvalue()

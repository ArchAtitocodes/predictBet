"""Complete football betting market catalog and settlement rules."""
from __future__ import annotations

from typing import Any


MARKETS: list[dict[str, Any]] = [
    {"id": "1", "category": "1X2", "name": "Home win", "meaning": "Home team wins.", "source": "score_matrix"},
    {"id": "X", "category": "1X2", "name": "Draw", "meaning": "Match ends in a draw.", "source": "score_matrix"},
    {"id": "2", "category": "1X2", "name": "Away win", "meaning": "Away team wins.", "source": "score_matrix"},
    {"id": "1X", "category": "Double chance", "name": "Home or draw", "meaning": "Home wins or draws.", "source": "score_matrix"},
    {"id": "X2", "category": "Double chance", "name": "Draw or away", "meaning": "Draw or away wins.", "source": "score_matrix"},
    {"id": "12", "category": "Double chance", "name": "Either team wins", "meaning": "Either team wins; draw loses.", "source": "score_matrix"},
    {"id": "DNB1", "category": "Draw no bet", "name": "Home DNB", "meaning": "Home wins; draw refunds.", "source": "score_matrix"},
    {"id": "DNB2", "category": "Draw no bet", "name": "Away DNB", "meaning": "Away wins; draw refunds.", "source": "score_matrix"},
]

for threshold in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5):
    MARKETS.extend([
        {"id": f"O{str(threshold).replace('.', '_')}", "category": "Over/Under", "name": f"Over {threshold:g}",
         "meaning": f"Total goals are at least {int(threshold + 0.5)}.", "source": "score_matrix"},
        {"id": f"U{str(threshold).replace('.', '_')}", "category": "Over/Under", "name": f"Under {threshold:g}",
         "meaning": f"Total goals are no more than {int(threshold - 0.5)}.", "source": "score_matrix"},
    ])

MARKETS.extend([
    {"id": "BTTS_Y", "category": "BTTS", "name": "BTTS Yes", "meaning": "Both teams score.", "source": "score_matrix"},
    {"id": "BTTS_N", "category": "BTTS", "name": "BTTS No", "meaning": "At least one team does not score.", "source": "score_matrix"},
    {"id": "BTTS_O25", "category": "BTTS", "name": "BTTS and Over 2.5", "meaning": "Both score and total goals are 3+.", "source": "score_matrix"},
    {"id": "BTTS_U25", "category": "BTTS", "name": "BTTS and Under 2.5", "meaning": "Both score and total goals are 2 or less.", "source": "score_matrix"},
    {"id": "BTTS_HOME", "category": "BTTS", "name": "BTTS and home win", "meaning": "Both score and home wins.", "source": "score_matrix"},
    {"id": "BTTS_AWAY", "category": "BTTS", "name": "BTTS and away win", "meaning": "Both score and away wins.", "source": "score_matrix"},
])

for handicap in (-2.5, -2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5):
    label = f"{handicap:+g}"
    MARKETS.append({"id": f"AH_HOME_{label.replace('+','P').replace('-','M').replace('.','_')}",
                    "category": "Asian handicap", "name": f"Home {label}",
                    "meaning": f"Home team with Asian handicap {label}.", "source": "score_matrix"})
    MARKETS.append({"id": f"AH_AWAY_{label.replace('+','P').replace('-','M').replace('.','_')}",
                    "category": "Asian handicap", "name": f"Away {label}",
                    "meaning": f"Away team with Asian handicap {label}.", "source": "score_matrix"})

for side in ("Home", "Away"):
    for adjustment in (-2, -1, 1, 2):
        MARKETS.append({"id": f"EH_{side.upper()}_{adjustment}",
                        "category": "European handicap", "name": f"{side} {adjustment:+d}",
                        "meaning": f"{side} result after virtual goal adjustment {adjustment:+d}.",
                        "source": "score_matrix"})
MARKETS.append({"id": "EH_DRAW_M1", "category": "European handicap", "name": "Draw -1 home",
                "meaning": "Draw after subtracting one home goal.", "source": "score_matrix"})

for half in ("1st", "2nd"):
    for threshold in (0.5, 1.5, 2.5, 3.5):
        MARKETS.extend([
            {"id": f"{half}_O{str(threshold).replace('.', '_')}", "category": f"{half} half goals",
             "name": f"{half} Half Over {threshold:g}", "meaning": f"At least {int(threshold + 0.5)} goals in the {half.lower()} half.",
             "source": "exact_half_data"},
            {"id": f"{half}_U{str(threshold).replace('.', '_')}", "category": f"{half} half goals",
             "name": f"{half} Half Under {threshold:g}", "meaning": f"No more than {int(threshold - 0.5)} goals in the {half.lower()} half.",
             "source": "exact_half_data"},
        ])
    MARKETS.append({"id": f"{half}_BTTS_Y", "category": f"{half} half BTTS",
                    "name": f"{half} Half BTTS Yes", "meaning": f"Both teams score in the {half.lower()} half.",
                    "source": "exact_half_data"})

for ht in ("1", "X", "2"):
    for ft in ("1", "X", "2"):
        MARKETS.append({"id": f"HTFT_{ht}_{ft}", "category": "HT/FT",
                        "name": f"{ht}/{ft}", "meaning": f"Half-time {ht}, full-time {ft}.",
                        "source": "exact_half_data"})

for side in ("Home", "Away"):
    for threshold in (0.5, 1.5, 2.5, 3.5):
        MARKETS.extend([
            {"id": f"{side.upper()}_O{str(threshold).replace('.', '_')}", "category": "Team goals",
             "name": f"{side} Over {threshold:g}", "meaning": f"{side} scores at least {int(threshold + 0.5)}.",
             "source": "score_matrix"},
            {"id": f"{side.upper()}_U{str(threshold).replace('.', '_')}", "category": "Team goals",
             "name": f"{side} Under {threshold:g}", "meaning": f"{side} scores no more than {int(threshold - 0.5)}.",
             "source": "score_matrix"},
        ])
    MARKETS.extend([
        {"id": f"{side.upper()}_FIRST", "category": "First/last goal", "name": f"{side} scores first",
         "meaning": f"{side} scores the opening goal.", "source": "exact_goal_sequence"},
        {"id": f"{side.upper()}_LAST", "category": "First/last goal", "name": f"{side} scores last",
         "meaning": f"{side} scores the final goal.", "source": "exact_goal_sequence"},
        {"id": f"{side.upper()}_WIN_NIL", "category": "Win to nil", "name": f"{side} win to nil",
         "meaning": f"{side} wins without conceding.", "source": "score_matrix"},
        {"id": f"{side.upper()}_CLEAN", "category": "Clean sheet", "name": f"{side} clean sheet",
         "meaning": f"{side} concedes zero.", "source": "score_matrix"},
    ])

for home_goals in range(11):
    for away_goals in range(11):
        score = f"{home_goals}-{away_goals}"
        MARKETS.append({"id": f"CS_{score.replace('-', '_')}", "category": "Correct score",
                        "name": score, "meaning": f"Final score is {score}.", "source": "score_matrix"})

MARKETS.extend([
    {"id": "NO_GOAL", "category": "Other", "name": "No goal", "meaning": "0-0 final score.", "source": "score_matrix"},
    {"id": "ODD_GOALS", "category": "Other", "name": "Odd total goals", "meaning": "Total goals are odd.", "source": "score_matrix"},
    {"id": "EVEN_GOALS", "category": "Other", "name": "Even total goals", "meaning": "Total goals are even.", "source": "score_matrix"},
    {"id": "HOME_HALF", "category": "Half comparison", "name": "Home wins a half", "meaning": "Home wins at least one half.", "source": "exact_half_data"},
    {"id": "AWAY_HALF", "category": "Half comparison", "name": "Away wins a half", "meaning": "Away wins at least one half.", "source": "exact_half_data"},
    {"id": "MOST_GOALS_1H", "category": "Half comparison", "name": "Most goals first half", "meaning": "First half has more goals.", "source": "exact_half_data"},
    {"id": "MOST_GOALS_2H", "category": "Half comparison", "name": "Most goals second half", "meaning": "Second half has more goals.", "source": "exact_half_data"},
    {"id": "HIGHEST_HALF_1H", "category": "Half comparison", "name": "Highest scoring half: first", "meaning": "First half has more goals than second.", "source": "exact_half_data"},
    {"id": "HIGHEST_HALF_2H", "category": "Half comparison", "name": "Highest scoring half: second", "meaning": "Second half has more goals than first.", "source": "exact_half_data"},
])

for category, prefix, source in (
    ("Corners", "CORNERS", "exact_corners"),
    ("Cards", "CARDS", "exact_cards"),
):
    for threshold in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5):
        MARKETS.extend([
            {"id": f"{prefix}_O{str(threshold).replace('.', '_')}", "category": category,
             "name": f"Over {threshold:g} {category.lower()}", "meaning": f"At least {int(threshold + 0.5)} {category.lower()}.",
             "source": source},
            {"id": f"{prefix}_U{str(threshold).replace('.', '_')}", "category": category,
             "name": f"Under {threshold:g} {category.lower()}", "meaning": f"No more than {int(threshold - 0.5)} {category.lower()}.",
             "source": source},
        ])
    MARKETS.extend([
        {"id": f"{prefix}_HOME_MOST", "category": category, "name": f"Home most {category.lower()}",
         "meaning": f"Home has more {category.lower()} than away.", "source": source},
        {"id": f"{prefix}_AWAY_MOST", "category": category, "name": f"Away most {category.lower()}",
         "meaning": f"Away has more {category.lower()} than home.", "source": source},
    ])

MARKETS.extend([
    {"id": "RED_Y", "category": "Cards", "name": "Red card Yes", "meaning": "At least one red card.", "source": "exact_cards"},
    {"id": "RED_N", "category": "Cards", "name": "Red card No", "meaning": "No red card.", "source": "exact_cards"},
])


def catalog() -> list[dict[str, Any]]:
    return [dict(item) for item in MARKETS]


def source_requirements() -> dict[str, str]:
    return {
        "score_matrix": "Exact full-time score matrix from the selected model/version.",
        "exact_half_data": "Exact first-half and second-half score matrices or expected goals from verified source.",
        "exact_goal_sequence": "Exact first/last goal probabilities from verified scoring-minute data.",
        "exact_corners": "Verified expected corner distribution and source provenance.",
        "exact_cards": "Verified expected card/red-card distribution and source provenance.",
    }
